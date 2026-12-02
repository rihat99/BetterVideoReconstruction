"""Limbs, a body and contact labels that the three force rigs share.

The peter climbing boards, the Parkour plates and bar, and the OpenCap floor plates
measure one force per limb. Each dataset writes it beside its run as
`<clip>/human_optim/sensor_forces.npz`: `reaction_world` (N, 4, 3) in `LIMBS` order,
the force on the person, NaN where the rig did not watch that limb, and `limbs`.

A rig measures the hands and feet only, so contact found on a knee or the torso would
route force where nothing measures it. The rig runs therefore use a body with only the
contact frames a rig measures (`human`) in every human step: detection, labels and
forces (`bvr_datasets/peter/chain.py` runs them). The contact labels are read off the
rig's forces (`limb_contact`, `frame_contact`).
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path

import better_human as bh
import numpy as np
import torch

from bvr import body
from bvr.contacts import detector

# The rig's channels: every sensor_forces.npz holds them in this order.
LIMBS = ("left_hand", "right_hand", "left_foot", "right_foot")

# Contact frames of a hand and of a foot, by name without the side.
HAND_FRAMES = ("palm", "palm_distal", "finger", "thumb")
FOOT_FRAMES = ("heel", "ball_inner", "ball_outer", "big_toe", "toe_above")

# The 18 contact frames of the hands and feet.
LIMB_FRAMES = tuple(
    f"{frame}_{side}"
    for frame in HAND_FRAMES + FOOT_FRAMES
    for side in ("left", "right")
)

# Where a dataset puts its measured forces, relative to a clip's tree.
SENSOR_FORCES = "human_optim/sensor_forces.npz"

# A limb is in contact from ENTER_N newtons of measured force on until the force
# drops below EXIT_N (hysteresis). Its contact frames within NEAR_M metres of the
# scene for a third of a loaded span carry the label.
ENTER_N, EXIT_N, NEAR_M = 50.0, 30.0, 0.05


def limb_of_frame(name: str) -> str | None:
    """Return the limb that owns a contact frame, or None for any other frame.

    For example, `palm_distal_left` gives `left_hand` and `big_toe_right` gives
    `right_foot`.

    Args:
        name: A frame name, the side last.
    """
    stem, _, side = name.rpartition("_")
    return (
        f"{side}_hand"
        if stem in HAND_FRAMES
        else f"{side}_foot"
        if stem in FOOT_FRAMES
        else None
    )


def limb_members(joint_names: Sequence[str]) -> list[list[int]]:
    """List the joint columns of each limb, in `LIMBS` order.

    A hand is the wrist and its fingers, a foot the foot and ankle. A name the list
    does not hold is skipped, so the same rule folds the body's 52 joints and a
    shorter list.

    Args:
        joint_names: The name of each joint column.

    Returns:
        The column indices of each of the four limbs.
    """
    parts = {
        "hand": ("wrist", "index", "middle", "pinky", "ring", "thumb"),
        "foot": ("foot", "ankle"),
    }

    return [
        [
            column
            for column, name in enumerate(joint_names)
            if name.startswith(f"{side}_") and any(part in name for part in parts[limb])
        ]
        for side, limb in (name.split("_") for name in LIMBS)
    ]


def human(
    device: torch.device | str, frames: Collection[str] = LIMB_FRAMES
) -> bh.HumanModel:
    """Load the pipeline's body with only the given contact frames.

    The body is the one of `bvr.body.load`, and its contact frames keep the shipped
    order.

    Args:
        device: The device of the body model.
        frames: The names of the contact frames to keep.
    """
    shipped = bh.io.shipped_frame_set("smplx_contacts")
    return bh.HumanModel.from_spec(
        body.load(device).spec,
        contact_frames={
            name: frame for name, frame in shipped.items() if name in frames
        },
    )


def write_sensor_forces(
    clip_dir: Path, reaction: np.ndarray, limbs: np.ndarray, **extra: np.ndarray
) -> None:
    """Write a clip's measured limb forces to its sensor_forces.npz.

    The file is `<clip_dir>/human_optim/sensor_forces.npz` and holds `reaction_world`
    (N, 4, 3), `total_world` (N, 3), `limbs` and the rig's `extra` arrays. A frame
    whose `reaction` is NaN on a limb the rig did not watch has a NaN total: a sum
    missing a limb is not the total.

    Args:
        clip_dir: The clip's tree.
        reaction: (N, 4, 3) force on the person per limb, NaN where not watched.
        limbs: (4,) channel names, `LIMBS` in order.
        **extra: The rig's own arrays, written as given.

    Raises:
        ValueError: `limbs` is not `LIMBS` in order.
    """
    if tuple(str(limb) for limb in limbs) != LIMBS:
        raise ValueError(
            f"{clip_dir.name}: force channels are {list(limbs)}, expected {list(LIMBS)}"
        )

    path = clip_dir / SENSOR_FORCES
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        reaction_world=reaction.astype(np.float32),
        total_world=reaction.sum(1).astype(np.float32),
        limbs=np.asarray(limbs),
        **extra,
    )


def limb_contact(
    sensor_forces: dict[str, np.ndarray], frames: int
) -> tuple[np.ndarray, np.ndarray]:
    """Read each limb's contact and measured force in a clip's first frames.

    A sample the rig did not take reads as no force, so as no contact.

    Args:
        sensor_forces: The arrays of a sensor_forces.npz.
        frames: The number of frames N to read.

    Returns:
        (N, 4) bool contact per limb, and (N, 4, 3) measured forces.

    Raises:
        ValueError: The channels are not `LIMBS` in order, or the sensors cover fewer
            than `frames` frames.
    """
    if tuple(str(limb) for limb in sensor_forces["limbs"]) != LIMBS:
        raise ValueError(
            f"sensor channels are {list(sensor_forces['limbs'])}, "
            f"expected {list(LIMBS)}"
        )
    force = np.asarray(sensor_forces["reaction_world"], np.float32)[:frames]
    if len(force) != frames:
        raise ValueError(f"the sensors cover {len(force)} frames, the body {frames}")

    size = np.nan_to_num(np.linalg.norm(force, axis=-1))
    return detector.hysteresis(size >= ENTER_N, size >= EXIT_N), force


def frame_contact(
    limb_on: np.ndarray, valid: np.ndarray, distance: np.ndarray, names: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Spread each loaded limb's measured contact onto its own contact frames.

    The sensor says the limb is loaded, and the body says which of its frames is on
    the scene. The label holds for the whole loaded span on the frames within `NEAR_M`
    of the scene for at least a third of it, because a set that changed from frame to
    frame made the terms that seat and hold a contact chase a moving target. A span
    with no such frame falls back to its nearest one and is flagged rescued: there
    the reconstruction put the limb off the scene a sensor says it was on.

    Args:
        limb_on: (N, 4) measured contact per limb.
        valid: (N,) frames where the body is tracked.
        distance: (N, F) distance of each contact frame to the scene (m).
        names: The F contact-frame names.

    Returns:
        (N, F) bool contact, and (N, F) bool rescued flags.
    """
    owners = [limb_of_frame(name) for name in names]
    contact, rescued = np.zeros(distance.shape, bool), np.zeros(distance.shape, bool)

    for limb, loaded in zip(LIMBS, limb_on.T):
        # Each tracked loaded span labels the limb's frames that stay near the scene.
        columns = [column for column, owner in enumerate(owners) if owner == limb]
        for start, stop in detector.runs(loaded & valid) if columns else ():
            near = [
                column
                for column in columns
                if (distance[start:stop, column] <= NEAR_M).mean() >= 1 / 3
            ]

            # No frame stayed near: take the one of smallest median distance.
            if not near:
                near = [
                    min(
                        columns,
                        key=lambda column: np.median(distance[start:stop, column]),
                    )
                ]
                rescued[start:stop, near] = True
            contact[start:stop, near] = True
    return contact, rescued
