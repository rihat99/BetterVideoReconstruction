"""The pipeline's body: SMPL-X with its 35 shipped contact frames.

A body is three BetterHuman objects: the `HumanModel` (`load`, once per process), an
`Identity` per person (`bake`) and the `HumanState` of a trajectory
(`identity.forward(q)`), which reports joints, vertices and frames. `q (P, N, 211)`
holds, per person and frame, the root pose in the world (translation, quaternion) and
51 joint quaternions. A contact frame is a named point of the skin whose z axis is
the outward normal there; contacts are detected, labelled and loaded on these frames.
This module adds what BetterHuman leaves to the pipeline: the contact frames of a
state, the step from a camera to the world, a converter's classic fields as a
trajectory in the world, and the body file.
"""

from __future__ import annotations

from pathlib import Path

import better_human as bh
import numpy as np
import torch
from better_robot.lie import se3, so3

from bvr import files

# SMPL-X joints 0 to 21 are the body; the 30 after them are the fingers, the tail of
# q.
BODY_JOINTS = 22
# The classic SMPL-X pose fields of a body file. The face ones are left out, because
# this body has no face joints.
POSE_FIELDS = (
    "global_orient",
    "transl",
    "body_pose",
    "left_hand_pose",
    "right_hand_pose",
)


def load(device: torch.device | str) -> bh.HumanModel:
    """Load the neutral SMPL-X body with 10 shape coefficients and no face.

    Args:
        device: Device of the model.

    Returns:
        The body model, with the shipped contact frames.
    """
    spec = bh.families.smplx(num_betas=10, face=False, device=device)
    return bh.HumanModel.from_spec(
        spec, contact_frames=bh.io.shipped_frame_set("smplx_contacts")
    )


def bake(human: bh.HumanModel, betas: torch.Tensor) -> bh.Identity:
    """Bake one body per person from its shape coefficients.

    Args:
        human: The body model.
        betas: (P, 10) shape coefficients.

    Returns:
        The bodies, with batch (P, 1) so that `q (P, N, 211)` poses them.
    """
    return human.bake(betas=betas[:, None])


def contact_frames(state: bh.HumanState) -> torch.Tensor:
    """Return the world poses of the contact frames of a posed body.

    Args:
        state: The posed body.

    Returns:
        (..., F, 7) poses, in the order of `human.contact_frames.names`.
    """
    ids = torch.as_tensor(
        state.identity.human.contact_frames.frame_ids, device=state.q.device
    )
    return state.frame_poses.index_select(-2, ids)


def frame_normals(frames: torch.Tensor) -> torch.Tensor:
    """Return the outward skin normals of contact frames: each frame's z axis.

    Args:
        frames: (..., F, 7) contact-frame poses.

    Returns:
        (..., F, 3) normals.
    """
    return so3.to_matrix(frames[..., 3:])[..., 2]


def to_world(q: torch.Tensor, extrinsics: torch.Tensor) -> torch.Tensor:
    """Move a trajectory from the camera frames into the world.

    Only the root pose changes; the joint quaternions are relative to their parents.

    Args:
        q: (..., T, 211) trajectory in the camera frames.
        extrinsics: (T, 4, 4) world-to-camera transforms.

    Returns:
        (..., T, 211) trajectory in the world.
    """
    root = se3.compose(se3.inverse(se3.from_matrix(extrinsics)), q[..., :7])
    return torch.cat((root, q[..., 7:]), dim=-1)


def held(values: np.ndarray, tracked: np.ndarray) -> np.ndarray:
    """Replace each untracked frame by its person's nearest tracked frame.

    Args:
        values: (P, N, ...) values per person and frame.
        tracked: (P, N) bool, the tracked frames.

    Returns:
        (P, N, ...) values.
    """
    frames = np.arange(tracked.shape[1])
    distance = np.abs(frames[:, None] - np.where(tracked[:, None, :], frames, np.inf))
    nearest = distance.argmin(axis=-1).reshape(*tracked.shape, *[1] * (values.ndim - 2))
    return np.take_along_axis(values, nearest, axis=1)


def from_classic(
    human: bh.HumanModel,
    stored: dict[str, np.ndarray],
    tracked: np.ndarray,
    extrinsics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert classic SMPL-X fields in camera frames into a world trajectory.

    One shape per person, the mean over their tracked frames. An untracked frame
    holds the nearest tracked pose (`held`), and a NaN left on a tracked frame
    becomes zero.

    Args:
        human: The body model.
        stored: `betas` and `POSE_FIELDS`, (P, T, ...) per person and frame, in the
            camera frames (a converter or pre-fit file).
        tracked: (P, T) bool, the frames that count.
        extrinsics: (T, 4, 4) world-to-camera transforms.

    Returns:
        `(betas, q)`: (P, 10) shape coefficients and the (P, T, 211) trajectory in
        the world, both on the device of `extrinsics`.
    """
    # One shape per person: the mean over their tracked frames.
    betas = (
        np.where(tracked[..., None], stored["betas"], 0.0).sum(axis=1)
        / np.maximum(tracked.sum(axis=1), 1)[:, None]
    )
    betas = torch.as_tensor(betas.astype(np.float32), device=extrinsics.device)

    _, q, _ = bh.from_classic(
        human,
        bh.families.SMPLXClassic(
            betas=betas[:, None],
            **{
                name: torch.as_tensor(
                    np.nan_to_num(held(stored[name], tracked)), device=extrinsics.device
                )
                for name in POSE_FIELDS
            },
        ),
    )

    return betas, to_world(q, extrinsics)


def save(
    path: Path,
    format: str,
    identity: bh.Identity,
    q: torch.Tensor,
    **arrays: np.ndarray,
) -> None:
    """Write a body file: the trajectory, its classic fields and the skeleton.

    The classic parameters are what the `smplx` package takes; the face ones are
    zero, because this body has no face joints.

    Args:
        path: The npz file.
        format: Format name of the file, a key of `files.FORMATS`.
        identity: The people's baked bodies.
        q: (P, N, 211) trajectory in the world.
        **arrays: Further arrays to store.
    """
    spec, classic = identity.human.spec, bh.to_classic(identity, q)
    people, frames = q.shape[:2]
    pose = {name: getattr(classic, name).cpu().numpy() for name in POSE_FIELDS}
    face = {
        name: np.zeros((people, frames, width), np.float32)
        for name, width in (
            ("jaw_pose", 3),
            ("leye_pose", 3),
            ("reye_pose", 3),
            ("expression", 10),
        )
    }

    files.save_npz(
        path,
        format,
        q=q.cpu().numpy(),
        betas=identity.values["betas"][:, 0].cpu().numpy(),
        **pose,
        **face,
        scale=np.ones(people, np.float32),
        joint_names=np.array(spec.joint_names),
        parents=np.array(spec.parents, np.int32),
        contact_frame_names=np.array(identity.human.contact_frames.names),
        num_people=np.int32(people),
        num_frames=np.int32(frames),
        num_betas=np.int32(10),
        frame=np.array("world"),
        model_type=np.array("smplx_mid"),
        **arrays,
    )
