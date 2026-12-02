"""Put the OpenCap LabValidation force plates into OUR world frame.

`bvr_datasets/opencap/import_opencap.py` stores each clip's plate ground truth per
video frame in the dataset's own OpenSim ground frame (right-handed, Y up, floor at
y≈0): `processed/<clip>/forces.npz` with `force`, `cop` and `free_torque` (N, 4, 3) in
`bvr_datasets._rigs.LIMBS` order, plus a `captured` (N, 4) mask. The measured contacts
and the force comparison read `sensor_forces.npz` instead: the same vectors in the
reconstruction's world frame. This script is that rotation.

Our world is VGGT's first-frame camera (OpenCV convention), and the dataset ships the
calibration that reaches it. `meta.json` carries `R_cam_from_mocap` and
`t_cam_from_mocap`, composed by the importer from the camera's own extrinsics and the
session's mocap-to-video transform. So

    f_world = R f_mocap,   p_world = R p_mocap + t,   τ_world = R τ_mocap

with R = R_cam_from_mocap. Nothing is fitted: no force, no pose, no scale enters the
transform, which is what makes the measured-vs-predicted comparison honest. Unlike
Parkour's MoCap yaw, this frame is our frame, so `world_aligned = True` and the
direction metrics apply.

The one free check on that chain is gravity. The mocap floor's up axis is +y, so
R @ [0, -1, 0] must point the way the gravity stage says down is. The angle between
them lands in the file as `gravity_check_deg` (NaN when the clip has no
`geocalib/gravity.npz`). A few degrees is the gravity stage's own noise, tens of
degrees means the calibration chain is wrong. Read it next to `gravity_source`, also
saved: "ground" means the gravity stage fell back to fitting the floor of our own
reconstruction, so the check is against that plane and not against an independent
measurement. And note what the check cannot see. It constrains two of the rotation's
three degrees of freedom, leaving the yaw about the vertical unconstrained, and says
nothing at all about the translation (for which the comparison reports a cop gap).

Limb-frames the plates could not see (`captured` False: a drop jump's box phase, a
foot off the plates) are written NaN, which every reader already treats as not
measured rather than no force. The hands are written as measured zeros: these trials
have no hand contact at all.

Output: `<run>/<clip>/human_optim/sensor_forces.npz` for every clip the run root
holds, exactly where `bvr_datasets/parkour/sensor_forces.py` and
`bvr_datasets/peter/sensor_forces.py` put their rigs' own.

Usage:

    uv run python bvr_datasets/opencap/sensor_forces.py --save-dir <run>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bvr import paths
from bvr_datasets._rigs import write_sensor_forces
from bvr_datasets.paths import LABVALIDATION

# Where `bvr_datasets/opencap/import_opencap.py` writes the clips.
PROCESSED = LABVALIDATION / "processed"

# Mocap down axis: the OpenSim ground frame is Y up, so this is where "down" lives.
MOCAP_DOWN = np.array([0.0, -1.0, 0.0])

METHOD = (
    "OpenCap LabValidation force plates, rotated into our world by the dataset's own "
    "camera calibration (R_cam_from_mocap; no force or pose fitting)"
)


def world_from_mocap(clip: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the transform from OpenSim ground coordinates to our world.

    Args:
        clip: The processed clip folder, which holds `meta.json`.

    Returns:
        R (3, 3) and t (3,), our world from the mocap frame.

    Raises:
        SystemExit: `meta.json` lacks the transform, R is not a rotation, or t is
            longer than 50, which means millimetres, not metres.
    """
    meta = json.loads((clip / "meta.json").read_text())
    missing = [k for k in ("R_cam_from_mocap", "t_cam_from_mocap") if k not in meta]
    if missing:
        raise SystemExit(
            f"{clip.name}: meta.json has no {missing} — the importer must compose them"
        )

    # Reject a matrix that is no rotation, and a translation in millimetres.
    rotation = np.asarray(meta["R_cam_from_mocap"], np.float64).reshape(3, 3)
    translation = np.asarray(meta["t_cam_from_mocap"], np.float64).reshape(3)
    if (
        np.abs(rotation @ rotation.T - np.eye(3)).max() > 1e-3
        or np.linalg.det(rotation) < 0
    ):
        raise SystemExit(
            f"{clip.name}: R_cam_from_mocap is not a rotation "
            f"(det {np.linalg.det(rotation):.3f})"
        )

    # A lab camera sits metres, not millimetres, away.
    if np.linalg.norm(translation) > 50.0:
        raise SystemExit(
            f"{clip.name}: t_cam_from_mocap is {np.linalg.norm(translation):.0f} "
            "long — metres expected, this looks like millimetres"
        )
    return rotation, translation


def gravity_check(out_clip: Path, rotation: np.ndarray) -> tuple[float, str]:
    """Measure the angle between the mocap floor's down axis and the stage's.

    The source matters as much as the angle: "geocalib" is an independent estimate,
    "ground" is a plane fitted to our own reconstructed floor, and the fallback is
    world-down, which agrees with nothing in particular.

    Args:
        out_clip: The clip's tree in the run, which may hold the gravity file.
        rotation: (3, 3) our world from the mocap frame.

    Returns:
        The angle in degrees (NaN without a gravity file) and the gravity source
        ("none" without a gravity file, "unknown" when the file names none).
    """
    path = out_clip / paths.GRAVITY
    if not path.exists():
        return float("nan"), "none"

    gravity = np.load(path)
    ours = np.asarray(gravity["gravity_world"], np.float64)
    theirs = rotation @ MOCAP_DOWN
    cos = float(
        ours @ theirs / max(np.linalg.norm(ours) * np.linalg.norm(theirs), 1e-12)
    )

    source = str(gravity["source"]) if "source" in gravity.files else "unknown"
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))), source


def main(argv: list[str] | None = None) -> int:
    """Write sensor_forces.npz for every processed clip the run root holds.

    Args:
        argv: The command-line arguments, `sys.argv[1:]` when None.

    Returns:
        The exit code, 0.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--source", type=Path, default=PROCESSED, help="the processed clip root"
    )
    ap.add_argument("--save-dir", type=Path, required=True, help="the run root")
    args = ap.parse_args(argv)

    written = 0
    clips = sorted(
        p
        for p in args.source.iterdir()
        if (p / "forces.npz").exists() and (p / "meta.json").exists()
    )

    for clip in clips:
        out_clip = args.save_dir / clip.name
        if not out_clip.is_dir():
            print(f"{clip.name}: no out tree, skipped")
            continue

        gt = np.load(clip / "forces.npz", allow_pickle=True)
        rotation, translation = world_from_mocap(clip)

        # The plate vectors in our world, NaN where the plates did not see the limb.
        captured = np.asarray(gt["captured"], bool)  # (N, 4)
        blank = ~captured[..., None]
        reaction = np.where(
            blank, np.nan, np.asarray(gt["force"], np.float64) @ rotation.T
        )
        cop = np.where(
            blank, np.nan, np.asarray(gt["cop"], np.float64) @ rotation.T + translation
        )
        torque = np.where(
            blank, np.nan, np.asarray(gt["free_torque"], np.float64) @ rotation.T
        )

        angle, gravity_source = gravity_check(out_clip, rotation)

        write_sensor_forces(
            out_clip,
            reaction,
            gt["limbs"],
            cop_world=cop.astype(np.float32),
            free_torque_world=torque.astype(np.float32),
            captured=captured,
            world_aligned=np.bool_(True),
            R_world_from_mocap=rotation.astype(np.float32),
            t_world_from_mocap=translation.astype(np.float32),
            gravity_check_deg=np.float32(angle),
            gravity_source=np.str_(gravity_source),
            mass_kg=np.float32(gt["mass_kg"]),
            height_m=np.float32(gt["height_m"]),
            method=np.str_(METHOD),
            video_fps=np.float32(gt["fps"]),
            source=gt["source"],
        )

        print(
            f"{clip.name}: wrote sensor_forces.npz  ({len(reaction)} frames, "
            f"{int((~captured).sum())} unmeasured limb-frames, "
            f"gravity check {angle:.1f} deg vs {gravity_source})"
        )
        written += 1

    print(f"\n[sensor_forces] {written} clip(s) of {len(clips)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
