"""Write the LAAS Parkour force ground truth in the schema the board stages read.

The Parkour rig measures what the peter climbing boards measure: one 3D contact force
per limb, per video frame. But `bvr_datasets/parkour/import_parkour.py` stores it as a
6D wrench with a capture mask (`processed/<clip>/forces.npz`). The contact stages read
`sensor_forces.npz`: the linear part alone, (N, 4, 3) in `bvr_datasets._rigs.LIMBS`
order, in the reaction-on-the-person sense. This script is that translation, so the
measured contacts (`bvr_datasets/peter/chain.py --measured`) and the comparison run on
Parkour with no changes of their own.

Two things are unlike the peter rigs, and the file records both:

* The vectors live in the MoCap world, whose yaw is not our world's yaw, so only their
  sizes compare: `world_aligned = False`, and readers drop the direction metrics.
* A limb that landed off the plates was never measured. Those samples are written as
  NaN, which the measured contacts read as no force. NaN keeps "not touching"
  distinguishable from "not measured" for anything that cares.

Output: `<run>/<clip>/human_optim/sensor_forces.npz` for every clip the run root holds,
exactly where `bvr_datasets/peter/sensor_forces.py` puts the peter rigs' own.

Usage:

    uv run python bvr_datasets/parkour/sensor_forces.py --save-dir <run>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bvr_datasets._rigs import write_sensor_forces
from bvr_datasets.paths import PARKOUR


def main(argv: list[str] | None = None) -> int:
    """Write the sensor forces of every processed clip the run root holds.

    Args:
        argv: Command-line arguments; None reads `sys.argv`.

    Returns:
        0, the exit code.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--source",
        type=Path,
        default=PARKOUR / "processed",
        help="the processed clip root",
    )
    ap.add_argument("--save-dir", type=Path, required=True, help="the run root")
    args = ap.parse_args(argv)

    written = 0
    for clip in sorted(p for p in args.source.iterdir() if (p / "forces.npz").exists()):
        out_dir = args.save_dir / clip.name
        if not out_dir.is_dir():
            print(f"{clip.name}: no out tree, skipped")
            continue

        # Keep the linear part of each wrench, and mark the samples off the plates.
        gt = np.load(clip / "forces.npz", allow_pickle=True)
        reaction = np.asarray(gt["forces"], np.float32)[:, :, :3]
        captured = np.asarray(gt["captured"], bool)
        reaction[~captured] = np.nan

        write_sensor_forces(
            out_dir,
            reaction,
            gt["limbs"],
            captured=captured,
            world_aligned=np.bool_(False),
            method=np.str_(
                "LAAS Parkour force plates + instrumented bar, MoCap world frame"
            ),
            video_fps=np.float32(gt["fps"]),
            source=gt["source"],
        )

        frames = len(reaction)
        unmeasured = int((~captured).sum())
        print(
            f"{clip.name}: wrote sensor_forces.npz  ({frames} frames, "
            f"{unmeasured} unmeasured limb-frames)"
        )
        written += 1

    print(f"\n[sensor_forces] {written} clip(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
