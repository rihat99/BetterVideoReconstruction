"""The rig comparison pools the frames of many clips.

A frame-to-frame step must never span two clips.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bvr import files, paths
from bvr_datasets._rigs import SENSOR_FORCES
from bvr_datasets.peter import compare_gt_contact


def test_two_clips_at_different_steady_forces_have_no_jitter(tmp_path: Path) -> None:
    roots = {run: tmp_path / run for run in ("estimated", "measured")}
    for clip, newtons in (("one", 100.0), ("two", 300.0)):
        boards = np.zeros((6, 4, 3))
        boards[..., 2] = newtons  # each limb steady over its clip
        (roots["estimated"] / clip / SENSOR_FORCES).parent.mkdir(parents=True)
        np.savez(roots["estimated"] / clip / SENSOR_FORCES, reaction_world=boards)

        files.save_npz(
            roots["estimated"] / clip / paths.CONTACTS_2,
            "bvr-contacts",
            contact_frame_names=np.array(
                ["palm_left", "palm_right", "heel_left", "heel_right"]
            ),
            frame_contact=np.ones((1, 6, 4), bool),
        )

        for root in roots.values():
            files.save_npz(
                root / clip / paths.KINDYN_1,
                "bvr-kindyn",
                joint_names=np.array(
                    ["left_wrist", "right_wrist", "left_foot", "right_foot"]
                ),
                contact_forces_world=boards[None],
                total_mass=np.array([70.0]),
                base_wrench=np.zeros((1, 6, 6)),
            )

    data = compare_gt_contact.gather(roots, ["one", "two"])
    assert data["boards"].shape == (12, 4, 3)

    for run in ("estimated", "measured"):
        metrics = compare_gt_contact.force_metrics(
            data["boards"],
            data[f"{run}_force"],
            data[f"{run}_residual"],
            data["board_on"],
            data["same_clip"],
        )
        assert metrics["|df| [N]"] == 0.0 and metrics["limb MAE [N]"] == 0.0

    # Across the boundary each limb steps by 200 N: read as one clip, the pair would
    # show jitter.
    spanning = compare_gt_contact.force_metrics(
        data["boards"],
        data["estimated_force"],
        data["estimated_residual"],
        data["board_on"],
        np.ones(11, bool),
    )
    assert spanning["|df| [N]"] > 0
