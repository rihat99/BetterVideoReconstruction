"""The Parkour pose score compares a body file with its ground truth frame for frame."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bvr import paths
from bvr_datasets.parkour import score_parkour_pose


def test_a_body_file_shorter_than_its_ground_truth_is_refused_by_name(
    tmp_path: Path, monkeypatch
) -> None:
    # The dataset's ground truth and the body files, stood in for: 10 frames of truth, 8 of a body.
    joints = list(score_parkour_pose.CORRESPONDENCE)
    (tmp_path / "processed" / "kv01").mkdir(parents=True)
    np.savez(
        tmp_path / "processed" / "kv01" / "joints_3d.npz",
        joint_names=joints,
        joints=np.zeros((10, 16, 3)),
    )
    for relative in (
        paths.SMPLX_PARAMS,
        paths.KINEMATIC_1,
    ):  # a clip of the run has kinematic_1
        (tmp_path / "run" / "kv01" / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "run" / "kv01" / relative).touch()
    monkeypatch.setattr(score_parkour_pose, "PARKOUR", tmp_path)
    monkeypatch.setattr(score_parkour_pose.body, "load", lambda device: None)
    monkeypatch.setattr(
        score_parkour_pose,
        "predicted_joints",
        lambda human, path, format: (np.zeros((8, 16, 3)), np.ones(8, bool)),
    )
    with pytest.raises(
        SystemExit, match="smplx_params.npz has 8 frames, the ground truth of kv01 10"
    ):
        score_parkour_pose.main(["--save-dir", str(tmp_path / "run")])
