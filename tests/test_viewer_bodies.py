"""The viewer's dynamics body where the inverse dynamics count or not.

Torques and the root's wrench show only where the inverse dynamics count.
"""

from __future__ import annotations

from pathlib import Path

import better_human as bh
import numpy as np
from better_robot.viewer import LIGHT

from bvr import files, paths
from bvr.paths import Clip
from bvr.viewer import clip as clips, layers


def test_a_frame_whose_dynamics_do_not_count_shows_no_torque_and_no_residual(
    tmp_path: Path, human: bh.HumanModel
):
    frames = 4
    # The stencil of the first and last frames reaches past the clip.
    counted = np.array([[False, True, True, False]])
    # The stored residual is zero where nothing counts.
    root = np.where(counted[..., None], 2.0, 0.0)

    files.save_npz(
        tmp_path / "one" / paths.KINDYN_1,
        "bvr-kindyn",
        q=human.model.q_neutral.expand(1, frames, -1).numpy(),
        betas=np.zeros((1, 10), np.float32),
        valid_mask=np.ones((1, frames), bool),
        object_ids=np.array([0]),
        # Other frames than the body's: drawn without labels.
        contact_frame_names=np.array(["none"]),
        # The raw inverse dynamics, root rows included.
        joint_torques=np.full((1, frames, 159), 5.0, np.float32),
        base_wrench=np.repeat(root, 6, axis=-1).astype(np.float32),
        force_confidence=np.where(counted, 0.5, 0.0).astype(np.float32),
    )

    clip = Clip("one", tmp_path / "one.mp4", tmp_path / "one")

    bodies = clips.read_bodies(
        clip, "kindyn_1", human, np.eye(4)[None].repeat(frames, 0)
    )

    assert (
        np.isnan(bodies.torques[0, ~counted[0], 6:]).all()
        and (bodies.torques[0, counted[0], 6:] == 5.0).all()
    )
    assert np.array_equal(bodies.torques[0, :, :6], np.repeat(root[0], 6, axis=-1))

    placed = layers.body_layers(
        bodies,
        human,
        LIGHT,
        opacity=1.0,
        joint_radius=0.02,
        finger_joint_radius=0.01,
        torque_size=False,
        torque_shrink=0.5,
        torque_growth=2.0,
        force_display=layers.FORCE_DISPLAYS[0],
    )
    assert "root_wrench" in [tag for tag, _, _ in placed]
