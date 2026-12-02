"""Contact frames: a frame's outward normal is the z axis of its pose.

The function under test is `bvr.body.frame_normals`.
"""

from __future__ import annotations

import math

import pytest
import torch

from bvr.body import frame_normals


@pytest.mark.parametrize(
    "axis, angle_deg, expected",
    [
        ((1.0, 0.0, 0.0), 0.0, (0.0, 0.0, 1.0)),
        ((1.0, 0.0, 0.0), 180.0, (0.0, 0.0, -1.0)),
        ((1.0, 0.0, 0.0), 90.0, (0.0, -1.0, 0.0)),
        ((0.0, 1.0, 0.0), 90.0, (1.0, 0.0, 0.0)),
    ],
)
def test_frame_normals_follows_a_rotation(
    axis: tuple[float, float, float],
    angle_deg: float,
    expected: tuple[float, float, float],
):
    """Rotating a frame tips its z normal to the value worked by hand.

    About x the normal goes to (0, -sin angle, cos angle), about y to
    (sin angle, 0, cos angle).
    """
    angle = math.radians(angle_deg)
    quaternion = torch.tensor(
        [[*(math.sin(angle / 2) * a for a in axis), math.cos(angle / 2)]]
    )
    frames7 = torch.cat((torch.zeros(1, 3), quaternion), dim=-1)[None]
    assert frame_normals(frames7)[0, 0].tolist() == pytest.approx(expected, abs=1e-6)
