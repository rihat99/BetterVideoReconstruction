"""The two places where a body's vertex normals decide what a camera sees.

They are the chamfer term's visible vertices (`bvr.terms.visual.chamfer`) and the scale
ruler's front vertices (`bvr.stages.estimate_scale`).

The oracle is geometric: a camera in front of a body sees the half of it nearer to the
camera. Faces wound the wrong way at either call site turn every normal around, and
the camera would see the far half. The normals themselves are BetterHuman's
`core.vertex_normals`, tested there against hand-worked and analytic normals.
"""

from __future__ import annotations

import math

import better_human as bh
import numpy as np
import torch

from bvr import body, camera
from bvr.stages import estimate_scale
from bvr.terms import objective, visual

# A camera on the world's z axis, 3 m from the origin, looking back at it (rows: image
# right, image down, forward).
FRONT_CAMERA = torch.tensor(
    [
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    ]
)


def test_the_chamfer_term_matches_the_depth_points_to_the_half_of_the_body_the_camera_sees(  # noqa: E501
    human: bh.HumanModel,
):
    """The near half of a body explains the front camera's view better.

    A body at rest, the camera in front: its own vertices nearer to the camera than the
    median explain the view better than the farther ones, because only vertices facing
    the camera are matched (3.4 times better here).
    """
    q = torch.zeros(1, 1, human.model.nq)
    # Unit quaternions: the body at rest at the origin.
    q[..., 6::4] = 1.0
    state = objective.posed(body.bake(human, torch.zeros(1, 10)), q)
    vertices = state.vertices[0, 0]
    depth = camera.to_camera(vertices[None, None], FRONT_CAMERA)[0, 0, :, 2]
    near = depth < depth.median()

    # The chamfer loss of each half of the body's own vertices as the depth points.
    losses = []
    for half in (near, ~near):
        cloud = vertices[half][None, None]
        term = visual.chamfer(
            human,
            cloud,
            torch.ones(cloud.shape[:3], dtype=torch.bool),
            (FRONT_CAMERA, torch.eye(3)[None]),
            sat_m=1.0,
            vertex_subsample=500,
            emphasis_lo=1.0,
            emphasis_hi=1.0,
            emphasis_radius=0.1,
            chunk=1,
        )
        losses.append(term(state).item())

    assert losses[0] < losses[1]


def test_the_scale_ruler_reads_the_side_of_the_body_that_faces_the_camera(
    human: bh.HumanModel,
):
    """The ruler's log-depth ratio of the side facing the camera is negative.

    A body 3 m in front of the camera, turned to face it, against a wall of depth points
    at 3 m that fills the image. The side facing the camera lies in front of the wall,
    so its log-depth ratio to the wall is negative (-0.012 here); the far side lies
    behind it.
    """
    height = 64
    width = 48
    focal = 60.0
    depth = 3.0

    pose = {
        name: np.zeros((1, 1, size), np.float32)
        for name, size in (("body_pose", 63), ("left_hand_pose", 45))
    }

    smplx = {
        **pose,
        "right_hand_pose": pose["left_hand_pose"],
        "betas": np.zeros((1, 1, 10), np.float32),
        # Head up in the image, face to the camera.
        "global_orient": np.array([[[math.pi, 0.0, 0.0]]], np.float32),
        "transl": np.array([[[0.0, 0.0, depth]]], np.float32),
    }

    # A wall of depth points at the body's depth that fills the image.
    v, u = np.mgrid[:height, :width]
    wall = np.stack(
        (
            (u - width / 2) * depth / focal,
            (v - height / 2) * depth / focal,
            np.full(u.shape, depth),
        ),
        -1,
    )
    count = height * width
    points = {
        "points": wall.reshape(-1, 3),
        "confidence": np.ones(count),
        "obj_id": np.zeros(count),
    }
    clouds = estimate_scale.Clouds(
        {**points, "frame_id": np.zeros(count)}, np.zeros(1), np.eye(4)[None]
    )

    normalized = np.array(
        [[[focal / width, 0.0, 0.5], [0.0, focal / height, 0.5], [0.0, 0.0, 1.0]]]
    )
    transform = {"vggt_height": height, "vggt_width": width, "intrinsics": normalized}
    options = {"min_inlier_verts": 50, "conf_drop_q": 0.3}
    logs, weights = estimate_scale._ruler(
        human, smplx, np.ones((1, 1), bool), clouds, transform, options
    )
    assert weights[0, 0] > 0 and logs[0, 0] < 0
