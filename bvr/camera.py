"""The cameras of a clip: world points to the camera frame and to pixels.

A clip has one pinhole camera per frame. `extrinsics (T, 4, 4)` take world points to
the camera frame (x right, y down, z forward), and `intrinsics (T, 3, 3)` take camera
points to pixels of the original video frame. Both are the arrays of
`geometry/transform.npz`. Points carry the frame axis before their own:
`(..., T, K, 3)`, with any axes (people) in front.
"""

from __future__ import annotations

import torch

# The cameras of a clip, as functions that take both receive them:
# (extrinsics, intrinsics).
Cameras = tuple[torch.Tensor, torch.Tensor]

# Depth at which a point at or behind the camera is projected (m): it lands far off
# the image, not at NaN.
NEAR = 1e-6


def to_camera(points: torch.Tensor, extrinsics: torch.Tensor) -> torch.Tensor:
    """Move world points into the camera frame of their frame.

    Args:
        points: (..., T, K, 3) world points.
        extrinsics: (T, 4, 4) world-to-camera transforms.

    Returns:
        (..., T, K, 3) points in the camera frames.
    """
    return points @ extrinsics[:, :3, :3].mT + extrinsics[:, None, :3, 3]


def project(
    points: torch.Tensor, extrinsics: torch.Tensor, intrinsics: torch.Tensor
) -> torch.Tensor:
    """Project world points to pixels.

    A point at or behind the camera is projected from the depth `NEAR`.

    Args:
        points: (..., T, K, 3) world points.
        extrinsics: (T, 4, 4) world-to-camera transforms.
        intrinsics: (T, 3, 3) pixel-unit intrinsics.

    Returns:
        (..., T, K, 2) pixels.
    """
    camera = to_camera(points, extrinsics)
    focal = torch.stack((intrinsics[:, 0, 0], intrinsics[:, 1, 1]), dim=-1)[:, None]
    return (
        focal * camera[..., :2] / camera[..., 2:].clamp_min(NEAR)
        + intrinsics[:, None, :2, 2]
    )


def centers(extrinsics: torch.Tensor) -> torch.Tensor:
    """Return the world positions of the cameras.

    Args:
        extrinsics: (T, 4, 4) world-to-camera transforms.

    Returns:
        (T, 3) camera centres in the world.
    """
    return -(extrinsics[:, None, :3, 3] @ extrinsics[:, :3, :3])[:, 0]
