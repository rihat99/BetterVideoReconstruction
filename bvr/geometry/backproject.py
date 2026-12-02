"""Backproject a z-depth map through a pinhole camera into world points."""

from __future__ import annotations

import torch


def backproject(
    depth: torch.Tensor,
    K_px: torch.Tensor,
    extrinsic: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Backproject pixels with a z-depth into world points.

    All tensors share one device.

    Args:
        depth: (H, W) z-depth map.
        K_px: (3, 3) pixel-unit intrinsics on the grid of `depth`.
        extrinsic: (4, 4) camera-from-world matrix (OpenCV).
        mask: (H, W) pixels to return, in row-major order. None returns every pixel.

    Returns:
        (N, 3) world points.
    """
    h, w = depth.shape
    ys = torch.arange(h, device=depth.device, dtype=depth.dtype)
    xs = torch.arange(w, device=depth.device, dtype=depth.dtype)
    vv, uu = torch.meshgrid(ys, xs, indexing="ij")
    if mask is not None:
        uu, vv, z = uu[mask], vv[mask], depth[mask]
    else:
        uu, vv, z = uu.reshape(-1), vv.reshape(-1), depth.reshape(-1)

    # Pixels to the camera frame, then the camera frame to the world.
    x = (uu - K_px[0, 2]) / K_px[0, 0] * z
    y = (vv - K_px[1, 2]) / K_px[1, 1] * z
    cam = torch.stack((x, y, z), dim=-1)  # (N, 3) camera space
    R, t = extrinsic[:3, :3], extrinsic[:3, 3]
    return (cam - t) @ R  # Rᵀ (X − t)
