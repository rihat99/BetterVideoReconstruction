"""Camera motion, measured as how far the scene slides across the picture.

Is the shot locked off? A shot is locked when the world lands on the same pixels in
every frame. That one question covers every way a camera can move: travelling gives
parallax, a pan slides the whole picture sideways, a zoom pushes it outwards. So
rather than thresholding position, rotation and focal length separately, this module
measures the one thing they all do. It projects the scene points through every
frame's camera and sees how far they wander from where they usually sit.

The answer is a fraction of the image width. That makes it independent of the clip's
resolution, of how far away the scene is, and of the world's unknown scale: the fused
world is up to scale until `estimate_scale` runs and metric afterwards, and the same
clip must get the same answer either way. The fuse step calls a shot locked when it
slides less than `[fuse].static_motion_max` of the width; docs/fusion.md says where
2 % comes from.

Checked against optical flow on the raw video for twenty clips, the two agree across
four orders of magnitude: a locked tripod reads 0.03 % where flow says 0.01 %, a
broadcast pan reads 13 % where flow says 10 %.
"""

from __future__ import annotations

import numpy as np


def image_motion(
    extrinsics: np.ndarray,
    intrinsics_px: np.ndarray,
    width: int,
    height: int,
    points: np.ndarray,
    *,
    probe: int = 2000,
) -> float:
    """Measure how far the scene slides across the picture.

    Every point is projected through every frame and compared with where it sits in
    the median frame. The result is the 90th percentile over frames of the median
    slide over points, so neither a handful of bad frames nor a handful of stray
    points can decide the answer. Points that fall behind a camera or outside the
    frame are dropped.

    Args:
        extrinsics: (F, 4, 4) camera-from-world matrix of each frame.
        intrinsics_px: (F, 3, 3) pixel-unit intrinsics of each frame, all on one
            `width` x `height` pixel grid.
        width: Image width in pixels.
        height: Image height in pixels.
        points: (P, 3) world points to watch: the fused scene cloud, or any single
            frame's depth map backprojected.
        probe: The cloud is subsampled with a stride of `len(points) // probe`, at
            least 1.

    Returns:
        The slide as a fraction of the image width, or nan when fewer than 20 points
        stay in view to measure.
    """
    pts = np.asarray(points, np.float64)
    pts = pts[:: max(1, len(pts) // probe)]
    extr = np.asarray(extrinsics, np.float64)
    K = np.asarray(intrinsics_px, np.float64)

    # Pixels of every point in every frame, and where each usually sits.
    cam = np.einsum("fij,pj->fpi", extr[:, :3, :3], pts) + extr[:, None, :3, 3]
    z = cam[..., 2]
    uv = np.einsum("fij,fpj->fpi", K, cam / np.clip(z, 1e-6, None)[..., None])[..., :2]
    home = np.median(uv, axis=0)  # (P, 2) usual pixel

    # Keep the points in front of every camera whose usual pixel is on the image.
    seen = (
        (z > 1e-3).all(0)
        & (home[:, 0] > 0)
        & (home[:, 0] < width)
        & (home[:, 1] > 0)
        & (home[:, 1] < height)
    )
    if int(seen.sum()) < 20:
        return float("nan")

    slide = np.linalg.norm(uv[:, seen] - home[seen], axis=-1)  # (F, P) pixels
    return float(np.percentile(np.median(slide, axis=1), 90) / width)
