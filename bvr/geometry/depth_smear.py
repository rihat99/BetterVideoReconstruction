"""Depth smear of each frame's human cloud, a test of its depth.

Is this frame's human depth trustworthy? VGGT's per-frame human depth has one
characteristic catastrophic failure: fast motion (or a fast zoom) smears the person's
depth points along the viewing ray. A body about 0.3 m deep turns into a streak
metres long that points at the camera (pommel_horse: streaks of 4 m and more).
Everything that consumes those points, the chamfer data term and the metric-scale
ruler, then pulls the body toward garbage.

The detector is one scale-invariant ratio per frame:

    smear = (depth extent along the view ray) / (largest lateral extent)

Both are robust p90 - p10 extents about the cloud centroid. A real person seen from
any angle has more lateral extent (height) than depth, so a healthy frame sits well
below 1, and a smeared frame reads several. Being a ratio, it works in metric and in
up-to-scale units alike, and in the world or the camera frame (pass the camera
position as `origin`; camera-frame points use the default origin 0).

Measured on every processed clip (2026-08-24): all 13 annotated climbing scenes have
a largest smear of 1.6 or less. pommel_horse has 88 % of frames above 2.5 (median
7.9), floor_exercise 45 %, high_jump 27 %, olympics_2 16 %. The weight law therefore
has a dead zone: frames at or below `SMEAR_STAR` = 2 keep a weight of exactly 1
(climbing behaviour is bit-identical), and only genuinely smeared frames are
downweighted:

    weight = min(1, (SMEAR_STAR / smear) ** SMEAR_POWER)

That is about 0.4 at smear 2.5, 0.2 at 3 and 0.004 at 8. A frame with too few points
to measure gets weight 1: the absence of a witness is no evidence of bad depth.
"""

from __future__ import annotations

import numpy as np
import torch

# Smear ratio at which downweighting starts (the dead-zone edge). All clean clips
# measured sit below it; the catastrophic ones sit far above.
SMEAR_STAR = 2.0
# Sharpness of the falloff beyond the dead zone.
SMEAR_POWER = 4.0
# With fewer points than this, a frame's smear is unmeasurable (weight 1).
MIN_POINTS = 30


def alongray_smear(points: np.ndarray, origin: np.ndarray | None = None) -> float:
    """Measure one frame's smear ratio from its human points.

    The view ray is taken through the cloud centroid: the camera is far relative to
    the body's size, so one direction per frame is enough.

    Args:
        points: (n, 3) human points of the frame.
        origin: (3,) camera position in the coordinates of `points`. None means the
            origin, that is camera-frame points.

    Returns:
        The smear ratio, or NaN when it is unmeasurable.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.shape[0] < MIN_POINTS:
        return float("nan")

    # The extent along the ray through the centroid.
    center = points.mean(0)
    ray = center - (np.zeros(3) if origin is None else np.asarray(origin, np.float64))
    norm = float(np.linalg.norm(ray))
    if norm < 1e-9:
        return float("nan")
    ray /= norm
    offsets = points - center
    z = offsets @ ray
    ray_extent = float(np.percentile(z, 90) - np.percentile(z, 10))

    # Largest lateral extent: project onto the dominant eigenvector of the (rank-2)
    # lateral covariance. For a person this is the height axis in view.
    lateral = offsets - z[:, None] * ray
    eigvals, eigvecs = np.linalg.eigh(np.cov(lateral.T))
    u = lateral @ eigvecs[:, -1]
    lat_extent = float(np.percentile(u, 90) - np.percentile(u, 10))
    return ray_extent / max(lat_extent, 1e-6)


def smear_weight(smear: float) -> float:
    """Return the weight of a frame from its smear ratio.

    Args:
        smear: The frame's smear ratio, NaN when unmeasurable.

    Returns:
        The weight in (0, 1]: 1 at or below `SMEAR_STAR` and for a NaN smear.
    """
    if not np.isfinite(smear) or smear <= SMEAR_STAR:
        return 1.0
    return float((SMEAR_STAR / smear) ** SMEAR_POWER)


@torch.no_grad()
def padded_frame_weights(
    cloud: torch.Tensor,
    valid: torch.Tensor,
    origins: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the smear weight of each frame of a padded cloud.

    Args:
        cloud: (T, M, 3) padded points of each frame.
        valid: (T, M) bool, true for real points and false for padding.
        origins: (T, 3) camera positions. None means the origin.

    Returns:
        (T,) weights, on the device and with the dtype of `cloud`.
    """
    pts = cloud.detach().cpu().numpy()
    ok = valid.detach().cpu().numpy()
    org = None if origins is None else origins.detach().cpu().numpy()
    weights = np.ones(pts.shape[0], dtype=np.float32)
    for t in range(pts.shape[0]):
        weights[t] = smear_weight(
            alongray_smear(pts[t][ok[t]], None if org is None else org[t])
        )
    return torch.as_tensor(weights, device=cloud.device, dtype=cloud.dtype)
