"""Camera-intrinsics normalization helpers.

VGGT-Omega and the fused geometry carry normalized intrinsics (fx/W, fy/H, cx/W,
cy/H), so camera parameters are resolution-independent. The pixel-unit `K` that the
body and geometry stages consume is recovered per frame with `denormalize_K`. Both
functions accept a single (3, 3) or a batched (..., 3, 3) intrinsics array.
"""

from __future__ import annotations

import numpy as np


def denormalize_K(intrinsics: np.ndarray, height: int, width: int) -> np.ndarray:
    """Convert normalized intrinsics to pixel units.

    fx and cx scale by the image width, fy and cy by the image height.

    Args:
        intrinsics: (..., 3, 3) normalized intrinsics.
        height: Image height in pixels.
        width: Image width in pixels.

    Returns:
        (..., 3, 3) pixel-unit `K`, float32.
    """
    K = np.asarray(intrinsics, dtype=np.float32).copy()
    K[..., 0, 0] *= width
    K[..., 0, 2] *= width
    K[..., 1, 1] *= height
    K[..., 1, 2] *= height
    return K


def normalize_K(K_px: np.ndarray, height: int, width: int) -> np.ndarray:
    """Convert pixel-unit intrinsics to the normalized convention.

    The inverse of `denormalize_K`. The result is resolution-independent, so it maps
    cleanly back onto full-resolution frames.

    Args:
        K_px: (..., 3, 3) pixel-unit `K`.
        height: Image height in pixels.
        width: Image width in pixels.

    Returns:
        (..., 3, 3) normalized intrinsics (fx/W, fy/H, cx/W, cy/H).
    """
    K = np.asarray(K_px).copy()
    K[..., 0, 0] /= width
    K[..., 0, 2] /= width
    K[..., 1, 1] /= height
    K[..., 1, 2] /= height
    return K
