"""Depth-map cleaning: boundary-edge removal.

Uses the `utils3d` edge filter to drop flying boundary pixels from VGGT depth.
"""

from __future__ import annotations

import numpy as np


def clean_depth(depth: np.ndarray, *, edge_rtol: float) -> np.ndarray:
    """Return the validity mask of a depth map.

    Drops non-finite and non-positive depth, and flying boundary pixels
    (`utils3d.np.depth_map_edge`).

    Args:
        depth: (H, W) depth map.
        edge_rtol: Relative tolerance of the edge filter. 0 or less turns it off.

    Returns:
        (H, W) boolean mask of the valid pixels.
    """
    mask = np.isfinite(depth) & (depth > 0)
    if edge_rtol > 0:
        import utils3d

        edge = utils3d.np.depth_map_edge(depth, rtol=edge_rtol, mask=mask)
        mask &= ~edge
    return mask
