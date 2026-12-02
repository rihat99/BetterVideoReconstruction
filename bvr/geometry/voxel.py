"""Voxel-grid merging of point clouds and connected-component filtering."""

from __future__ import annotations

import torch


def voxel_downsample(
    points: torch.Tensor,
    voxel_size: float,
    *,
    shift: float = 0.0,
    origin: torch.Tensor | None = None,
):
    """Collapse the points that share a voxel cell to their centroid.

    O(N), one `torch.unique`. A second pass over the same origin with `shift=0.5`
    merges the twin centroids that a surface straddling a cell boundary leaves
    behind. The origin must be shared, or the second lattice can realign with the
    first.

    Args:
        points: (N, 3) points.
        voxel_size: Edge length of a cell.
        shift: Offset of the grid from the origin, in cells.
        origin: (3,) grid origin. None takes the cloud's minimum corner.

    Returns:
        `(centroids, inverse, counts, coords)`. centroids: (M, 3) per voxel.
        inverse: (N,) voxel row of each input point, for reducing per-point
        attributes with `group_reduce`. counts: (M,) points per voxel. coords:
        (M, 3) integer grid indices of each occupied voxel, for
        `large_component_mask`.
    """
    base = points.amin(0) if origin is None else origin
    ijk = torch.floor((points - base) / voxel_size + shift).long()
    # Re-zero, so the linear key below stays non-negative.
    ijk -= ijk.amin(0)
    dims = ijk.amax(0) + 1
    keys = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True)

    centroids = torch.zeros(
        (counts.numel(), 3), dtype=points.dtype, device=points.device
    )
    centroids.index_add_(0, inverse, points)
    coords = torch.zeros((counts.numel(), 3), dtype=torch.long, device=points.device)
    # The members of a voxel share ijk, so any write wins.
    coords[inverse] = ijk
    return centroids / counts.unsqueeze(1), inverse, counts, coords


def large_component_mask(coords: torch.Tensor, min_voxels: int) -> torch.Tensor:
    """Drop the voxels of small 26-connected clusters.

    Occupied voxels are grouped into 26-connected components, and only components
    with at least `min_voxels` voxels survive. The small ones are floating depth
    fragments and blobs off the surface. The function builds a sparse neighbour
    graph, not a dense grid, so a lone far outlier cannot blow up memory.

    Args:
        coords: (M, 3) integer voxel indices, from `voxel_downsample`.
        min_voxels: Smallest cluster to keep. 1 or less keeps everything.

    Returns:
        (M,) boolean keep-mask.
    """
    m = coords.shape[0]
    if min_voxels <= 1 or m == 0:
        return torch.ones(m, dtype=torch.bool, device=coords.device)

    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ijk = coords.detach().cpu().numpy().astype(np.int64)
    ijk = ijk - ijk.min(0)
    # A pad of 2, so ±1 neighbours never wrap the linear index.
    dims = ijk.max(0) + 2
    lin = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    order = np.argsort(lin)
    lin_sorted = lin[order]

    # 13 forward neighbour offsets: half of 26-connectivity, so each edge once.
    offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if (dx, dy, dz) > (0, 0, 0)
    ]

    rows, cols = [], []
    for dx, dy, dz in offsets:
        neigh = lin + (dx * dims[1] + dy) * dims[2] + dz
        pos = np.clip(np.searchsorted(lin_sorted, neigh), 0, m - 1)
        hit = lin_sorted[pos] == neigh
        rows.append(np.nonzero(hit)[0])
        cols.append(order[pos[hit]])
    rows, cols = np.concatenate(rows), np.concatenate(cols)

    graph = coo_matrix((np.ones(rows.size, np.uint8), (rows, cols)), shape=(m, m))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    keep = sizes[labels] >= min_voxels
    return torch.from_numpy(keep).to(coords.device)


def group_reduce(
    values: torch.Tensor, inverse: torch.Tensor, m: int, op: str
) -> torch.Tensor:
    """Reduce per-point values into voxel groups.

    Args:
        values: (N,) per-point values.
        inverse: (N,) voxel row of each point, from `voxel_downsample`.
        m: Number of voxels.
        op: "amax", "amin", "mean" or "sum".

    Returns:
        (m,) reduced values.
    """
    init = {"amax": float("-inf"), "amin": float("inf"), "mean": 0.0, "sum": 0.0}[op]
    out = torch.full((m,), init, dtype=values.dtype, device=values.device)
    return out.scatter_reduce_(0, inverse, values, op, include_self=False)
