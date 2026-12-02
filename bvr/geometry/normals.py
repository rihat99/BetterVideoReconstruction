"""Surface normals of an unstructured point cloud.

The fused scene cloud (`geometry/scene.npz`) is points without a surface, yet the
scene terms need normals to sign a distance: a point behind the local surface, on the
far side of the outward normal, is inside it. One normal per point comes from local
PCA (the smallest principal axis of the k nearest neighbours), turned toward the
cameras that observed the scene, so "outward" means "toward the camera".

The cloud estimate runs in NumPy on the CPU. The neighbour search is a `cKDTree`, and
the batched 3x3 eigendecomposition is `np.linalg.eigh`: the GPU `torch.linalg.eigh`
hits a cuSOLVER internal error on about 10^5 tiny matrices. It runs once per clip.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree


def estimate_point_normals(
    points: torch.Tensor,
    camera_centers: torch.Tensor,
    *,
    k: int,
) -> torch.Tensor:
    """Estimate unit normals of a cloud, oriented toward the cameras.

    The normal at each point is the eigenvector of its k-NN covariance with the
    smallest eigenvalue (the local surface normal). It is then flipped to face the
    nearest camera center. That gives a globally consistent outward orientation for
    the camera-observed scene surface, which lets the penetration loss read "behind
    the surface" as a negative signed distance.

    Args:
        points: (M, 3) world points.
        camera_centers: (T, 3) world camera centers.
        k: Number of neighbours, the point itself included.

    Returns:
        (M, 3) unit normals, float32, on the device of `points`.
    """
    dev = points.device
    pts = np.ascontiguousarray(points.detach().cpu().numpy(), dtype=np.float64)
    if pts.shape[0] == 0:
        return torch.zeros((0, 3), dtype=torch.float32, device=dev)
    cams = np.ascontiguousarray(camera_centers.detach().cpu().numpy(), dtype=np.float64)
    kk = min(int(k), pts.shape[0])

    # The smallest principal axis of each point's neighbourhood.
    _, idx = cKDTree(pts).query(pts, k=kk)  # (M, kk), self included
    idx = idx.reshape(pts.shape[0], kk)  # k=1 queries drop the axis
    nb = pts[idx]  # (M, kk, 3)
    X = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("mki,mkj->mij", X, X) / kk  # (M, 3, 3)
    n = np.linalg.eigh(cov)[1][..., 0]  # smallest-eigenvalue axis (M, 3)

    # Turn each normal toward the nearest camera.
    _, cami = cKDTree(cams).query(pts, k=1)
    flip = ((cams[cami] - pts) * n).sum(axis=-1) < 0  # normal points away from camera
    n[flip] *= -1.0
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    return torch.as_tensor(n, dtype=torch.float32, device=dev)


def load_scene_cloud(
    sc: dict,
    *,
    conf_drop_q: float,
    device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load the scene points, normals and confidence, gated by confidence.

    Drops the lowest `conf_drop_q` fraction of points by VGGT confidence (the raw
    scale is arbitrary, hence a quantile). The normals are the ones the fuse step
    stored, subset with the same mask, so they stay index-aligned.

    Args:
        sc: The arrays of a loaded `geometry/scene.npz`.
        conf_drop_q: Fraction of the points to drop, 0 for none.
        device: Device of the returned tensors.

    Returns:
        `(points, normals, confidence)`: (M, 3), (M, 3) and (M,) float32 tensors.
    """
    pts = torch.as_tensor(sc["points"], dtype=torch.float32, device=device)
    conf = torch.as_tensor(sc["confidence"], dtype=torch.float32, device=device)
    normals = torch.as_tensor(sc["normals"], dtype=torch.float32, device=device)
    if conf_drop_q > 0.0 and conf.numel():
        keep = conf >= torch.quantile(conf, conf_drop_q)
        pts, conf, normals = pts[keep], conf[keep], normals[keep]
    return pts, normals, conf
