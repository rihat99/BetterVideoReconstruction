"""Clean the raw climb_wall_3 GT cloud: drop low-confidence points and flying pixels.

Four passes on `<save-dir>/scene/<set>/scene.npz`, written by `reconstruct_vggt.py`
with the depth maps under `vggt/`:

1. Confidence: per view, drop the least confident `CONF_QUANTILE` of the VGGT depth
   pixels.
2. Depth edges: drop pixels on a depth discontinuity (the "flying" points that bridge a
   foreground object and the wall behind it), with the same utils3d edge test the fuse
   stage uses (`bvr.geometry.clean.clean_depth`).
3. Side camera inside the front pair's view: `cam_3` looks along the wall at a grazing
   angle, and its depth there is smeared over a metre. Wherever a point of it projects
   into `cam_left` or `cam_right`, those cameras see the same surface far better, so
   the side camera only keeps what they cannot see.
4. Isolated points: drop points whose mean distance to their `KNN` nearest neighbours
   exceeds the median by more than `STD_RATIO` standard deviations.

Writes `scene_clean.npz` (the keys of `scene.npz`, a subset of its rows) and
`scene_clean.ply`; the raw cloud is left as is.

    uv run python bvr_datasets/peter/gt/clean_scene.py --save-dir <root> \\
        [--sets 00 16 ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from bvr.geometry.clean import clean_depth
from bvr_datasets.peter.gt.reconstruct_vggt import SETS, VIEW_NAMES, write_ply

# Per view, the least confident 40 % goes.
CONF_QUANTILE = 0.4
# Depth-edge relative tolerance (the fuse stage's default).
EDGE_RTOL = 0.04
# Neighbours for the isolated-point test.
KNN = 20
# A point whose mean neighbour distance exceeds median + STD_RATIO * std is isolated.
STD_RATIO = 1.0
SIDE_VIEW = 2  # index of cam_3 in view_names


def pixel_masks(set_dir: Path, scene: np.lib.npyio.NpzFile) -> np.ndarray:
    """Return each point's keep flag from the confidence and depth-edge tests.

    Args:
        set_dir: The set's folder, with the depth maps under `vggt/`.
        scene: The set's `scene.npz`.

    Returns:
        (M,) bool, in scene row order.
    """
    keep_rows = []
    for k, name in enumerate(VIEW_NAMES):
        z = np.load(set_dir / "vggt" / f"{name}.npz")
        depth = np.asarray(z["depth"], np.float64)
        conf = np.asarray(z["depth_conf"], np.float32)
        valid = np.isfinite(depth) & (depth > 0)

        # The scene holds one point per valid depth pixel of each view.
        n_view = int((scene["view_id"] == k).sum())
        assert valid.sum() == n_view, (
            f"{name}: {valid.sum()} depth pixels vs {n_view} scene points"
        )

        keep = clean_depth(depth, edge_rtol=EDGE_RTOL)
        keep &= conf >= np.quantile(conf[valid], CONF_QUANTILE)
        n_edge = int((valid & ~clean_depth(depth, edge_rtol=EDGE_RTOL)).sum())
        print(
            f"  {name:9s} {n_view:7d} px: {n_edge:6d} on depth edges, "
            f"{int((valid & ~keep).sum()) - n_edge:6d} more below the confidence "
            "quantile"
        )
        keep_rows.append(keep[valid])
    return np.concatenate(keep_rows)


def inside_front_view(scene: np.lib.npyio.NpzFile, points: np.ndarray) -> np.ndarray:
    """Return whether each point projects into a front camera's image.

    A point counts when it lies in front of cam_left or cam_right and inside its image.

    Args:
        scene: The set's `scene.npz`, with each view's camera.
        points: (M, 3) world points.

    Returns:
        (M,) bool.
    """
    inside = np.zeros(len(points), bool)
    for k in range(SIDE_VIEW):
        e = scene["extrinsics"][k]
        K = scene["K"][k]
        w, h = (int(x) for x in scene["image_size"][k])
        cam = points @ e[:3, :3].T + e[:3, 3]
        uv = (cam @ K.T)[:, :2] / np.where(cam[:, 2:] > 0, cam[:, 2:], np.inf)

        inside |= (
            (cam[:, 2] > 0)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < w)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < h)
        )
    return inside


def isolated(points: np.ndarray) -> np.ndarray:
    """Return whether each point's mean KNN distance is an outlier.

    This is statistical outlier removal.

    Args:
        points: (M, 3) points.

    Returns:
        (M,) bool, true for an isolated point.
    """
    dist, _ = cKDTree(points).query(points, k=KNN + 1, workers=-1)
    mean = dist[:, 1:].mean(1)
    return mean > np.median(mean) + STD_RATIO * mean.std()


def clean(set_dir: Path) -> None:
    """Clean one set's cloud, and write scene_clean.npz and scene_clean.ply.

    Args:
        set_dir: The set's folder, `<save-dir>/scene/<set>`.
    """
    scene = np.load(set_dir / "scene.npz")
    print(f"{set_dir.name}:")
    keep = pixel_masks(set_dir, scene)

    # Drop cam_3's points where a front camera sees the same surface.
    pts = scene["points"].astype(np.float64)
    side = scene["view_id"] == SIDE_VIEW
    redundant = side & inside_front_view(scene, pts)
    print(
        f"  cam_3 inside the front pair's view: {int((redundant & keep).sum())} dropped"
    )
    keep &= ~redundant

    # Then drop the isolated points among those kept.
    far = np.zeros(len(pts), bool)
    far[keep] = isolated(pts[keep])
    keep &= ~far
    print(
        f"  isolated: {int(far.sum())}; kept {int(keep.sum())} of {len(pts)} "
        f"({100 * keep.mean():.1f} %)"
    )

    out = {key: scene[key] for key in scene.files}
    for key in ("points", "colors", "view_id", "conf"):
        out[key] = scene[key][keep]
    np.savez(set_dir / "scene_clean.npz", **out)
    write_ply(set_dir / "scene_clean.ply", out["points"], out["colors"])


def main() -> None:
    """Clean the cloud of every set given."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--save-dir",
        type=Path,
        required=True,
        help="the ground truth's root: <save-dir>/scene/<set>/",
    )
    ap.add_argument(
        "--sets", nargs="+", default=SETS, choices=SETS, help="camera sets to clean"
    )
    args = ap.parse_args()

    for name in args.sets:
        clean(args.save_dir / "scene" / name)


if __name__ == "__main__":
    main()
