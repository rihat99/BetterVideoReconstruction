"""Metric point cloud + camera check for the climb_wall_3 ground-truth sets.

One VGGT-Omega forward per set over its three static views (`cam_left` first, so the
reconstruction world is cam_left), then the three depth maps are backprojected into one
coloured cloud. VGGT geometry is up-to-scale, so the metric factor comes from the
chessboard calibration: a similarity fit (Umeyama, with scale) of the three VGGT camera
centres onto the calibrated ones. Sets without a calibration of their own (16b, 16c:
cam_3 was bumped, cam_left and cam_right did not move) take the scale from the
calibrated left-right baseline of set 16 instead.

Reads `<save-dir>/scene/<set>/frames/` (`extract_frames.py`) and `calibration.npz`
(`calibrate_cameras.py`). Writes per set, next to `frames/`: `vggt/<view>.npz` (VGGT's
depth and confidence on the view's own pixels of its canvas, float16), `scene.npz`,
`scene.ply` and `comparison.json` (VGGT vs calibration, also printed).

`cam_3` is stored upright (portrait 1080x1920) while the other two views are landscape.
VGGT's loader resizes every image to about 1024 patches and then pads the batch to a
common canvas with white, so a mixed-aspect forward runs at 688x688 with 44 % white
border per view. Only each view's own window of the canvas is kept.

    uv run python bvr_datasets/peter/gt/reconstruct_vggt.py --save-dir <root> \\
        [--sets 00 16 ...]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from bvr import config
from bvr.geometry.backproject import backproject
from bvr.stages import estimate_camera_vggt

SETS = ["00", "16", "16b", "16c", "32"]
VIEW_NAMES = ["cam_left", "cam_right", "cam_3"]
# Set -> the set whose calibration.npz applies.
CALIB_REF = {"16b": "16", "16c": "16"}
# The grid side for the ray-alignment rotation fit.
RAY_GRID = 9
CENTRAL_FRAC = 0.6  # image fraction that fit covers


def vggt_model() -> Callable[[list[Path]], dict[str, np.ndarray]]:
    """Return VGGT-Omega with the [vggt] settings of configs/bvr.toml.

    It runs on `[run].device`.

    Returns:
        The model of `bvr.stages.estimate_camera_vggt.model`.
    """
    settings = config.load()
    return estimate_camera_vggt.model(
        settings["vggt"], torch.device(settings["run"]["device"])
    )


def window_of(
    prediction: dict[str, np.ndarray], view: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return one view of a VGGT forward, on its own pixels of the canvas.

    Args:
        prediction: The forward's output over all views.
        view: The view's index.

    Returns:
        (H, W) depth and (H, W) confidence, float16 as the stage stores them, and
        (3, 3) intrinsics in those pixels.
    """
    top, left, height, width = (int(x) for x in prediction["window"][view])
    rows = slice(top, top + height)
    columns = slice(left, left + width)

    # Move the principal point into the window.
    K = prediction["intrinsics_px"][view].astype(np.float64)
    K[0, 2] -= left
    K[1, 2] -= top

    return (
        prediction["depth"][view][rows, columns].astype(np.float16),
        prediction["depth_conf"][view][rows, columns].astype(np.float16),
        K,
    )


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #


def load_views(set_dir: Path, prediction: dict[str, np.ndarray]) -> list[dict]:
    """Return each view's VGGT depth, camera and colours, on its own pixels.

    Each view also gets its K in pixels of the stored frame, and that frame's size.

    Args:
        set_dir: The set's folder, with the stored frames under `frames/`.
        prediction: The VGGT forward over the set's views.

    Returns:
        One dict per view: `name`, `depth` (H, W), `conf` (H, W), `keep` (H, W) bool,
        `K_window` (3, 3), `extr` (4, 4) camera-from-world, `colors` (H, W, 3) BGR,
        `K_stored` (3, 3) and `size` (W, H) of the stored frame.
    """
    extr = np.asarray(prediction["extrinsics"], np.float64)
    # VGGT's first extrinsic is only *approximately* identity (~0.5 mm, 0.04 deg here).
    # Rebase so the world is exactly cam_left, which is what every consumer assumes.
    extr = extr @ np.linalg.inv(extr[0])

    views = []
    for k, name in enumerate(VIEW_NAMES):
        img = cv2.imread(str(set_dir / "frames" / f"{name}.png"))
        h0, w0 = img.shape[:2]
        depth, conf, K = window_of(prediction, k)
        th, tw = depth.shape
        depth = depth.astype(np.float64)
        keep = np.isfinite(depth) & (depth > 0)

        # K in pixels of the STORED frame: undo the resize. It maps pixel *centres*,
        # u_stored = (u_resized + 0.5) * sx - 0.5, so the principal point picks up that
        # half-pixel shift (1.4 px here).
        sx = w0 / tw
        sy = h0 / th
        K_stored = np.array(
            [
                [K[0, 0] * sx, 0.0, (K[0, 2] + 0.5) * sx - 0.5],
                [0.0, K[1, 1] * sy, (K[1, 2] + 0.5) * sy - 0.5],
                [0.0, 0.0, 1.0],
            ]
        )

        views.append(
            {
                "name": name,
                "depth": depth,
                "conf": conf.astype(np.float32),
                "keep": keep,
                "K_window": K,
                "extr": extr[k],
                "colors": cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA),
                "K_stored": K_stored,
                "size": (w0, h0),
            }
        )

    return views


def build_cloud(
    views: list[dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Backproject every view into the cam_left frame as one cloud.

    Args:
        views: The views of `load_views`.

    Returns:
        (M, 3) points, (M, 3) RGB colours, (M,) view index and (M,) confidence.
    """
    pts = []
    cols = []
    vid = []
    conf = []
    for k, v in enumerate(views):
        p = backproject(
            torch.from_numpy(v["depth"]),
            torch.from_numpy(v["K_window"]),
            torch.from_numpy(v["extr"]),
            mask=torch.from_numpy(v["keep"]),
        ).numpy()

        pts.append(p)
        cols.append(v["colors"][v["keep"]][:, ::-1])  # BGR -> RGB
        vid.append(np.full(len(p), k, np.int8))
        conf.append(v["conf"][v["keep"]])

    return (
        np.concatenate(pts),
        np.concatenate(cols).astype(np.uint8),
        np.concatenate(vid),
        np.concatenate(conf).astype(np.float16),
    )


# --------------------------------------------------------------------------- #
# Scale + comparison against the chessboard calibration
# --------------------------------------------------------------------------- #


def centres(extr: np.ndarray) -> np.ndarray:
    """Return the camera centres in world coordinates.

    Args:
        extr: (V, 4, 4) camera-from-world matrices.

    Returns:
        (V, 3) centres.
    """
    return np.stack([-e[:3, :3].T @ e[:3, 3] for e in extr])


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit the similarity dst ~= s R src + t (Umeyama 1991, with scale).

    Args:
        src: (N, 3) points to move.
        dst: (N, 3) points to meet.

    Returns:
        The scale s, (3, 3) R and (3,) t.
    """
    mu_s = src.mean(0)
    mu_d = dst.mean(0)
    a = src - mu_s
    b = dst - mu_d

    u, sig, vt = np.linalg.svd(b.T @ a / len(src))
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    R = u @ d @ vt
    s = float((sig * np.diag(d)).sum() / (a * a).sum() * len(src))
    return s, R, dst.mean(0) - s * R @ mu_s


def rot_error_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Return the angle of the rotation between two rotations, in degrees.

    Args:
        a: (3, 3) rotation.
        b: (3, 3) rotation.
    """
    cosine = (np.trace(a @ b.T) - 1.0) / 2.0
    angle = np.arccos(np.clip(cosine, -1.0, 1.0))
    return float(np.degrees(angle))


def ray_align_rotation(
    K_v: np.ndarray, K_c: np.ndarray, dist_c: np.ndarray, size: tuple[int, int]
) -> np.ndarray:
    """Return the rotation carrying VGGT's pixel rays onto the calibrated ones.

    A wrong principal point tilts every ray, which then shows up as a "rotation error"
    even when the camera is pointing correctly. Fitting that tilt out on a grid over
    the central image separates the two: the leftover rotation is the part the
    intrinsics cannot explain.

    Args:
        K_v: (3, 3) VGGT's intrinsics in pixels of the stored frame.
        K_c: (3, 3) the calibrated intrinsics.
        dist_c: (5,) the calibrated distortion.
        size: (W, H) of the stored frame.

    Returns:
        (3, 3) rotation.
    """
    w, h = size
    lo = (1 - CENTRAL_FRAC) / 2
    hi = (1 + CENTRAL_FRAC) / 2
    uu, vv = np.meshgrid(
        np.linspace(lo * w, hi * w, RAY_GRID), np.linspace(lo * h, hi * h, RAY_GRID)
    )
    px = np.stack([uu.ravel(), vv.ravel()], 1)

    d_v = (np.linalg.inv(K_v) @ np.c_[px, np.ones(len(px))].T).T
    d_v /= np.linalg.norm(d_v, axis=1, keepdims=True)
    xy = cv2.undistortPoints(px.reshape(-1, 1, 2), K_c, dist_c).reshape(-1, 2)
    d_c = np.c_[xy, np.ones(len(xy))]
    d_c /= np.linalg.norm(d_c, axis=1, keepdims=True)

    u, _, vt = np.linalg.svd(d_c.T @ d_v)
    sign = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1.0, 1.0, sign]) @ vt


def compare(views: list[dict], calib: dict, n_cams: int) -> dict:
    """Compare the VGGT cameras with the calibrated ones.

    Args:
        views: The views of `load_views`.
        calib: The set's `calibration.npz`.
        n_cams: 3 for all cameras, 2 to judge the stereo pair only.

    Returns:
        The comparison, as `comparison.json` holds it.
    """
    v_extr = np.stack([v["extr"] for v in views])[:n_cams]
    c_extr = np.asarray(calib["extrinsics"], np.float64)[:n_cams]
    K_c = np.asarray(calib["K"], np.float64)
    dist_c = np.asarray(calib["dist"], np.float64)
    v_c = centres(v_extr)
    c_c = centres(c_extr)
    v_base = float(np.linalg.norm(v_c[1] - v_c[0]))
    c_base = float(np.linalg.norm(c_c[1] - c_c[0]))

    # Rotation of every VGGT camera after its rays are matched to the calibrated ones.
    align = [
        ray_align_rotation(views[k]["K_stored"], K_c[k], dist_c[k], views[k]["size"])
        for k in range(n_cams)
    ]
    v_rot = [v_extr[k][:3, :3] for k in range(n_cams)]
    a_rot = [align[k] @ v_rot[k] for k in range(n_cams)]

    def rel(rots: list[np.ndarray], j: int) -> np.ndarray:
        """Return rotation j relative to rotation 0."""
        return rots[j] @ rots[0].T

    out: dict = {
        "baseline_scale_m_per_unit": c_base / v_base,
        "baseline_calibrated_m": c_base,
        "rot_error_deg": {
            "raw": {
                "left_right": rot_error_deg(
                    rel(v_rot, 1), rel([e[:3, :3] for e in c_extr], 1)
                )
            },
            "ray_aligned": {
                "left_right": rot_error_deg(
                    rel(a_rot, 1), rel([e[:3, :3] for e in c_extr], 1)
                )
            },
            "ray_alignment_deg": {
                VIEW_NAMES[k]: rot_error_deg(align[k], np.eye(3)) for k in range(n_cams)
            },
        },
        "intrinsics": {},
    }

    for k in range(n_cams):
        Kv = views[k]["K_stored"]
        Kc = K_c[k]
        w0, h0 = views[k]["size"]
        out["intrinsics"][VIEW_NAMES[k]] = {
            "stored_size_wh": [w0, h0],
            "fx_px": {
                "vggt": Kv[0, 0],
                "calib": Kc[0, 0],
                "ratio": Kv[0, 0] / Kc[0, 0],
            },
            "fy_px": {
                "vggt": Kv[1, 1],
                "calib": Kc[1, 1],
                "ratio": Kv[1, 1] / Kc[1, 1],
            },
            "cx_px": {
                "vggt": Kv[0, 2],
                "calib": Kc[0, 2],
                "offset": Kc[0, 2] - Kv[0, 2],
            },
            "cy_px": {
                "vggt": Kv[1, 2],
                "calib": Kc[1, 2],
                "offset": Kc[1, 2] - Kv[1, 2],
            },
        }
    if n_cams < 3:
        return out

    c_rot = [e[:3, :3] for e in c_extr]
    out["rot_error_deg"]["raw"]["left_cam3"] = rot_error_deg(
        rel(v_rot, 2), rel(c_rot, 2)
    )
    out["rot_error_deg"]["ray_aligned"]["left_cam3"] = rot_error_deg(
        rel(a_rot, 2), rel(c_rot, 2)
    )

    s, R, t = umeyama(v_c, c_c)
    resid = np.linalg.norm((s * (R @ v_c.T).T + t) - c_c, axis=1)

    out["umeyama_scale_m_per_unit"] = s
    out["umeyama_residual_mm"] = {n: float(r * 1e3) for n, r in zip(VIEW_NAMES, resid)}
    out["umeyama_rotation_deg"] = rot_error_deg(R, np.eye(3))
    out["umeyama_translation_mm"] = float(np.linalg.norm(t) * 1e3)
    out["baseline_vggt_scaled_m"] = v_base * s
    out["camera_distance_m"] = {
        "calibrated": {
            "left_right": c_base,
            "left_cam3": float(np.linalg.norm(c_c[2] - c_c[0])),
        },
        "vggt_scaled": {
            "left_right": v_base * s,
            "left_cam3": float(np.linalg.norm(v_c[2] - v_c[0]) * s),
        },
    }
    return out


def direct_centre_error_mm(
    views: list[dict], calib: dict, scale: float, n_cams: int
) -> dict:
    """Return each saved metric VGGT centre's distance to the calibrated one.

    There is no fit, just the applied scale. This is the error the delivered
    `scene.npz` actually carries: the scene is only scaled, never rotated or shifted
    onto the calibration.

    Args:
        views: The views of `load_views`.
        calib: The set's calibration.
        scale: The metric scale applied, in metres per VGGT unit.
        n_cams: How many cameras to compare.

    Returns:
        The distance in millimetres, by view name.
    """
    v_c = centres(np.stack([v["extr"] for v in views])[:n_cams]) * scale
    c_c = centres(np.asarray(calib["extrinsics"], np.float64)[:n_cams])
    return {
        VIEW_NAMES[k]: float(np.linalg.norm(v_c[k] - c_c[k]) * 1e3)
        for k in range(n_cams)
    }


def cross_view_agreement(views: list[dict], pts: np.ndarray, vid: np.ndarray) -> dict:
    """Return how far each view's cloud sits from another view's cloud.

    For every ordered pair, the source points kept are those that project inside the
    target image with positive depth, so a field of view that does not overlap cannot
    pollute the number. The value is their nearest-neighbour distance to the target
    view's own points, in millimetres.

    Args:
        views: The views of `load_views`, with their metric `extr_metric`.
        pts: (M, 3) metric points of all views.
        vid: (M,) view index of each point.

    Returns:
        The count, median and 90th percentile of each ordered pair.
    """
    trees = {j: cKDTree(pts[vid == j]) for j in range(len(views))}

    out = {}
    for i in range(len(views)):
        src = pts[vid == i]
        for j in range(len(views)):
            if i == j:
                continue

            # The source points that the target camera sees.
            E = views[j]["extr_metric"]
            K = views[j]["K_stored"]
            w, h = views[j]["size"]
            X = (E[:3, :3] @ src.T).T + E[:3, 3]
            front = X[:, 2] > 1e-3
            uv = (K @ X[front].T).T
            uv = uv[:, :2] / uv[:, 2:]
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            seen = src[front][inside]
            if len(seen) < 100:
                continue

            d, _ = trees[j].query(seen, k=1)
            out[f"{VIEW_NAMES[i]}->{VIEW_NAMES[j]}"] = {
                "n": int(len(d)),
                "median_mm": float(np.median(d) * 1e3),
                "p90_mm": float(np.percentile(d, 90) * 1e3),
            }
    return out


def sibling_agreement(pts: np.ndarray, vid: np.ndarray, ref_scene: Path) -> dict:
    """Compare the cam_left and cam_right cloud with the reference set's.

    Those two cameras never moved and their frames are the same image, so whatever
    distance is left is VGGT run-to-run variation plus the scale convention.

    Args:
        pts: (M, 3) metric points of all views.
        vid: (M,) view index of each point.
        ref_scene: The reference set's `scene.npz`.

    Returns:
        The count, median and 90th percentile of the nearest-neighbour distance.
    """
    z = np.load(ref_scene)
    ref = z["points"][z["view_id"] < 2].astype(np.float64)
    d, _ = cKDTree(ref).query(pts[vid < 2], k=1)
    return {
        "n": int(len(d)),
        "median_mm": float(np.median(d) * 1e3),
        "p90_mm": float(np.percentile(d, 90) * 1e3),
    }


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #


def write_ply(path: Path, pts: np.ndarray, cols: np.ndarray) -> None:
    """Write a binary little-endian PLY with xyz float32 and rgb uchar.

    Args:
        path: The file to write.
        pts: (M, 3) points.
        cols: (M, 3) RGB colours.
    """
    rec = np.empty(
        len(pts),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["red"], rec["green"], rec["blue"] = cols[:, 0], cols[:, 1], cols[:, 2]

    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )

    with path.open("wb") as f:
        f.write(header.encode())
        f.write(rec.tobytes())


def reconstruct(
    scene: Path, name: str, vggt: Callable[[list[Path]], dict[str, np.ndarray]]
) -> None:
    """Reconstruct one set and write its files, in metres where calibrated.

    Args:
        scene: `<save-dir>/scene`.
        name: The set.
        vggt: The model of `vggt_model`.
    """
    set_dir = scene / name
    views = load_views(
        set_dir, vggt([set_dir / "frames" / f"{v}.png" for v in VIEW_NAMES])
    )

    (set_dir / "vggt").mkdir(exist_ok=True)
    for v in views:  # what clean_scene.py reads
        np.savez_compressed(
            set_dir / "vggt" / f"{v['name']}.npz",
            depth=v["depth"].astype(np.float16),
            depth_conf=v["conf"].astype(np.float16),
        )

    pts, cols, vid, conf = build_cloud(views)

    # The metric scale: from the set's own calibration, else from its reference set's
    # baseline.
    calib_path = set_dir / "calibration.npz"
    ref = CALIB_REF.get(name)
    ref_path = scene / ref / "calibration.npz" if ref else None
    calib = None
    n_cams = 0

    if calib_path.exists():
        calib = dict(np.load(calib_path, allow_pickle=True))
        n_cams = 3
        cmp_ = compare(views, calib, n_cams)
        scale = cmp_["umeyama_scale_m_per_unit"]
        source = f"umeyama-3cam:{name}"
    elif ref_path is not None and ref_path.exists():
        calib = dict(np.load(ref_path, allow_pickle=True))
        n_cams = 2

        cmp_ = {
            "reference_set": ref,
            "note": "cam_3 was bumped, so only cam_left/cam_right of set "
            f"{ref} apply; scale from their calibrated baseline",
            **compare(views, calib, n_cams),
        }

        scale = cmp_["baseline_scale_m_per_unit"]
        source = f"baseline-left-right:{ref}"
    else:
        cmp_ = {"note": "no calibration available"}
        scale = 1.0
        source = "none (up to scale)"

    pts = (pts * scale).astype(np.float64)
    extr = np.stack([v["extr"] for v in views])
    extr[:, :3, 3] *= scale
    for k, v in enumerate(views):
        v["extr_metric"] = extr[k]
    K = np.stack([v["K_stored"] for v in views])
    size = np.array([v["size"] for v in views], np.int32)

    # The checks of the metric scene.
    if calib is not None:
        cmp_["direct_centre_error_mm"] = direct_centre_error_mm(
            views, calib, scale, n_cams
        )
        cmp_["intrinsics_source"] = str(calib.get("intrinsics_source", "unknown"))
    cmp_["cross_view_agreement"] = cross_view_agreement(views, pts, vid)
    ref_scene = scene / ref / "scene.npz" if ref else None
    if ref_scene is not None and ref_scene.exists():
        cmp_["sibling_agreement"] = {
            "vs_set": ref,
            **sibling_agreement(pts, vid, ref_scene),
        }

    np.savez(
        set_dir / "scene.npz",
        points=pts.astype(np.float32),
        colors=cols,
        view_id=vid,
        conf=conf,
        extrinsics=extr.astype(np.float32),
        K=K.astype(np.float32),
        image_size=size,
        scale=np.float64(scale),
        scale_source=np.str_(source),
        metric=np.bool_(calib is not None),
        view_names=np.array(VIEW_NAMES),
    )
    write_ply(set_dir / "scene.ply", pts.astype(np.float32), cols)

    lo = pts.min(0)
    hi = pts.max(0)
    cmp_["scale_m_per_unit"] = scale
    cmp_["scale_source"] = source
    cmp_["metric"] = calib is not None
    cmp_["points_per_view"] = {
        n: int((vid == k).sum()) for k, n in enumerate(VIEW_NAMES)
    }

    cmp_["bbox_m"] = {
        "min": lo.tolist(),
        "max": hi.tolist(),
        "extent": (hi - lo).tolist(),
    }
    (set_dir / "comparison.json").write_text(json.dumps(cmp_, indent=2, default=float))

    print(f"\n=== {name} -> {set_dir}")
    print(json.dumps(cmp_, indent=2, default=float))


def main() -> None:
    """Reconstruct every set given."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--save-dir",
        type=Path,
        required=True,
        help="the ground truth's root: <save-dir>/scene/<set>/",
    )
    ap.add_argument(
        "--sets", nargs="+", default=SETS, choices=SETS, help="camera sets to process"
    )
    args = ap.parse_args()

    vggt = vggt_model()
    for name in args.sets:
        reconstruct(args.save_dir / "scene", name, vggt)


if __name__ == "__main__":
    main()
