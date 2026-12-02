"""BetterRobot's viewer on the climb_wall_3 ground-truth scenes.

Shows one set of `<save-dir>/scene/` at a time. It draws the metric coloured point cloud
from `scene.npz`, or with the `cloud` dropdown the cleaned `scene_clean.npz` (the three
VGGT views, toggled separately in the Layers section). It draws the VGGT camera frustums
in orange and, where `calibration.npz` exists, the chessboard-calibrated ones in cyan,
so the two solutions can be eyeballed against each other. Each frustum is drawn from
that camera's full K, so a shifted principal point or fx != fy is visible as a leaning
or non-square pyramid. World = cam_left, metres.

    uv run python bvr_datasets/peter/gt/view_gt.py --save-dir <root>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from better_robot.viewer import CameraLayer, PointsLayer, Theme, Viewer

from bvr.viewer.layers import camera_poses

VIEW_NAMES = ["cam_left", "cam_right", "cam_3"]
VGGT_COLOR = (1.0, 140 / 255, 0.0)
CALIB_COLOR = (0.0, 200 / 255, 1.0)
FRUSTUM_SCALE = 0.15


def frustums(
    name: str, cameras: np.lib.npyio.NpzFile, color: tuple[float, float, float]
) -> list[CameraLayer]:
    """Return one frustum layer per view of a camera file.

    Args:
        name: The prefix of the layer names.
        cameras: The file, with `extrinsics` (3, 4, 4) camera-from-world, `K`
            (3, 3, 3) and `image_size` (3, 2) as (W, H).
        color: The frustums' RGB colour in [0, 1].
    """
    poses = camera_poses(cameras["extrinsics"])

    return [
        CameraLayer(
            f"{name}_{view}",
            poses[k],
            intrinsics=cameras["K"][k],
            scale=FRUSTUM_SCALE,
            color=color,
            size=(int(cameras["image_size"][k][0]), int(cameras["image_size"][k][1])),
        )
        for k, view in enumerate(VIEW_NAMES)
    ]


def show(viewer: Viewer, set_dir: Path, cloud: str, point_size: float) -> None:
    """Replace what the viewer shows by one set: its cloud and its cameras.

    Args:
        viewer: The viewer.
        set_dir: The set's folder.
        cloud: "raw" for `scene.npz`, "clean" for `scene_clean.npz`.
        point_size: The size of the points.
    """
    for tag in viewer.tags:
        viewer.remove(tag)

    scene = set_dir / ("scene_clean.npz" if cloud == "clean" else "scene.npz")
    if not scene.exists():
        print(f"[view_gt] {scene} missing — run clean_scene.py", flush=True)
        return

    z = np.load(scene)

    # One points layer per view, so each can be toggled.
    for k, view in enumerate(VIEW_NAMES):
        mine = z["view_id"] == k
        viewer.add(
            PointsLayer(
                "points",
                z["points"][mine],
                colors=z["colors"][mine] / 255.0,
                point_size=point_size,
            ),
            tags=view,
        )

    viewer.add(frustums("vggt", z, VGGT_COLOR), tags="vggt")
    calibration = set_dir / "calibration.npz"
    if calibration.exists():
        calibrated = frustums(
            "calib", np.load(calibration, allow_pickle=True), CALIB_COLOR
        )
        viewer.add(calibrated, tags="calibrated")

    unit = "m/unit" if bool(z["metric"]) else "units (NOT metric)"
    print(
        f"[view_gt] {set_dir.name}: {len(z['points'])} pts | "
        f"scale {float(z['scale']):.4f} {unit} "
        f"({str(z['scale_source'])}) | "
        f"calib {'yes' if calibration.exists() else 'no'}",
        flush=True,
    )


def main() -> None:
    """Serve the viewer on the ground-truth scenes, one set at a time."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--save-dir",
        type=Path,
        required=True,
        help="the ground truth's root: <save-dir>/scene/<set>/",
    )
    ap.add_argument("--port", type=int, default=8083)
    ap.add_argument("--point-size", type=float, default=0.006)
    args = ap.parse_args()

    scene = args.save_dir / "scene"
    sets = sorted(p.parent.name for p in scene.glob("*/scene.npz"))
    if not sets:
        raise FileNotFoundError(
            f"no <set>/scene.npz under {scene} — run reconstruct_vggt.py first"
        )

    # World = cam_left, y down.
    viewer = Viewer(host="0.0.0.0", port=args.port, theme=Theme(up="-y"), ground=False)
    shown = {"set": sets[0], "cloud": "raw", "point_size": args.point_size}

    def redraw(**change: str) -> None:
        """Show the set and the cloud the change names."""
        shown.update(change)
        show(viewer, scene / shown["set"], shown["cloud"], shown["point_size"])

    def resize(point_size: float) -> None:
        """Set the size of every points layer."""
        shown["point_size"] = point_size
        for layer in viewer.layers:
            if isinstance(layer, PointsLayer):
                layer.set_point_size(point_size)

    # The sidebar: the set, the cloud and the point size.
    viewer.sidebar.dropdown(
        "scene",
        "set",
        options=sets,
        value=sets[0],
        on_change=lambda value: redraw(set=value),
    )

    viewer.sidebar.dropdown(
        "scene",
        "cloud",
        options=("raw", "clean"),
        value="raw",
        on_change=lambda value: redraw(cloud=value),
    )

    viewer.sidebar.slider(
        "scene",
        "point size",
        low=0.001,
        high=0.05,
        step=0.001,
        value=args.point_size,
        on_change=resize,
    )

    redraw()
    print(f"[view_gt] {len(sets)} set(s) at {viewer.url}", flush=True)
    viewer.serve()


if __name__ == "__main__":
    main()
