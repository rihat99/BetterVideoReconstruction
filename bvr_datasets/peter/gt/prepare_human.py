"""Build the per-clip working tree for the climb_wall_3 human ground truth.

For every selected clip of `peter/climb_wall_3/` this writes `<save-dir>/human/<clip>/`,
from the set's scene in `<save-dir>/scene/<set>/` (`calibration.npz`,
`scene_calib.npz`; `scene.npz` for 16b and 16c):

* `views/<view>/video.mp4`: the clip's three cameras, undistorted with the chessboard
  calibration and, for `cam_3`, turned upright (the camera was mounted 90 degrees off;
  the people detectors need people standing up). Every view is cut to the same frame
  count.
* `views/<view>/vggt/camera.npz`: the calibrated pinhole camera in the layout the
  SAM-3D-Body stage reads (normalized intrinsics per frame), so the standard stage CLIs
  run on each view unchanged.
* `cameras.npz`: the three calibrated cameras (camera-from-world, world = cam_left,
  metres) the multi-view fit uses, and each one's lag behind cam_left (`frame_offset`,
  the chessboard's, from the set's `calibration.npz`).
* `geometry/scene.npz` and `geometry/transform.npz`: the set's cleaned human-free scene
  cloud with outward normals, and a cam_left transform, in the pipeline's formats
  (`bvr-scene`, `bvr-transform`). `geometry/wall.npz`: the wall's plane.
* `geocalib/gravity.npz`: the inclination's gravity, copied from the single-view run
  (same world, the cam_left camera frame).
* `sensor_forces.npz`: the four boards' measured forces per video frame, rotated into
  the world (the per-inclination board-to-world map of
  `bvr_datasets/peter/sensor_forces.py`).

The camera set (cam_3 pose) follows the recording, see
`bvr_datasets.peter.gt.extract_frames`. Sets without their own calibration (16b, 16c:
cam_3 was bumped) take cam_3's pose from the scaled VGGT solution and its intrinsics
from set 16.

Once the model steps have run on the views (`views/<view>/sapiens/pose.npz`), `--cam3`
completes `cameras.npz` for the fit (`solve_cam3`): cam_3's pose re-solved from the
climber, the pose before in `extrinsics_before_pnp`, and each camera's keypoint spread
`view_sigma_px`.

    uv run python bvr_datasets/peter/gt/prepare_human.py --save-dir <root> \\
        --clips <clip>,<clip>,... [--cam3]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch

from bvr import files, paths
from bvr.geometry.intrinsics import normalize_K
from bvr.geometry.normals import estimate_point_normals
from bvr_datasets.paths import PETER
from bvr_datasets.peter.gt.extract_frames import SETS
from bvr_datasets.peter.gt.reconstruct_vggt import CALIB_REF, VIEW_NAMES
from bvr_datasets.peter.sensor_forces import R_CW3_WALL_TO_WORLD, per_frame

CLIPS_DIR = PETER / "climb_wall_3"
SINGLE_OUT = PETER / "out_climb_wall_3_single"
FPS = 30.0
# A keypoint places cam_3 when Sapiens scores it at least this in all three cameras ...
CAM3_MIN_SCORE = 0.6
# ... and it lies within this distance (px) of its epipolar line in the front pair.
CAM3_MAX_EPIPOLAR_PX = 4.0


def camera_set(clip: str) -> str:
    """Return the camera set (cam_3 pose) of a clip from its recording name.

    Args:
        clip: The clip, `<recording>_part<n>`.

    Raises:
        KeyError: No set holds the recording.
    """
    recording = clip.rsplit("_part", 1)[0]
    for name, spec in SETS.items():
        if recording in spec["recordings"]:
            return name
    raise KeyError(f"{clip}: recording {recording} is in no camera set")


def load_cameras(scene: Path, set_name: str) -> dict:
    """Return a set's calibrated cameras; cam_3 from VGGT when uncalibrated.

    Args:
        scene: `<save-dir>/scene`.
        set_name: The camera set.

    Returns:
        `K` (3, 3, 3), `dist` (3, 5), `extrinsics` (3, 4, 4) camera-from-world,
        `image_size` (3, 2), `frame_offset` (3,) each view's lag behind cam_left in
        frames (the chessboard's), and `cam3_pose_source`.
    """
    calib = np.load(
        scene / CALIB_REF.get(set_name, set_name) / "calibration.npz", allow_pickle=True
    )
    assert [str(v) for v in calib["view_names"]] == VIEW_NAMES
    extr = np.asarray(calib["extrinsics"], np.float64).copy()

    cam3_source = "chessboard"
    if set_name in CALIB_REF:
        cloud = np.load(scene / set_name / "scene.npz")
        extr[2] = np.asarray(cloud["extrinsics"][2], np.float64)
        cam3_source = f"vggt ({str(cloud['scale_source'])})"
        print(
            f"  cam_3 pose of set {set_name} is NOT calibrated — "
            "using the scaled VGGT pose"
        )

    return {
        "K": np.asarray(calib["K"], np.float64),
        "dist": np.asarray(calib["dist"], np.float64),
        "extrinsics": extr,
        "image_size": np.asarray(calib["image_size"], int),
        "frame_offset": np.array([0, *calib["frame_offset"]], np.int32),
        "cam3_pose_source": cam3_source,
    }


def count_frames(video: Path) -> int:
    """Return the number of frames OpenCV decodes from a video.

    Args:
        video: The video file.
    """
    cap = cv2.VideoCapture(str(video))
    n = 0
    while cap.read()[0]:
        n += 1
    return n


def write_video(
    src: Path,
    dst: Path,
    n_frames: int,
    K: np.ndarray,
    dist: np.ndarray,
    size_wh: tuple[int, int],
    rotate: bool,
) -> None:
    """Turn and undistort the frames of a video, and encode the first ones.

    Args:
        src: The recorded video.
        dst: The video to write.
        n_frames: How many frames to encode.
        K: (3, 3) the camera's intrinsics, kept for the undistorted image.
        dist: (5,) the camera's distortion.
        size_wh: (W, H) of the frame after turning.
        rotate: Whether to turn each frame 90 degrees clockwise first (cam_3).

    Raises:
        RuntimeError: The video runs out of frames, ffmpeg fails, or the written
            video has another frame count.
    """
    w, h = size_wh
    map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_16SC2)
    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "12",
        "-pix_fmt",
        "yuv420p",
        str(dst),
    ]

    cap = cv2.VideoCapture(str(src))
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for _ in range(n_frames):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"{src}: ran out of frames before {n_frames}")
            if rotate:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            assert frame.shape[:2] == (h, w), (frame.shape, size_wh)
            enc.stdin.write(cv2.remap(frame, map1, map2, cv2.INTER_LINEAR).tobytes())
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on {dst}")

    got = count_frames(dst)
    if got != n_frames:
        raise RuntimeError(f"{dst}: wrote {got} frames, expected {n_frames}")


def write_view_camera(
    view_dir: Path,
    K: np.ndarray,
    extr: np.ndarray,
    size_wh: tuple[int, int],
    n_frames: int,
) -> None:
    """Write a view's camera in the vggt/camera.npz layout SAM-3D-Body reads.

    Args:
        view_dir: The view's folder.
        K: (3, 3) intrinsics in pixels.
        extr: (4, 4) camera-from-world.
        size_wh: (W, H) image size.
        n_frames: How many frames the camera covers.
    """
    w, h = size_wh
    idx = np.arange(n_frames, dtype=np.int32)
    (view_dir / "vggt").mkdir(parents=True, exist_ok=True)

    np.savez(
        view_dir / "vggt" / "camera.npz",
        extrinsics=np.repeat(extr[None].astype(np.float32), n_frames, 0),
        intrinsics=np.repeat(
            normalize_K(K, h, w)[None].astype(np.float32), n_frames, 0
        ),
        intrinsics_px=np.repeat(K[None].astype(np.float32), n_frames, 0),
        frame_indices=idx,
        view_ids=np.zeros(n_frames, np.int32),
        image_height=np.int32(h),
        image_width=np.int32(w),
        num_frames=np.int32(n_frames),
        scale=np.str_("metric"),
        source=np.str_("chessboard calibration (prepare_human.py)"),
    )


def wall_plane(
    points: np.ndarray,
    normals: np.ndarray,
    camera: np.ndarray,
    tol_m: float = 0.015,
    iters: int = 400,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit the wall's plane by RANSAC over the points that face the camera.

    Only points whose own normal is within 50 deg of the direction to the camera vote,
    so the floor and the side walls cannot win. The plane is refined by a least-squares
    fit to its inliers.

    Args:
        points: (M, 3) cloud points.
        normals: (M, 3) their normals.
        camera: (3,) the camera's centre.
        tol_m: The inlier distance to the plane, in metres.
        iters: RANSAC iterations.
        seed: The seed of the samples.

    Returns:
        (3,) normal pointing toward the camera (out of the wall), (3,) a point of the
        plane, and the fraction of all points within `tol_m` of it.
    """
    rng = np.random.default_rng(seed)
    to_cam = camera[None] - points
    to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True) + 1e-9
    facing = (normals * to_cam).sum(1) > np.cos(np.radians(50.0))
    cand = points[facing] if facing.sum() > 1000 else points
    sample = cand[rng.choice(len(cand), min(len(cand), 60000), replace=False)]

    best_n = None
    best_p = None
    best_count = -1
    for _ in range(iters):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)

        count = int((np.abs((sample - a) @ n) < tol_m).sum())
        if count > best_count:
            best_n = n
            best_p = a
            best_count = count

    # Refine on the inliers of the best plane.
    inl = sample[np.abs((sample - best_p) @ best_n) < tol_m]
    centre = inl.mean(0)
    _, _, vt = np.linalg.svd(inl - centre, full_matrices=False)
    normal = vt[2]
    if (camera - centre) @ normal < 0:
        normal = -normal
    frac = float((np.abs((points - centre) @ normal) < tol_m).mean())
    return normal, centre, frac


def write_scene(
    clip_dir: Path, scene: Path, set_name: str, cams: dict, n_frames: int
) -> None:
    """Write the set's wall cloud, wall plane and cam_left transform.

    The cloud is `scene_calib.npz` (rebuilt in the calibrated cameras' frame) when the
    set has one, else the older `scene_clean.npz` (VGGT's own poses, similarity-aligned:
    cm to dm off the calibrated cameras at the wall). The files are in the pipeline's
    layout.

    Args:
        clip_dir: The clip's tree.
        scene: `<save-dir>/scene`.
        set_name: The camera set.
        cams: The cameras of `load_cameras`, or the stored `cameras.npz`.
        n_frames: The clip's frame count.
    """
    src = scene / set_name / "scene_calib.npz"
    if not src.exists():
        src = scene / set_name / "scene_clean.npz"
        print(
            f"  WARNING: {set_name} has no scene_calib.npz — "
            "using the VGGT-frame scene_clean.npz"
        )

    z = np.load(src)
    pts = np.asarray(z["points"], np.float32)

    # Normals are oriented toward the nearest camera, so they must come from the
    # CALIBRATED rig (the pose saved before the per-clip cam_3 PnP): every clip of a set
    # then gets the same normals and the same wall plane, and a badly placed cam_3
    # cannot flip the wall.
    rig = (
        cams["extrinsics_before_pnp"]
        if "extrinsics_before_pnp" in cams
        else cams["extrinsics"]
    )
    centres = np.stack([-e[:3, :3].T @ e[:3, 3] for e in rig]).astype(np.float32)
    normals = estimate_point_normals(
        torch.from_numpy(pts), torch.from_numpy(centres), k=16
    ).numpy()

    source = np.str_(str(src.relative_to(scene.parent)))
    files.save_npz(
        clip_dir / paths.SCENE,
        "bvr-scene",
        points=pts,
        colors=np.asarray(z["colors"]),
        confidence=np.asarray(z["conf"], np.float32),
        normals=normals,
        view_id=np.asarray(z["view_id"]),
        metric=np.bool_(True),
        scale=np.float32(1.0),
        source=source,
        camera_set=np.str_(set_name),
    )

    normal, point, inliers = wall_plane(pts, normals, centres[0])
    np.savez(
        clip_dir / "geometry" / "wall.npz",
        normal=normal.astype(np.float32),
        point=point.astype(np.float32),
        inlier_frac=np.float32(inliers),
        source=source,
        note=np.str_(
            "the climbing wall's plane: normal points out of the wall toward the "
            "cameras; holds stand in front of it, nothing of the climber can be "
            "behind it"
        ),
    )
    print(
        f"  wall plane: normal {normal.round(3)}, {inliers:.0%} of the cloud "
        "within 1.5 cm"
    )

    K_left = cams["K"][0].astype(np.float32)
    w, h = (int(x) for x in cams["image_size"][0])
    files.save_npz(
        clip_dir / paths.TRANSFORM,
        "bvr-transform",
        scale=np.float32(1.0),
        metric=np.bool_(True),
        static_camera=np.bool_(True),
        extrinsics=np.repeat(np.eye(4, dtype=np.float32)[None], n_frames, 0),
        intrinsics_px_orig=np.repeat(K_left[None], n_frames, 0),
        intrinsics=np.repeat(
            normalize_K(K_left, h, w)[None].astype(np.float32), n_frames, 0
        ),
        frame_indices=np.arange(n_frames, dtype=np.int32),
        image_height=np.int32(h),
        image_width=np.int32(w),
        fps=np.float32(FPS),
        scale_method=np.str_("chessboard calibration (metres)"),
    )


def write_sensor_forces(clip: str, clip_dir: Path, n_frames: int) -> None:
    """Write the board forces per video frame, in the world and board frames.

    The world forces are the reaction on the climber.

    Args:
        clip: The clip, whose name holds its inclination.
        clip_dir: The clip's tree.
        n_frames: N, the clip's frame count.
    """
    z = np.load(CLIPS_DIR / clip / "forces.npz", allow_pickle=True)
    incl = clip.split("_")[1]

    # (N, 4, 3) in the board frame.
    board = per_frame(
        np.asarray(z["forces"], np.float32),
        float(z["fps"]) / float(z["video_fps"]),
        n_frames,
    )
    rotation = R_CW3_WALL_TO_WORLD[incl]
    reaction = -(board @ rotation.T)

    np.savez(
        clip_dir / "sensor_forces.npz",
        reaction_world=reaction.astype(np.float32),
        total_world=reaction.sum(1).astype(np.float32),
        board_frame=board.astype(np.float32),
        limbs=np.asarray(z["limbs"]),
        R_board_to_world=rotation,
        wall_decline_deg=np.float32(z["wall_decline_deg"]),
        video_fps=np.float32(z["video_fps"]),
        source=z["source"],
        note=np.str_(
            "reaction_world = force ON the climber, world = cam_left camera frame; "
            "board_frame = the logged per-limb force in the board frame "
            "(+x up the wall, +y right, +z out toward the climber)"
        ),
    )


def prepare(
    root: Path, clip: str, skip_existing: bool, scene_only: bool = False
) -> None:
    """Write the working tree of one clip.

    Args:
        root: `<save-dir>`.
        clip: The clip.
        skip_existing: Skip a complete clip, and a view video of the right length.
        scene_only: Only rewrite `geometry/` from the set's wall cloud.
    """
    clip_dir = root / "human" / clip
    scene = root / "scene"

    # A rebuilt wall cloud: refresh geometry/ only (cameras.npz keeps its frame
    # offsets).
    if scene_only:
        cams = np.load(clip_dir / "cameras.npz", allow_pickle=True)
        write_scene(
            clip_dir, scene, str(cams["camera_set"]), cams, int(cams["num_frames"])
        )
        print(f"{clip}: scene refreshed")
        return

    # clip.json is written last, so it marks a complete clip.
    if skip_existing and (clip_dir / "clip.json").exists():
        print(f"{clip}: prepared, skipped")
        return

    set_name = camera_set(clip)
    print(f"{clip}: camera set {set_name}")
    cams = load_cameras(scene, set_name)
    src_dir = CLIPS_DIR / clip
    forces = np.load(src_dir / "forces.npz")
    assert float(forces["video_fps"]) == FPS, (clip, float(forces["video_fps"]))

    # Every view is cut to the shortest of the videos and the force record.
    n_frames = min(
        int(forces["n_frames"]),
        *(count_frames(src_dir / f"{v}.mp4") for v in VIEW_NAMES),
    )

    for k, view in enumerate(VIEW_NAMES):
        size = (int(cams["image_size"][k][0]), int(cams["image_size"][k][1]))
        view_dir = clip_dir / "views" / view
        video = view_dir / "video.mp4"
        if not (skip_existing and video.exists() and count_frames(video) == n_frames):
            write_video(
                src_dir / f"{view}.mp4",
                video,
                n_frames,
                cams["K"][k],
                cams["dist"][k],
                size,
                rotate=(view == "cam_3"),
            )

        write_view_camera(view_dir, cams["K"][k], cams["extrinsics"][k], size, n_frames)
        print(f"  {view}: {n_frames} frames {size[0]}x{size[1]} undistorted -> {video}")

    np.savez(
        clip_dir / "cameras.npz",
        view_names=np.array(VIEW_NAMES),
        K=cams["K"].astype(np.float32),
        extrinsics=cams["extrinsics"].astype(np.float32),
        image_size=cams["image_size"],
        dist_removed=cams["dist"].astype(np.float32),
        camera_set=np.str_(set_name),
        # per-view lag behind cam_left, in frames; the fit shifts each view by it
        frame_offset=cams["frame_offset"],
        cam3_pose_source=np.str_(cams["cam3_pose_source"]),
        num_frames=np.int32(n_frames),
        fps=np.float32(FPS),
        world=np.str_("cam_left camera frame, metres"),
    )

    write_scene(clip_dir, scene, set_name, cams, n_frames)
    gravity = SINGLE_OUT / clip / "geocalib" / "gravity.npz"
    (clip_dir / "geocalib").mkdir(exist_ok=True)
    shutil.copy2(gravity, clip_dir / "geocalib" / "gravity.npz")
    write_sensor_forces(clip, clip_dir, n_frames)

    (clip_dir / "clip.json").write_text(
        json.dumps(
            {
                "clip": clip,
                "camera_set": set_name,
                "num_frames": n_frames,
                "cam3_pose_source": cams["cam3_pose_source"],
                "source_videos": str(src_dir.relative_to(PETER.parent)),
                "gravity": str(gravity.relative_to(PETER.parent)),
            },
            indent=2,
        )
        + "\n"
    )


def solve_cam3(clip_dir: Path) -> None:
    """Re-solve cam_3's pose from the climber and write the keypoint spreads.

    The front pair is calibrated and never moved; cam_3 was knocked between recordings
    (16b and 16c start from VGGT's pose). Sapiens keypoints that all three cameras are
    sure of and the front pair agrees on are triangulated by the front pair. cam_3's
    pose is solved from them (RANSAC, then Levenberg-Marquardt, from the pose before),
    and it replaces that pose only if it lowers cam_3's median reprojection error.
    `view_sigma_px` is the front pair's median epipolar distance for each of the two,
    and cam_3's median reprojection error at the pose kept. A rerun starts again from
    `extrinsics_before_pnp`. `extrinsics_before_pnp` and `view_sigma_px` go into
    `cameras.npz`.

    Args:
        clip_dir: The clip's tree, after the model steps ran on its views.

    Raises:
        RuntimeError: Fewer than 200 keypoints place cam_3, or PnP fails or keeps
            fewer than 100 inliers.
    """
    with np.load(clip_dir / "cameras.npz") as stored:
        cams = dict(stored)

    K = cams["K"].astype(np.float64)
    before = cams.setdefault("extrinsics_before_pnp", cams["extrinsics"]).astype(
        np.float64
    )
    source = str(
        cams.setdefault("cam3_pose_source_before_pnp", cams["cam3_pose_source"])
    )

    # The keypoints all three cameras are sure of, on cam_left's clock.
    offsets = cams["frame_offset"]
    frames = int(cams["num_frames"]) - int(offsets.max())
    detected = [
        files.load_npz(clip_dir / "views" / view / paths.SAPIENS_POSE, "bvr-keypoints")
        for view in VIEW_NAMES
    ]

    frame, point = np.nonzero(
        np.all(
            [
                found["keypoint_scores"][0, offset : offset + frames] >= CAM3_MIN_SCORE
                for found, offset in zip(detected, offsets)
            ],
            axis=0,
        )
    )
    left, right, side = (
        found["keypoints"][0, offset + frame, point].astype(np.float64)
        for found, offset in zip(detected, offsets)
    )

    # Those the front pair agrees on, triangulated by the front pair.
    epipolar = epipolar_px(left, right, before[0], K[0], before[1], K[1])
    agree = epipolar <= CAM3_MAX_EPIPOLAR_PX
    if agree.sum() < 200:
        raise RuntimeError(f"{clip_dir.name}: only {agree.sum()} keypoints place cam_3")

    world = cv2.triangulatePoints(
        K[0] @ before[0, :3], K[1] @ before[1, :3], left[agree].T, right[agree].T
    )
    world, side = (world[:3] / world[3]).T, side[agree]

    def reprojection_px(extrinsics: np.ndarray) -> float:
        """Return cam_3's median reprojection error at a pose, in pixels."""
        pixels = (world @ extrinsics[:3, :3].T + extrinsics[:3, 3]) @ K[2].T
        return float(
            np.median(np.linalg.norm(pixels[:, :2] / pixels[:, 2:] - side, axis=1))
        )

    # cam_3's pose: RANSAC, then Levenberg-Marquardt on the inliers.
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        world,
        side,
        K[2],
        None,
        rvec=cv2.Rodrigues(before[2, :3, :3])[0],
        tvec=before[2, :3, 3].copy(),
        useExtrinsicGuess=True,
        iterationsCount=3000,
        reprojectionError=8.0,
        confidence=0.999,
    )
    if not ok or inliers is None or len(inliers) < 100:
        raise RuntimeError(
            f"{clip_dir.name}: PnP of cam_3 failed "
            f"({0 if inliers is None else len(inliers)} inliers)"
        )

    rvec, tvec = cv2.solvePnPRefineLM(
        world[inliers[:, 0]], side[inliers[:, 0]], K[2], None, rvec, tvec
    )
    solved = np.eye(4)
    solved[:3, :3], solved[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()

    # Keep the solved pose only if it reprojects better.
    error_before = reprojection_px(before[2])
    error_after = reprojection_px(solved)
    better = error_after < error_before
    cams["extrinsics"] = np.concatenate(
        [before[:2], (solved if better else before[2])[None]]
    ).astype(np.float32)
    cams["cam3_pose_source"] = np.str_(
        f"pnp-sapiens (from {source})" if better else source
    )

    cams["view_sigma_px"] = np.array(
        [np.median(epipolar)] * 2 + [min(error_before, error_after)], np.float32
    )
    np.savez(clip_dir / "cameras.npz", **cams)

    print(
        f"{clip_dir.name}: {agree.sum()} keypoints, {len(inliers)} inliers; "
        "cam_3 median reprojection "
        f"{error_before:.1f} -> {error_after:.1f} px, "
        f"{'solved pose' if better else 'pose before'} kept; "
        f"view_sigma_px {cams['view_sigma_px'].round(2)}"
    )


def epipolar_px(
    pixels_a: np.ndarray,
    pixels_b: np.ndarray,
    extrinsics_a: np.ndarray,
    K_a: np.ndarray,
    extrinsics_b: np.ndarray,
    K_b: np.ndarray,
) -> np.ndarray:
    """Return the symmetric epipolar distance of pixel pairs of two cameras.

    It is the mean of each pixel's distance to the other's epipolar line.

    Args:
        pixels_a: (M, 2) pixels of camera a.
        pixels_b: (M, 2) the matching pixels of camera b.
        extrinsics_a: (4, 4) camera-from-world of camera a.
        K_a: (3, 3) intrinsics of camera a.
        extrinsics_b: (4, 4) camera-from-world of camera b.
        K_b: (3, 3) intrinsics of camera b.

    Returns:
        (M,) distance in pixels.
    """
    relative = extrinsics_b @ np.linalg.inv(extrinsics_a)
    t = relative[:3, 3]
    skew = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    fundamental = np.linalg.inv(K_b).T @ skew @ relative[:3, :3] @ np.linalg.inv(K_a)

    a, b = (
        np.c_[pixels_a, np.ones(len(pixels_a))],
        np.c_[pixels_b, np.ones(len(pixels_b))],
    )
    line_b, line_a = a @ fundamental.T, b @ fundamental
    residual = np.abs((b * line_b).sum(axis=1))

    return (
        0.5
        * residual
        * (
            1 / np.linalg.norm(line_b[:, :2], axis=1)
            + 1 / np.linalg.norm(line_a[:, :2], axis=1)
        )
    )


def main() -> None:
    """Write the working tree of every clip given, or complete it with --cam3."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--save-dir",
        type=Path,
        required=True,
        help="the ground truth's root: <save-dir>/human/<clip>/",
    )
    ap.add_argument(
        "--clips",
        required=True,
        help="comma-separated clip names of peter/climb_wall_3/",
    )

    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument(
        "--scene-only",
        action="store_true",
        help="only rewrite geometry/ from the set's wall cloud",
    )

    ap.add_argument(
        "--cam3",
        action="store_true",
        help=(
            "after the model steps on the views: "
            "re-solve cam_3's pose from the climber's keypoints"
        ),
    )
    args = ap.parse_args()

    for clip in [c.strip() for c in args.clips.split(",") if c.strip()]:
        if args.cam3:
            solve_cam3(args.save_dir / "human" / clip)
        else:
            prepare(args.save_dir, clip, args.skip_existing, scene_only=args.scene_only)


if __name__ == "__main__":
    main()
