"""Pick one people-free frame per camera for every climb_wall_3 camera set-up.

The cameras were static within an inclination (checked with ORB + homography:
0-1 px between recordings), except ``cam_3`` at 16 degrees, which was bumped
twice (three poses, 40-47 px apart). So there are five camera sets: ``00``,
``16`` (cam_3 pose of a_16_01 / b_16_01, the one the calibration video saw),
``16b`` (a_16_02, a_16_03, b_16_02), ``16c`` (b_16_03) and ``32``. Frame 0
of the recording ``--frames`` names for a set and camera is used, so that
recording must start with nobody in shot. ``cam_3`` was mounted 90 degrees off:
its frames are rotated to upright (real "down" was the image's right edge, so a
90-degree clockwise turn).

Writes `<save-dir>/scene/<set>/frames/<cam>.png` and `frames.json`, which lists the
recordings it read under `source_recording`. The stored ground truth's root is
`<data root>/peter/climb_wall_3_gt`.

    uv run python bvr_datasets/peter/gt/extract_frames.py --save-dir <root> \\
        --frames 00:cam_left=<recording> 00:cam_right=<recording> ... \\
        32:cam_3=<recording>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


from bvr_datasets.paths import PETER

ORIG = PETER / "climb_wall_3_orig"
CAMS = ["cam_left", "cam_right", "cam_3"]

# set -> (calibration folder or None, recordings using this cam_3 pose)
SETS: dict[str, dict] = {
    "00": {
        "calibration": "calibration_00",
        "recordings": ["a_00_01", "a_00_02", "b_00_01", "b_00_02"],
    },
    "16": {"calibration": "calibration_16", "recordings": ["a_16_01", "b_16_01"]},
    "16b": {"calibration": None, "recordings": ["a_16_02", "a_16_03", "b_16_02"]},
    "16c": {"calibration": None, "recordings": ["b_16_03"]},
    "32": {
        "calibration": "calibration_32",
        "recordings": ["a_32_01", "a_32_02", "b_32_01", "b_32_02"],
    },
}
FRAME = 0


def read_frame(video: Path, index: int) -> cv2.typing.MatLike:
    """Read one frame of a video.

    Args:
        video: The video file.
        index: The frame to read, counted from 0.

    Returns:
        The frame as OpenCV decodes it (BGR).

    Raises:
        RuntimeError: OpenCV cannot read that frame.
    """
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"cannot read frame {index} of {video}")
    return frame


def upright(cam: str, frame: cv2.typing.MatLike) -> cv2.typing.MatLike:
    """Rotate a frame of cam_3 to upright; the other cameras are already level.

    Args:
        cam: The camera name.
        frame: The raw frame of that camera.

    Returns:
        The frame turned 90 degrees clockwise for cam_3, else `frame` itself.
    """
    return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE) if cam == "cam_3" else frame


def main() -> None:
    """Write the people-free frame of every camera of every set, and frames.json."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--save-dir",
        type=Path,
        required=True,
        help="the ground truth's root: <save-dir>/scene/<set>/",
    )

    ap.add_argument(
        "--frames",
        nargs="+",
        required=True,
        metavar="SET:CAMERA=RECORDING",
        help=(
            "for every set and camera, a recording of that set whose frame 0 shows "
            "the wall with nobody in shot"
        ),
    )

    args = ap.parse_args()

    # Exactly one recording for every set and camera.
    expected = [f"{name}:{cam}" for name in SETS for cam in CAMS]
    chosen = dict(item.partition("=")[::2] for item in args.frames)
    if missing := [key for key in expected if not chosen.get(key)]:
        ap.error(
            f"--frames lacks {', '.join(missing)}: one SET:CAMERA=RECORDING for every "
            "set and camera"
        )

    if unknown := sorted(set(chosen) - set(expected)):
        ap.error(
            f"--frames names {', '.join(unknown)}; the sets are {', '.join(SETS)}, "
            f"the cameras {', '.join(CAMS)}"
        )

    for name, spec in SETS.items():
        out = args.save_dir / "scene" / name / "frames"
        out.mkdir(parents=True, exist_ok=True)
        source = {cam: chosen[f"{name}:{cam}"] for cam in CAMS}
        for cam, rec in source.items():
            path = str(out / f"{cam}.png")
            raw = read_frame(ORIG / rec / f"{cam}.mkv", FRAME)
            cv2.imwrite(path, upright(cam, raw))

        # The record of which recording each frame came from.
        meta = {
            "frame_index": FRAME,
            "source_recording": source,
            "cam_3_rotation": (
                "ROTATE_90_CLOCKWISE applied to the raw frame "
                "(raw 1920x1080 -> upright 1080x1920)"
            ),
            "calibration": spec["calibration"],
            "recordings": spec["recordings"],
        }

        (out / "frames.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"{name}: {source} -> {out}")


if __name__ == "__main__":
    main()
