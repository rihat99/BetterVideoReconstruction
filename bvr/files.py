"""Files of a clip's tree: named formats, whole writes, frames and masks.

A stage that is killed must never leave a half-written output, because the next stage
would read it. So an npz is written under a temporary name and renamed (`save_npz`),
and a folder is written as `<name>.staging` and renamed (`staged_directory`). Every
npz names its format and version; `load_npz` is the one reader, of these files and of
the trees written before formats were named.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

# Format name of each npz of the stage table, with the version this code writes.
FORMATS = {
    "bvr-bboxes": 1,  # sam3/bboxes.npz
    "bvr-camera": 1,  # vggt/camera.npz
    "bvr-keypoints": 1,  # sapiens/pose.npz
    "bvr-mhr": 1,  # sam3d/params.npz
    "bvr-smplx": 1,  # sam3d/smplx_params.npz
    "bvr-transform": 1,  # geometry/transform.npz, geometry/fused/transform.npz
    "bvr-scene": 1,  # geometry/scene.npz, geometry/fused/scene.npz
    "bvr-human-points": 1,  # geometry/human.npz, geometry/fused/human.npz
    "bvr-scale": 1,  # geometry/scale.npz
    "bvr-prefit": 1,  # geometry/prefit.npz
    "bvr-gravity": 1,  # geocalib/gravity.npz
    "bvr-kinematics": 1,  # human_optim/kinematic_<n>.npz
    "bvr-contacts": 1,  # human_optim/contacts_<n>.npz
    "bvr-kindyn": 1,  # human_optim/kindyn_<n>.npz
}

# Contact frames that files written before the rename call by another name.
_LEGACY_FRAME_NAMES = {"head": "head_top"}


def save_npz(path: Path, format: str, **arrays: np.ndarray) -> None:
    """Write arrays to an npz with the format's name and version.

    The file is whole or absent: it is written under a temporary name and renamed.

    Args:
        path: The npz file.
        format: Format name, a key of `FORMATS`.
        **arrays: The arrays to store.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as file:
        np.savez(file, format=format, format_version=FORMATS[format], **arrays)
    os.replace(temporary, path)


def load_npz(path: Path, format: str) -> dict[str, np.ndarray]:
    """Read every array of an npz of the stage table.

    A file without a format was written before formats were named: it is read as it
    is, and its contact frame `head` is returned as `head_top`.

    Args:
        path: The npz file.
        format: Format name the file must have, a key of `FORMATS`.

    Returns:
        The arrays by key, without the format's name and version.

    Raises:
        ValueError: The file names another format, or a version newer than this
            code writes.
    """
    # The bounding-box file of old trees holds its labels as an object array, which
    # numpy reads only with pickle. No other file of the stage table holds one, and a
    # pickle runs code: every other format reads without it.
    with np.load(path, allow_pickle=format == "bvr-bboxes") as archive:
        arrays = {key: archive[key] for key in archive.files}

    if "format" in arrays:
        found, version = str(arrays.pop("format")), int(arrays.pop("format_version"))
        if found != format or version > FORMATS[format]:
            raise ValueError(
                f"{path} is {found} version {version}; "
                f"expected {format} up to version {FORMATS[format]}"
            )
    elif "contact_frame_names" in arrays:
        arrays["contact_frame_names"] = np.array(
            [
                _LEGACY_FRAME_NAMES.get(str(name), str(name))
                for name in arrays["contact_frame_names"]
            ]
        )

    return arrays


@contextmanager
def staged_directory(path: Path) -> Iterator[Path]:
    """Yield a staging folder that becomes `path` when the block ends.

    The staging folder is `<path>.staging`. `path` must not exist: `bvr.run` moves a
    step's previous outputs to the trash before the stage starts. After an error the
    staging folder stays, and goes to the trash the same way.

    Args:
        path: The folder to write.

    Yields:
        The staging folder.
    """
    staging = path.with_name(path.name + ".staging")
    staging.mkdir(parents=True)
    yield staging
    staging.rename(path)


def frames(video: Path) -> Iterator[np.ndarray]:
    """Yield the frames of a video in decoding order.

    Frame k of every output of a clip is the k-th frame yielded here.

    Args:
        video: The video file.

    Yields:
        (H, W, 3) uint8 BGR frames.

    Raises:
        OSError: The video cannot be opened.
    """
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise OSError(f"cannot open video {video}")

    try:
        while True:
            decoded, frame = capture.read()
            if not decoded:
                return
            yield frame
    finally:
        capture.release()


def frame_rate(video: Path) -> float:
    """Read the frame rate of a video in frames per second.

    Args:
        video: The video file.

    Returns:
        The frame rate.

    Raises:
        OSError: The video cannot be opened or states no positive rate.
    """
    capture = cv2.VideoCapture(str(video))
    rate = capture.get(cv2.CAP_PROP_FPS) if capture.isOpened() else 0.0
    capture.release()
    if not rate > 0.0:
        raise OSError(f"cannot read the frame rate of {video}")
    return float(rate)


def extract_frames(video: Path, directory: Path) -> list[Path]:
    """Decode a video into JPEG files 0.jpg, 1.jpg, ... in a folder.

    The JPEG quality is 95. The model stages read these files, so the quality is part
    of their results.

    Args:
        video: The video file.
        directory: Folder of the frames, created when missing.

    Returns:
        The frame files in decoding order.

    Raises:
        OSError: The video cannot be opened, or no frame was decoded.
    """
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, frame in enumerate(frames(video)):
        paths.append(directory / f"{index}.jpg")
        cv2.imwrite(str(paths[-1]), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not paths:
        raise OSError(f"no frame decoded from {video}")
    return paths


def video_writer(path: Path, rate: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """Open an MPEG-4 writer of frames of one size at a frame rate.

    The rate is rounded to a hundredth. MPEG-4 holds a time base of at most 65535
    ticks, and the exact rate of a frame-interpolated video (119.683 fps) needs more:
    the writer would not open.

    Args:
        path: The video file.
        rate: Frames per second.
        size: (width, height) of the frames in pixels.

    Returns:
        The open writer.

    Raises:
        OSError: The writer does not open.
    """
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), round(rate, 2), size
    )
    if not writer.isOpened():
        raise OSError(f"cannot write video {path}")
    return writer


def read_mask(path: Path) -> np.ndarray:
    """Read a mask image as a boolean array.

    Args:
        path: The image file.

    Returns:
        (H, W) bool mask, true where the image (its first channel, if it has
        channels) is above 0.

    Raises:
        FileNotFoundError: No image can be read at `path`.
    """
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"no mask image at {path}")
    return (image[..., 0] if image.ndim == 3 else image) > 0


def write_mask(path: Path, mask: np.ndarray) -> None:
    """Write a boolean mask as a PNG of 0 and 255.

    Args:
        path: The image file.
        mask: (H, W) mask.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), mask.astype(bool).astype(np.uint8) * 255)
