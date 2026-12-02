"""Where things are: the repository, the data root and a clip's files.

Data lives outside the repository under one root (`data_root`). A run writes one
directory per clip, `<save-dir>/<clip>/`, and every stage reads and writes the files
named here, relative to that directory. With an upstream root, a stage reads what its
own run does not have from `<upstream>/<clip>/` (`Clip.find`); outputs always go to
the run's own tree.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".webm")

# The output tree of a clip, relative to its directory: files, and folders where a
# stage writes many. SAM3 holds <oid:02d>/frame_*.png, bboxes.npz, mask_overlay.mp4.
SAM3 = "sam3"
SAM3_BBOXES = "sam3/bboxes.npz"
VGGT = "vggt"  # camera.npz, depth/
VGGT_CAMERA = "vggt/camera.npz"
VGGT_DEPTH = "vggt/depth"
SAPIENS = "sapiens"
SAPIENS_POSE = "sapiens/pose.npz"
SAM3D_PARAMS = "sam3d/params.npz"
SAM3D_OVERLAY = "sam3d/overlay.mp4"
SMPLX_PARAMS = "sam3d/smplx_params.npz"
# Holds the up-to-scale transform.npz, scene.npz and human.npz.
FUSED = "geometry/fused"
TRANSFORM = "geometry/transform.npz"  # metric from here on
SCENE = "geometry/scene.npz"
HUMAN = "geometry/human.npz"
SCALE = "geometry/scale.npz"
PREFIT = "geometry/prefit.npz"
GEOCALIB = "geocalib"
GRAVITY = "geocalib/gravity.npz"
KINEMATIC_1 = "human_optim/kinematic_1.npz"
CONTACTS_1 = "human_optim/contacts_1.npz"
KINEMATIC_2 = "human_optim/kinematic_2.npz"
CONTACTS_2 = "human_optim/contacts_2.npz"
KINDYN_1 = "human_optim/kindyn_1.npz"


@dataclass(frozen=True)
class Clip:
    """One clip of a run: its video, its output tree and its upstream tree.

    Attributes:
        name: The clip's name, its video's stem.
        video: The video file.
        directory: The clip's output directory in this run.
        upstream: The clip's directory in another run that inputs may be read from,
            or None.
    """

    name: str
    video: Path
    directory: Path
    upstream: Path | None = None

    def path(self, relative: str) -> Path:
        """Return where this run writes a file.

        Args:
            relative: Path relative to the clip's directory.
        """
        return self.directory / relative

    def find(self, relative: str) -> Path:
        """Return where to read a file: this run's own file, else the upstream's.

        Args:
            relative: Path relative to the clip's directory.
        """
        own = self.directory / relative
        if self.upstream is None or own.exists():
            return own
        return self.upstream / relative

    def manifest(self, step: str) -> Path:
        """Return the manifest of a step, which is written last.

        Args:
            step: Name of the step.
        """
        return self.directory / "manifests" / f"{step}.json"

    def log(self, step: str) -> Path:
        """Return the debug log of a step.

        Args:
            step: Name of the step.
        """
        return self.directory / "logs" / f"{step}.log"

    def trash(self, label: str) -> Path:
        """Return where a rerun moves what it replaces.

        Args:
            label: Name of the folder under `<save-dir>/_trash/<clip>/`.
        """
        return self.directory.parent / "_trash" / self.name / label


def clips(source: Path, save_dir: Path, upstream: Path | None = None) -> list[Clip]:
    """List the clips of a source: one video, or every video of a folder.

    Each clip is named by its video's stem.

    Args:
        source: A video file or a folder of video files.
        save_dir: The run root; a clip's tree is `<save_dir>/<stem>/`.
        upstream: Another run root that inputs may be read from.

    Returns:
        The clips, sorted by path for a folder.

    Raises:
        FileNotFoundError: `source` holds no video.
    """
    if source.is_dir():
        videos = sorted(
            path for path in source.iterdir() if path.suffix.lower() in VIDEO_SUFFIXES
        )
    elif source.suffix.lower() in VIDEO_SUFFIXES and source.is_file():
        videos = [source]
    else:
        videos = []
    if not videos:
        raise FileNotFoundError(
            f"no video at {source} (a video is one of {', '.join(VIDEO_SUFFIXES)})"
        )

    return [
        Clip(
            video.stem, video, save_dir / video.stem, upstream and upstream / video.stem
        )
        for video in videos
    ]


def data_root() -> Path:
    """Return the folder that the example clips and the datasets live under.

    That is `$BVR_DATA_ROOT`, else the folder `data` beside the checkout.

    Raises:
        FileNotFoundError: The variable is not set and that folder does not exist,
            as from a worktree: a dataset path under it would point nowhere.
    """
    if named := os.environ.get("BVR_DATA_ROOT"):
        return Path(named)
    beside = REPO_ROOT.parent / "data"
    if not beside.is_dir():
        raise FileNotFoundError(
            f"no data root: BVR_DATA_ROOT is not set and {beside} does not exist; set "
            "BVR_DATA_ROOT to the folder that holds examples/ and the datasets"
        )
    return beside
