"""Read one clip of a run into numpy arrays: what the viewer draws.

The viewer reads a clip the way a stage does: each file from the clip's own tree, else
from the upstream run's (`paths.Clip.find`). So a run that wrote a few steps shows on
top of the run it continued. Every npz goes through `files.load_npz`, the one reader of
new and old trees, which returns the old contact frame name `head` as `head_top`.

`read` takes the scene, the cameras and gravity. It leaves the human depth points
(310 MB on boulder_1) to a reader called when they are first shown. `read_bodies` takes
the people of one body source, when it is chosen.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import better_human as bh
import cv2
import numpy as np
import torch

from bvr import body, files, paths

log = logging.getLogger(__name__)

# The body sources a clip may hold, in sidebar order: name -> (file, format, the file of
# its contact labels).
SOURCES = {
    "converter": (paths.SMPLX_PARAMS, "bvr-smplx", None),
    "prefit": (paths.PREFIT, "bvr-prefit", None),
    "kinematics_1": (paths.KINEMATIC_1, "bvr-kinematics", paths.CONTACTS_1),
    "kinematics_2": (paths.KINEMATIC_2, "bvr-kinematics", paths.CONTACTS_2),
    "kindyn_1": (paths.KINDYN_1, "bvr-kindyn", paths.KINDYN_1),
}


@dataclass(frozen=True)
class ClipData:
    """The parts of a clip that do not depend on the body source.

    T is the number of frames, and world units are metres.

    Attributes:
        name: The clip's name.
        fps: Playback rate of one frame.
        extrinsics: (T, 4, 4) world to camera (x right, y down, z forward).
        intrinsics: (T, 3, 3) camera to pixels of the video frame.
        size: Video frame (width, height) in pixels.
        scene: Points (N, 3) and colours (N, 3) uint8, or None without the file.
        spacing: The scene's sample spacing (fuse's voxel) in metres, or None where it
            is not recorded.
        human: Reads the human depth points per frame: points (N_t, 3) and colours
            (N_t, 3) uint8. None without the file.
        gravity: (3,) unit vector down, in the world, or None without the file.
        gravity_source: "geocalib", "ground" or "fallback_down"; empty without the
            file.
        ground: The fitted floor: centroid (3,), up normal (3,) and extent, or None.
        sources: The body sources the clip holds, a subset of SOURCES in its order.
        written: Those of the sources that the clip's own tree holds, not the upstream
            run's.
        video: The frames of the clip's video.
    """

    name: str
    fps: float
    extrinsics: np.ndarray
    intrinsics: np.ndarray
    size: tuple[int, int]
    scene: tuple[np.ndarray, np.ndarray] | None
    spacing: float | None
    human: Callable[[], tuple[list[np.ndarray], list[np.ndarray]]] | None
    gravity: np.ndarray | None
    gravity_source: str
    ground: tuple[np.ndarray, np.ndarray, float] | None
    sources: tuple[str, ...]
    written: tuple[str, ...]
    video: VideoFrames


@dataclass(frozen=True)
class Bodies:
    """The people of one body source.

    P is the number of people, T of frames and F of contact frames.

    Attributes:
        q: (P, T, 211) world poses. An untracked frame holds the nearest tracked one.
        betas: (P, 10) shape coefficients.
        tracked: (P, T) bool, true where the person is tracked.
        object_ids: (P,) object id of each person.
        contact: (P, T, F) bool, in the order of the body's contact frames, or None.
        forces: (P, T, F, 3) world contact forces in newtons, or None.
        torques: (P, T, 159) generalised forces, NaN where the inverse dynamics do not
            count, or None. The first six are the root's residual wrench
            (`base_wrench`), zero there.
    """

    q: np.ndarray
    betas: np.ndarray
    tracked: np.ndarray
    object_ids: np.ndarray
    contact: np.ndarray | None
    forces: np.ndarray | None
    torques: np.ndarray | None


def read(clip: paths.Clip, *, human_max_points: int, conf_drop_q: float) -> ClipData:
    """Read the parts of a clip that do not depend on the body source.

    Args:
        clip: The clip to read.
        human_max_points: Cap on the depth points per frame and person; 0 keeps all.
        conf_drop_q: Share of the scene's least confident points to leave out.

    Returns:
        The clip's cameras, scene, gravity, video and the names of its body sources.
    """
    transform = files.load_npz(clip.find(paths.TRANSFORM), "bvr-transform")
    frames = len(transform["extrinsics"])

    # A tree without depth (a synthetic scene with known bodies and cameras) has neither
    # cloud.
    scene = human = spacing = None
    if clip.find(paths.SCENE).exists():
        stored = files.load_npz(clip.find(paths.SCENE), "bvr-scene")
        kept = stored["confidence"] >= np.quantile(stored["confidence"], conf_drop_q)
        scene = stored["points"][kept], stored["colors"][kept]
        spacing = float(stored["voxel_size"]) if "voxel_size" in stored else None
    if clip.find(paths.HUMAN).exists():
        human = partial(_human_points, clip.find(paths.HUMAN), frames, human_max_points)

    gravity, source, ground = None, "", None
    if clip.find(paths.GRAVITY).exists():
        stored = files.load_npz(clip.find(paths.GRAVITY), "bvr-gravity")
        gravity = stored["gravity_world"] / np.linalg.norm(stored["gravity_world"])
        source = str(stored["source"])
        if stored["ground_accepted"]:
            ground = (
                stored["ground_centroid"],
                stored["ground_normal"],
                float(stored["ground_extent"]),
            )

    return ClipData(
        name=clip.name,
        fps=float(transform["fps"]),
        extrinsics=transform["extrinsics"],
        intrinsics=transform["intrinsics_px_orig"],
        size=(int(transform["image_width"]), int(transform["image_height"])),
        scene=scene,
        spacing=spacing,
        human=human,
        gravity=gravity,
        gravity_source=source,
        ground=ground,
        sources=tuple(
            name for name, (file, _, _) in SOURCES.items() if clip.find(file).exists()
        ),
        written=tuple(
            name for name, (file, _, _) in SOURCES.items() if clip.path(file).exists()
        ),
        video=VideoFrames(clip.video, frames),
    )


def read_bodies(
    clip: paths.Clip, source: str, human: bh.HumanModel, extrinsics: np.ndarray
) -> Bodies:
    """Read the people of one body source, in the world.

    A converter or pre-fit body, which is in the camera frame, moves to the world
    through `extrinsics`. Contact labels are read from the tree the body was read from,
    so a body never wears the labels of another run.

    Args:
        clip: The clip to read.
        source: A key of `SOURCES`.
        human: The body model that poses the classic parameters.
        extrinsics: (T, 4, 4) world to camera of each frame.

    Returns:
        The people of `source`.
    """
    file, format, labels = SOURCES[source]
    path = clip.find(file)
    stored = files.load_npz(path, format)
    tracked = stored["valid_mask"].astype(bool)
    if "q" in stored:
        q, betas = stored["q"], stored["betas"]
    else:
        # Classic parameters per frame, in the camera.
        with torch.no_grad():
            betas, q = (
                part.numpy()
                for part in body.from_classic(
                    human, stored, tracked, torch.as_tensor(extrinsics)
                )
            )

    # Labels come from the body's own tree and count only for the same people and
    # contact frames.
    labelled = path.parents[1] / labels if labels else None
    contact = forces = None
    if labelled is not None and labelled.exists():
        labels_file = (
            stored if labelled == path else files.load_npz(labelled, "bvr-contacts")
        )

        frame_names = list(labels_file["contact_frame_names"])
        if frame_names == list(human.contact_frames.names) and np.array_equal(
            labels_file["object_ids"], stored["object_ids"]
        ):
            # A contacts file holds its witness's forces as frame_force; kindyn_1 its
            # solved ones as frame_forces.
            contact = labels_file["frame_contact"].astype(bool)
            forces = labels_file["frame_forces" if labelled == path else "frame_force"]
        else:
            log.warning(
                "%s: other people or contact frames than its body; "
                "drawn without labels",
                labelled,
            )

    torques = stored.get("joint_torques")
    if torques is not None:
        # Where the inverse dynamics do not count (force confidence 0: a stencil that
        # reaches an untracked frame, a person without contact labels) no torque is
        # drawn, and the root's rows are the residual the solve saw.
        torques = np.where(stored["force_confidence"][..., None] > 0, torques, np.nan)
        torques[..., :6] = stored["base_wrench"]

    # A stored untracked frame may hold zero quaternions, which pose to NaN.
    return Bodies(
        q=body.held(np.asarray(q, np.float32), tracked),
        betas=np.asarray(betas, np.float32),
        tracked=tracked,
        object_ids=stored["object_ids"],
        contact=contact,
        forces=forces,
        torques=torques,
    )


def _human_points(
    path: Path, frames: int, cap: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Read the human depth points of `path` as one array per frame.

    Each frame keeps at most `cap` points per person, drawn at random (0 keeps all).
    The result is the points (N_t, 3) and the colours (N_t, 3) uint8 of each of the
    `frames` frames.
    """
    human = files.load_npz(path, "bvr-human-points")
    frame, person = human["frame_id"].astype(np.int64), human["obj_id"].astype(np.int64)
    order = np.random.default_rng(0).permutation(len(frame))

    # Keep the first `cap` points of each (frame, person) group in the shuffled order.
    if cap:
        group = (frame * (person.max(initial=0) + 1) + person)[order]
        order = order[np.argsort(group, kind="stable")]
        group = np.sort(group, kind="stable")
        # Place of each point in its group.
        rank = np.arange(len(group)) - np.searchsorted(group, group)
        order = order[rank < cap]

    # Sort the kept points by frame and cut them into one array per frame.
    order = order[np.argsort(frame[order], kind="stable")]
    cuts = np.cumsum(np.bincount(frame[order], minlength=frames))[:-1]
    return (
        np.split(human["points"][order], cuts),
        np.split(human["colors"][order], cuts),
    )


class VideoFrames:
    """RGB frames of the clip's video, decoded on demand.

    A call with step k returns frame k as an (h, w, 3) uint8 array whose longer side is
    at most `max_side` pixels. Steps past the first `frames` show the last of them.
    Playback reads forward, so the decoder skips ahead. A jump back, or more than 60
    frames ahead, seeks. Every decoded frame is kept, and a frame past the end of the
    video is black.

    Args:
        video: The clip's video file.
        frames: Number of frames the viewer shows.
        max_side: Longest side of a returned frame in pixels.
    """

    def __init__(self, video: Path, frames: int, *, max_side: int = 480) -> None:
        self.video, self.frames, self.max_side = video, frames, max_side
        self._capture: cv2.VideoCapture | None = None
        self._next = 0  # video frame the next read returns
        self._kept: dict[int, np.ndarray] = {}

    def __call__(self, step: int) -> np.ndarray:
        """Return the (h, w, 3) uint8 RGB frame of a step."""
        index = min(step, self.frames - 1)
        if index not in self._kept:
            if self._capture is None:
                self._capture = cv2.VideoCapture(str(self.video))

            # Seek on a jump back or far ahead, else grab the frames up to `index`.
            if not self._next <= index <= self._next + 60:
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                self._next = index
            while self._next < index:
                self._capture.grab()
                self._next += 1

            decoded, image = self._capture.read()
            self._next = index + 1
            if not decoded:
                return np.zeros((2, 2, 3), np.uint8)

            scale = min(1.0, self.max_side / max(image.shape[:2]))
            image = cv2.resize(
                image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
            self._kept[index] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self._kept[index]
