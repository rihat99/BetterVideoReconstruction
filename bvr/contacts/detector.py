"""The geometric witness of contact: a frame touches when near and still.

Two things are measured for every frame of the clip and contact frame.
`scene_signals` finds the nearest scene point: the offset from it along its normal,
the distance to it and its confidence. `drift` is the net distance a contact frame
covers across a short window. Speed at one instant cannot tell a gripping hand from a
slow pass along the wall, because the fit's jitter of a few millimetres per frame is
a speed of 0.1 to 0.3 m/s. Over a third of a second the jitter cancels, and a grip
nets under 2 cm while a slow pass adds up to 3 to 7 cm.

`detect` turns the two into labels. The offset is trusted only next to a confident
scene point. A frame that is not still cannot touch, unless it presses into the
surface. A foot touches with one side of its toes. A contact is a span: it starts
close, lasts while the frame stays nearly as close, and has a shortest length. The
skin's own normal decides nothing but the toe side. Scene normals come from a
reconstructed cloud and skin normals from a fitted pose, and a gate on "does the skin
face the wall" threw away real contacts.

The drift is the caller's measurement, because which motion is honest depends on the
stage. It has to be the motion of a body that no contact term has acted on, or the
optimiser's own damping would vote for its labels.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import NamedTuple

import numpy as np
import torch

from bvr.terms.scene import Scene

# Entries of the box test's table per chunk of frames.
_PAIRS = 4_000_000

# A foot's contact frames by side: it stands on its underside or hooks the top of its
# toes under a hold.
_UNDERSIDE, _TOP = ("ball_inner", "ball_outer", "big_toe", "heel"), ("toe_above",)


class Signals(NamedTuple):
    """Each contact frame against its nearest scene point, per frame of a clip.

    Attributes:
        signed: (T, F) offset along the point's normal (m), negative behind the
            surface.
        nearest: (T, F) distance to the point (m).
        confidence: (T, F) the point's confidence.
        facing: (T, F) how squarely the skin faces the surface: 1 straight into it,
            -1 away from it.
    """

    signed: torch.Tensor
    nearest: torch.Tensor
    confidence: torch.Tensor
    facing: torch.Tensor


class Detection(NamedTuple):
    """The labels of one person and what they were cut from, as numpy arrays.

    Attributes:
        contact: (T, F) bool, the label.
        guarded: (T, F) signed distance where it can be trusted, infinite elsewhere
            (m).
        suppressed: (T, F) bool, ruled out because the other side of the foot's toes
            touches.
        pressed: (T, F) bool, pressing into the surface, which outranks stillness and
            span length.
    """

    contact: np.ndarray
    guarded: np.ndarray
    suppressed: np.ndarray
    pressed: np.ndarray


@torch.no_grad()
def scene_signals(
    points: torch.Tensor, normals: torch.Tensor, scene: Scene, *, prune_margin_m: float
) -> Signals:
    """Find the nearest scene point of each contact frame, frame by frame.

    Per frame of the clip, the scene is cut to the box around the contact frames
    grown by `prune_margin_m`. A frame of the clip whose box holds no scene point has
    no evidence: infinite distances, zero confidence, facing -1.

    Args:
        points: (T, F, 3) world positions of the contact frames.
        normals: (T, F, 3) outward skin normals of the contact frames.
        scene: The scene cloud.
        prune_margin_m: Growth of the box (m). It must be at least the distance
            within which the caller trusts a match.

    Returns:
        The signals, each (T, F).
    """
    signed = points.new_full(points.shape[:2], torch.inf)
    nearest, confidence, facing = (
        signed.clone(),
        torch.zeros_like(signed),
        -torch.ones_like(signed),
    )
    low, high = points.amin(dim=1) - prune_margin_m, points.amax(dim=1) + prune_margin_m

    for frames in torch.arange(len(points)).split(max(1, _PAIRS // len(scene.points))):
        boxes = (
            (scene.points >= low[frames, None]) & (scene.points <= high[frames, None])
        ).all(dim=-1)

        # The nearest-point search stays per frame, over its box's points in the
        # cloud's order. torch.cdist's values depend on the table's width, so one
        # padded table for many frames would move the distances in the last bit.
        for frame, inside in zip(frames.tolist(), boxes):
            found = inside.nonzero().squeeze(1)
            if len(found):
                near = scene.points[found]
                nearest[frame], index = torch.cdist(points[frame], near).min(dim=1)
                surface = scene.normals[found[index]]
                signed[frame] = ((points[frame] - near[index]) * surface).sum(dim=-1)
                confidence[frame] = scene.confidence[found[index]]
                facing[frame] = -(normals[frame] * surface).sum(dim=-1)

    return Signals(signed, nearest, confidence, facing)


def drift(
    points: torch.Tensor, tracked: torch.Tensor, *, fps: float, window_s: float
) -> torch.Tensor:
    """Measure the net distance points cover in a window around each frame.

    The window is centred on the frame. At the ends of the clip it is cut short and
    the distance scaled up to the full width, so that a fast point there does not
    read as still.

    Args:
        points: (T, F, 3) points.
        tracked: (T,) frames where the points are tracked.
        fps: Frame rate of the clip.
        window_s: Width of the window (s).

    Returns:
        (T, F) net distance (m). NaN where the frame or an end of its window is not
        tracked: nothing was measured, and every reader takes NaN as "not still".
    """
    half = max(1, round(window_s * fps / 2))
    frame = torch.arange(len(points), device=points.device)
    first, last = (frame - half).clamp_min(0), (frame + half).clamp_max(len(points) - 1)
    covered = (points[last] - points[first]).norm(dim=-1) * (
        2 * half / (last - first).clamp_min(1)
    )[:, None]
    return covered.masked_fill(
        ~(tracked & tracked[first] & tracked[last])[:, None], torch.nan
    )


def detect(
    signals: Signals,
    drift: torch.Tensor,
    *,
    names: Sequence[str],
    close_thresh_m: float,
    exit_thresh_m: float,
    min_frames: int,
    still_m: float,
    still_override_m: float,
    max_dist_m: float,
    conf_thresh: float,
    confirmed: np.ndarray | None = None,
) -> Detection:
    """Label one person's contact frames: near the scene and still.

    Args:
        signals: The person's scene signals, each (T, F).
        drift: (T, F) drift (m), measured before any contact term acted on the body.
        names: The contact frames' names, which say where the toes are.
        close_thresh_m: A span starts where the guarded signed distance is below
            this.
        exit_thresh_m: A span lasts while the guarded signed distance is below this.
        min_frames: Spans shorter than this are dropped, unless a frame of them
            presses.
        still_m: A frame is still while its drift is under twice this.
        still_override_m: A frame closer than this presses into the surface and
            counts however it moves: a sprinting foot plant is a contact that no
            window can call still.
        max_dist_m: A match is a surface only within this distance.
        conf_thresh: A match is a surface only above this confidence: a hole in the
            cloud reads as unknown, not as no wall.
        confirmed: (T, F) bool, where a second witness confirms a press (the
            readout's solved load). A hand sweeping along the wall presses as close
            as a hand planted on it. Without this, every press counts.

    Returns:
        The labels and what they were cut from, each (T, F).
    """
    signed, nearest, confidence, facing, drift = (
        value.cpu().numpy() for value in (*signals, drift)
    )
    guarded = np.where(
        (nearest < max_dist_m) & (confidence > conf_thresh), signed, np.inf
    )
    pressed = (guarded < still_override_m) & np.isfinite(drift)
    if confirmed is not None:
        pressed &= confirmed

    # A frame that neither is still nor presses looks infinitely far away, so it
    # starts and holds no span.
    gated = np.where((drift < 2.0 * still_m) | pressed, guarded, np.inf)
    gated, suppressed = _one_toe_side(gated, facing, toe_sides(names), exit_thresh_m)
    contact = min_span(
        hysteresis(gated < close_thresh_m, gated < exit_thresh_m),
        min_frames,
        keep=pressed,
    )
    return Detection(contact, guarded, suppressed, pressed)


def toe_sides(names: Sequence[str]) -> list[tuple[list[int], list[int]]]:
    """Find the underside and toe-top columns of each foot by name.

    Args:
        names: The contact frames' names.

    Returns:
        Per foot, left then right: the columns of its underside frames and the
        columns of the top of its toes.
    """
    column = {name: index for index, name in enumerate(names)}
    return [
        (
            [column[f"{stem}_{side}"] for stem in _UNDERSIDE],
            [column[f"{stem}_{side}"] for stem in _TOP],
        )
        for side in ("left", "right")
    ]


def _one_toe_side(
    gated: np.ndarray,
    facing: np.ndarray,
    sides: list[tuple[list[int], list[int]]],
    exit_thresh_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep one side of each foot's toes per frame.

    The underside and the top of the toes sit centimetres apart through the foot, so
    distance, confidence and stillness accept or reject them together. Where both
    sides of a foot could hold a span (below `exit_thresh_m`), the side whose best
    frame faces the surface more squarely stays, and the other is sent to infinity.
    A tie keeps the underside. Returns the gated distance (T, F) and what was ruled
    out (T, F).
    """
    gated, suppressed = gated.copy(), np.zeros(gated.shape, bool)
    for under, top in sides:
        on_under, on_top = (
            gated[:, under] < exit_thresh_m,
            gated[:, top] < exit_thresh_m,
        )
        both = on_under.any(axis=1) & on_top.any(axis=1)
        # The side whose best candidate faces the surface more squarely wins.
        under_wins = np.where(on_under, facing[:, under], -np.inf).max(
            axis=1
        ) >= np.where(on_top, facing[:, top], -np.inf).max(axis=1)

        for columns, candidates, lost in (
            (top, on_top, both & under_wins),
            (under, on_under, both & ~under_wins),
        ):
            ruled_out = candidates & lost[:, None]
            gated[:, columns] = np.where(ruled_out, np.inf, gated[:, columns])
            suppressed[:, columns] |= ruled_out
    return gated, suppressed


def hysteresis(enter: np.ndarray, hold: np.ndarray) -> np.ndarray:
    """Cut spans that start where `enter` holds and last while `hold` does.

    With one threshold, a signal that hovers at the line switches every other frame;
    the looser `hold` prices the switch.

    Args:
        enter: (T, F) bool, where a span may start.
        hold: (T, F) bool, where a span may last.

    Returns:
        (T, F) bool spans.
    """
    spans, active = np.zeros_like(enter), np.zeros(enter.shape[1], bool)
    for frame in range(len(enter)):
        active = (active & hold[frame]) | enter[frame]
        spans[frame] = active
    return spans


def runs(column: np.ndarray) -> list[tuple[int, int]]:
    """Return the runs of True in a bool array.

    Args:
        column: (T,) bool array.

    Returns:
        The runs as `(start, stop)` pairs, with `stop` excluded.
    """
    edges = np.flatnonzero(np.diff(column.astype(np.int8), prepend=0, append=0))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def min_span(
    labels: np.ndarray, min_frames: int, keep: np.ndarray | None = None
) -> np.ndarray:
    """Drop the spans shorter than `min_frames` that hold no kept frame.

    Args:
        labels: (T, F) bool labels.
        min_frames: Shortest span that stays.
        keep: (T, F) bool evidence that is not flicker however brief: a frame
            pressing into the surface. A span with a `keep` frame stays.

    Returns:
        (T, F) bool labels, a copy.
    """
    labels = labels.copy()
    for column in range(labels.shape[1]):
        for start, stop in runs(labels[:, column]):
            if stop - start < min_frames and not (
                keep is not None and keep[start:stop, column].any()
            ):
                labels[start:stop, column] = False
    return labels


def close_gaps(labels: np.ndarray, min_frames: int) -> np.ndarray:
    """Fill the gaps shorter than `min_frames` between spans.

    A release lasts as long as a contact: no grip is let go and taken again within a
    frame or two. A gap at the start or the end of the clip has no contact on its far
    side and stays.

    Args:
        labels: (T, F) bool labels.
        min_frames: Shortest gap that stays.

    Returns:
        (T, F) bool labels, a copy.
    """
    labels = labels.copy()
    for column in range(labels.shape[1]):
        for start, stop in runs(~labels[:, column]):
            if 0 < start and stop < len(labels) and stop - start < min_frames:
                labels[start:stop, column] = True
    return labels


def merge_spans(
    contact: np.ndarray,
    points: np.ndarray,
    guarded: np.ndarray,
    *,
    merge_dist_m: float,
    max_gap_frames: int,
    gap_sdf_m: float,
) -> np.ndarray:
    """Fill a short gap between two spans where the contact frame never left.

    A gap shorter than `max_gap_frames` frames is detection flicker if the frame ends
    within `merge_dist_m` of where it left and its guarded distance stayed under
    `gap_sdf_m` throughout. The second test tells flicker from a hand that lets go,
    wanders and takes the same hold again.

    Args:
        contact: (T, F) bool labels.
        points: (T, F, 3) positions of the contact frames.
        guarded: (T, F) guarded signed distance (m).
        merge_dist_m: Largest distance between where a frame left and came back.
        max_gap_frames: Largest step from a span's last frame to the next span's
            first; up to max_gap_frames - 1 frames between them are filled.
        gap_sdf_m: Bound on the guarded distance throughout the gap.

    Returns:
        (T, F) bool labels, a copy.
    """
    merged = contact.copy()

    for column in range(contact.shape[1]):
        for (_, stop), (start, _) in pairwise(runs(contact[:, column])):
            last = stop - 1
            if (
                start - last <= max_gap_frames
                and np.linalg.norm(points[start, column] - points[last, column])
                <= merge_dist_m
                and guarded[last : start + 1, column].max() < gap_sdf_m
            ):
                merged[stop:start, column] = True
    return merged
