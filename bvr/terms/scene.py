"""The scene a body touches and the contact terms that read it.

The scene is the clip's fused static cloud: points, outward unit normals and a
confidence each (`Scene`). Contact lives on the body's contact frames, frames
(P, T, F, 7). A fit reads the scene through values that are fixed while a phase runs and
built again from the body's pose when the next one starts: the `Candidates` near each
person in each frame, and for kinematics_2 the `Patches` of wall that labelled frames
are pulled to. The signed distance of a frame, `Distance`, is its offset from the
nearest candidate along that candidate's normal: positive in front of the surface,
negative behind it.

labels (P, T, F) say where a contact frame touches the scene. Every term returns one
loss per person, (P,). Nearest neighbours carry no gradient: a term moves a frame, never
its match.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch
from better_robot import optim

from bvr import camera
from bvr.camera import Cameras
from bvr.terms import Term

# Entries of a pairwise table per chunk of rows, for the two searches that run once per
# phase.
_PAIRS = 4_000_000


class Scene(NamedTuple):
    """Static cloud of a clip.

    Attributes:
        points: (S, 3) points in the world.
        normals: (S, 3) unit normal of each point, towards the cameras that saw it.
        confidence: (S,) confidence of each point.
    """

    points: torch.Tensor
    normals: torch.Tensor
    confidence: torch.Tensor


class Candidates(NamedTuple):
    """Scene points near each person in each frame, padded to one width M.

    Attributes:
        points: (P, T, M, 3) candidate points.
        normals: (P, T, M, 3) their unit normals.
        confidence: (P, T, M) their confidence.
        counted: (P, T, M) bool, a real candidate and not padding.
    """

    points: torch.Tensor
    normals: torch.Tensor
    confidence: torch.Tensor
    counted: torch.Tensor


class Distance(NamedTuple):
    """Each contact frame against its nearest candidate.

    Attributes:
        signed: (P, T, F) offset along the candidate's normal in metres. The gradient
            reaches the frame.
        nearest: (P, T, F) distance to the candidate in metres, infinite where a frame
            has none.
        confidence: (P, T, F) the candidate's confidence.
    """

    signed: torch.Tensor
    nearest: torch.Tensor
    confidence: torch.Tensor

    def near(self, conf_thresh: float, max_dist_m: float) -> torch.Tensor:
        """Return where the match is a surface to trust.

        Args:
            conf_thresh: Confidence the candidate must exceed.
            max_dist_m: Distance in metres the candidate must lie within.

        Returns:
            (P, T, F) bool, a confident candidate within max_dist_m.
        """
        return (self.confidence > conf_thresh) & (self.nearest < max_dist_m)


class Patches(NamedTuple):
    """Patch of scene each resolved contact instance is pulled to.

    There are I instances, each padded to k points.

    Attributes:
        person: (I,) long, the person of each instance.
        frame: (I,) long, its frame.
        contact: (I,) long, its contact frame.
        points: (I, k, 3) points of its patch.
        counted: (I, k) bool, a real patch point and not padding.
    """

    person: torch.Tensor
    frame: torch.Tensor
    contact: torch.Tensor
    points: torch.Tensor
    counted: torch.Tensor


@torch.no_grad()
def candidates(
    scene: Scene,
    body: torch.Tensor,
    tracked: torch.Tensor,
    *,
    prune_margin_m: float,
    max_candidates: int,
) -> Candidates:
    """Find the scene points a body can reach in each frame.

    Per person and frame: the points inside the box around the body grown by
    prune_margin_m, and of those the max_candidates nearest to the box's centre. The
    margin covers the skin around the joints and the body's motion during a phase. A
    frame where the person is not tracked has none, so no scene term acts there.

    Args:
        scene: The static cloud.
        body: (P, T, K, 3) joints and contact frames of each person.
        tracked: (P, T) whether each person is tracked in each frame.
        prune_margin_m: Margin in metres the box grows by.
        max_candidates: Most candidates per person and frame.

    Returns:
        The candidates, padded to M = min(max_candidates, S) points.
    """
    low = (body.amin(dim=-2) - prune_margin_m).flatten(0, 1)
    high = (body.amax(dim=-2) + prune_margin_m).flatten(0, 1)

    # The squared distance of each scene point to the box centre, infinite outside the
    # box, searched in chunks of rows that keep a table near _PAIRS entries.
    found = []
    for rows in torch.arange(len(low), device=low.device).split(
        max(1, _PAIRS // len(scene.points))
    ):
        inside = (
            (scene.points >= low[rows, None]) & (scene.points <= high[rows, None])
        ).all(dim=-1)

        offset = scene.points - (low[rows, None] + high[rows, None]) / 2
        found.append(
            offset.square()
            .sum(dim=-1)
            .masked_fill(~inside, torch.inf)
            .topk(min(max_candidates, len(scene.points)), dim=1, largest=False)
        )

    # The nearest points of each person and frame, back in (P, T, M).
    distance, index = (
        torch.cat(part).unflatten(0, tracked.shape) for part in zip(*found)
    )

    # A slot is real when its point lies in the box and the person is tracked.
    counted = distance.isfinite() & tracked[..., None]
    return Candidates(
        scene.points[index], scene.normals[index], scene.confidence[index], counted
    )


def signed_distance(chunk: int) -> Callable[[torch.Tensor, Candidates], Distance]:
    """Build the cached value: the Distance of contact frames to candidates.

    Args:
        chunk: Rows of the flattened people and frames searched at a time.

    Returns:
        The value, a function of the frames (P, T, F, 7) and the candidates that
        returns their Distance.
    """

    def value(frames: torch.Tensor, scene: Candidates) -> Distance:
        points = frames[..., :3].flatten(0, 1)
        near, normals, confidence, counted = (field.flatten(0, 1) for field in scene)
        parts = []
        for start in range(0, len(points), chunk):
            rows = slice(start, start + chunk)

            # The nearest real candidate, found without a gradient.
            with torch.no_grad():
                table = torch.cdist(points[rows], near[rows]).masked_fill(
                    ~counted[rows, None, :], torch.inf
                )
                nearest, index = table.min(dim=2)

            # The offset along that candidate's normal carries the frame's gradient.
            pick = index[..., None].expand(-1, -1, 3)
            offset = points[rows] - near[rows].gather(1, pick)
            parts.append(
                (
                    (offset * normals[rows].gather(1, pick)).sum(dim=-1),
                    nearest,
                    confidence[rows].gather(1, index),
                )
            )

        return Distance(
            *(torch.cat(part).unflatten(0, frames.shape[:2]) for part in zip(*parts))
        )

    return value


def penetration(
    *,
    conf_thresh: float,
    max_dist_m: float,
    max_pen_m: float,
    margin_m: float,
    huber_m: float,
) -> Term:
    """Build a term: contact frames stay out of the scene.

    The term is the mean of Huber(relu(-s - margin_m), huber_m) in m^2, where s is the
    signed distance. Nothing is charged down to margin_m of penetration (soft tissue,
    depth error); beyond it the cost grows as a square, then linearly from huber_m on.
    The mean is over the frames with a trusted match that are not deeper than
    max_pen_m: deeper is a match behind an occluder.

    Args:
        conf_thresh: Confidence a trusted match must exceed.
        max_dist_m: Distance in metres a trusted match must lie within.
        max_pen_m: Depth in metres beyond which a match is not counted.
        margin_m: Penetration in metres charged nothing.
        huber_m: Scale of the Huber kernel, in metres.

    Returns:
        The term, a function of the Distance that returns (P,).
    """
    kernel = optim.Huber(delta=huber_m)

    def loss(distance: Distance) -> torch.Tensor:
        active = distance.near(conf_thresh, max_dist_m) & (
            distance.signed.detach() > -max_pen_m
        )
        cost = kernel.rho(torch.relu(-distance.signed - margin_m).square())
        return (cost * active).sum(dim=(1, 2)) / active.sum(dim=(1, 2)).clamp_min(1)

    return loss


def attraction(*, conf_thresh: float, max_dist_m: float, band_m: float) -> Term:
    """Build a term: labelled contact frames come onto the scene.

    The term is the mean of the signed distance s in metres. It acts on a labelled frame
    with a trusted match that hovers within the band, 0 < s < band_m. Its gradient is
    the surface normal, so the frame moves straight in until s is 0, where `penetration`
    takes over.

    Args:
        conf_thresh: Confidence a trusted match must exceed.
        max_dist_m: Distance in metres a trusted match must lie within.
        band_m: Height in metres of the band above the surface.

    Returns:
        The term, a function of the Distance and of labels (P, T, F) that returns
        (P,).
    """

    def loss(distance: Distance, labels: torch.Tensor) -> torch.Tensor:
        gap = distance.signed.detach()
        active = (
            distance.near(conf_thresh, max_dist_m) & (gap > 0) & (gap < band_m) & labels
        )
        return (distance.signed * active).sum(dim=(1, 2)) / active.sum(
            dim=(1, 2)
        ).clamp_min(1)

    return loss


@torch.no_grad()
def patches(
    scene: Scene,
    frames: torch.Tensor,
    labels: torch.Tensor,
    cameras: Cameras,
    image_size: torch.Tensor,
    *,
    radius_px: float,
    patch_k: int,
    conf_thresh: float,
) -> Patches:
    """Find, for each labelled contact frame, the scene seen at its pixel.

    A label says the frame touches something, and what it touches is the surface visible
    at its own pixel. The patch of an instance (a person, a frame, a contact frame) is
    the confident scene points in front of the camera that project within radius_px of
    the frame's pixel; of those, the patch_k nearest to the frame in space. An instance
    is unresolved, and left out, when the frame is behind the camera or more than
    radius_px off the image, or when its patch is empty.

    Args:
        scene: The static cloud.
        frames: (P, T, F, 7) contact-frame poses.
        labels: (P, T, F) where a contact frame touches.
        cameras: The pair (extrinsics (T, 4, 4), intrinsics (T, 3, 3)).
        image_size: (2,) width and height of the image in pixels.
        radius_px: Radius in pixels around the frame's pixel.
        patch_k: Most points per patch.
        conf_thresh: Confidence a scene point must exceed.

    Returns:
        The patches of the resolved instances.
    """
    extrinsics, intrinsics = cameras
    person, frame, contact = labels.nonzero(as_tuple=True)
    point = frames[person, frame, contact, :3]
    confident = scene.confidence > conf_thresh

    found = []
    for rows in torch.arange(len(point), device=point.device).split(
        max(1, _PAIRS // len(scene.points))
    ):
        # The frame's pixel, and whether the frame lies in front of the camera and
        # within radius_px of the image.
        view = extrinsics[frame[rows]], intrinsics[frame[rows]]
        pixel = camera.project(point[rows, None], *view)
        on_image = (camera.to_camera(point[rows, None], view[0])[..., 2] > 0) & (
            (pixel >= -radius_px) & (pixel <= image_size + radius_px)
        ).all(dim=-1)

        # Confident scene points in front of the camera that project near that pixel.
        seen = (
            camera.to_camera(scene.points, view[0])[..., 2] > camera.NEAR
        ) & confident
        around = (camera.project(scene.points, *view) - pixel).norm(dim=-1) < radius_px

        # Of those, the patch_k nearest to the frame in space.
        distance = (
            (scene.points - point[rows, None])
            .norm(dim=-1)
            .masked_fill(~(seen & around & on_image), torch.inf)
        )
        found.append(
            distance.topk(min(patch_k, len(scene.points)), dim=1, largest=False)
        )
    distance, index = (torch.cat(part) for part in zip(*found))

    # An instance is resolved when its patch holds a point.
    resolved = distance.isfinite().any(dim=1)
    return Patches(
        person[resolved],
        frame[resolved],
        contact[resolved],
        scene.points[index[resolved]],
        distance[resolved].isfinite(),
    )


def acquisition(*, delta_m: float) -> Term:
    """Build a term: each resolved instance's contact frame comes to its patch.

    The term is the mean of a pseudo-Huber in m^2. With d the distance from the frame to
    the nearest point of its patch, the cost is
    delta_m^2 (sqrt(1 + (d / delta_m)^2) - 1): a square near the patch and a steady,
    bounded pull far from it.

    Args:
        delta_m: Scale of the pseudo-Huber, in metres.

    Returns:
        The term, a function of the frames (P, T, F, 7) and the Patches that returns
        (P,).
    """

    def loss(frames: torch.Tensor, patches: Patches) -> torch.Tensor:
        point = frames[patches.person, patches.frame, patches.contact, :3]
        squared = (
            (patches.points - point[:, None])
            .square()
            .sum(dim=-1)
            .masked_fill(~patches.counted, torch.inf)
        )
        cost = delta_m**2 * (torch.sqrt(1.0 + squared.amin(dim=1) / delta_m**2) - 1.0)

        # The mean over each person's instances; a person with none costs 0.
        people = frames.shape[0]
        instances = torch.bincount(patches.person, minlength=people).clamp_min(1)
        return cost.new_zeros(people).index_add(0, patches.person, cost) / instances

    return loss
