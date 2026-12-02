"""What the video says about a body: keypoints, depth points and priors.

The terms hold the body to the keypoints, the start pose's own projection and the depth
points; two priors hold its rotations near the start. Each `Term` here is built once
from a clip's evidence and returns a function of cached values of the fit (`body`, the
HumanState of the trajectory, or `pose`, the trajectory itself) that gives one loss per
person, (P,). Evidence carries people first and frames second, (P, T, ...); tracked
(P, T) says on which frames a person is tracked, and an untracked frame carries no
evidence. The terms average over a person's tracked frames, except the two priors,
which divide by every frame of the clip, tracked or not. cameras is the pair
(extrinsics (T, 4, 4), intrinsics (T, 3, 3)).

The two reprojection terms are robust: a squared pixel error r2 costs r2 / (c^2 + r2),
which grows like a square near 0 and levels off at 1, so a wrong detection cannot drag
the pose.
"""

from __future__ import annotations

import better_human as bh
import numpy as np
import torch
from better_human.core import vertex_normals
from better_robot import optim
from scipy.signal import savgol_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from bvr import camera
from bvr.body import BODY_JOINTS
from bvr.camera import Cameras
from bvr.geometry.depth_smear import padded_frame_weights
from bvr.terms import Term

# Sapiens keypoints (Goliath-308 indices) and the body points they name.
KEYPOINT_JOINTS = {
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 62,
    "right_wrist": 41,
    "left_hip": 9,
    "right_hip": 10,
    "left_knee": 11,
    "right_knee": 12,
    "left_ankle": 13,
    "right_ankle": 14,
}
KEYPOINT_LANDMARKS = {
    "nose": 0,
    "leye": 1,
    "reye": 2,
    "lear": 3,
    "rear": 4,
    "LBigToe": 15,
    "LSmallToe": 16,
    "LHeel": 17,
    "RBigToe": 18,
    "RSmallToe": 19,
    "RHeel": 20,
}
KEYPOINT_FINGERTIPS = {
    "lthumb": 42,
    "lindex": 46,
    "lmiddle": 50,
    "lring": 54,
    "lpinky": 58,
    "rthumb": 21,
    "rindex": 25,
    "rmiddle": 29,
    "rring": 33,
    "rpinky": 37,
}

# The limbs whose depth points a uniform sample starves; a joint belongs to at most one
# of them.
_HAND = ("wrist", "index", "middle", "pinky", "ring", "thumb")
_FOOT = ("ankle", "foot")
_LIMBS = (("left", _HAND), ("right", _HAND), ("left", _FOOT), ("right", _FOOT))


def keypoint_reprojection(
    human: bh.HumanModel,
    keypoints: torch.Tensor,
    scores: torch.Tensor,
    tracked: torch.Tensor,
    cameras: Cameras,
    fps: float,
    *,
    score_thresh: float,
    include_hands: bool,
    gm_scale_px: float,
    smooth_window_s: float,
) -> Term:
    """Build a term: keypoints against the joints and landmarks they name.

    The keypoints are Sapiens'. The term is sum s g / sum s, with s the score and g the
    robust cost of the pixel error. A score under score_thresh counts as 0. The tracks
    are smoothed over smooth_window_s first, so the detector's frame-to-frame noise is
    not written into the motion.

    Args:
        human: The body model.
        keypoints: (P, T, 308, 2) keypoints in pixels.
        scores: (P, T, 308) detection score of each keypoint.
        tracked: (P, T) whether each person is tracked in each frame.
        cameras: The pair (extrinsics (T, 4, 4), intrinsics (T, 3, 3)).
        fps: Frame rate of the clip.
        score_thresh: Score under which a keypoint counts as 0.
        include_hands: Whether the fingertips count.
        gm_scale_px: Scale c of the robust cost, in pixels.
        smooth_window_s: Window in seconds the tracks are smoothed over.

    Returns:
        The term, a function of the posed body that returns (P,).
    """
    # The keypoints used, and the joints and landmark vertices they name.
    spec = human.spec
    landmarks = KEYPOINT_LANDMARKS | (KEYPOINT_FINGERTIPS if include_hands else {})
    joints = torch.tensor(
        [spec.joint_id(name) for name in KEYPOINT_JOINTS], device=spec.device
    )
    vertices = spec.landmarks.vertex_ids[
        [spec.landmarks.names.index(name) for name in landmarks]
    ]
    named = torch.tensor(
        [*KEYPOINT_JOINTS.values(), *landmarks.values()], device=spec.device
    )

    # A keypoint weighs its score on a tracked frame, and 0 under score_thresh.
    weight = torch.nan_to_num(scores[..., named]) * tracked[..., None]
    weight = torch.where(weight >= score_thresh, weight, 0.0)
    target = smooth(
        torch.nan_to_num(keypoints[..., named, :]),
        weight > 0,
        window_s=smooth_window_s,
        fps=fps,
    )

    def loss(body: bh.HumanState) -> torch.Tensor:
        points = torch.cat(
            (body.joint_translations[..., joints, :], body.points(vertices)), dim=-2
        )
        error = (camera.project(points, *cameras) - target).square().sum(dim=-1)
        return (weight * _saturating(error, gm_scale_px)).sum(dim=(1, 2)) / weight.sum(
            dim=(1, 2)
        ).clamp_min(1.0)

    return loss


def start_reprojection(
    start: bh.HumanState,
    tracked: torch.Tensor,
    cameras: Cameras,
    fps: float,
    *,
    gm_scale_px: float,
    smooth_window_s: float,
) -> Term:
    """Build a term: the body joints against their pixels in the start pose.

    The term is a mean over the 22 body joints of the tracked frames. The start pose
    reprojects well, so this holds the body on the image while the depth terms move it
    along the viewing rays. It is no observation of its own: it cannot correct the start
    pose, only keep its pixels.

    Args:
        start: The posed start body.
        tracked: (P, T) whether each person is tracked in each frame.
        cameras: The pair (extrinsics (T, 4, 4), intrinsics (T, 3, 3)).
        fps: Frame rate of the clip.
        gm_scale_px: Scale c of the robust cost, in pixels.
        smooth_window_s: Window in seconds the start pixels are smoothed over.

    Returns:
        The term, a function of the posed body that returns (P,).
    """
    counted = tracked[..., None].expand(-1, -1, BODY_JOINTS)
    target = camera.project(start.joint_translations[..., :BODY_JOINTS, :], *cameras)
    target = smooth(target, counted, window_s=smooth_window_s, fps=fps)

    def loss(body: bh.HumanState) -> torch.Tensor:
        pixels = camera.project(body.joint_translations[..., :BODY_JOINTS, :], *cameras)
        cost = _saturating((pixels - target).square().sum(dim=-1), gm_scale_px)
        return (cost * counted).sum(dim=(1, 2)) / counted.sum(dim=(1, 2)).clamp_min(1)

    return loss


def chamfer(
    human: bh.HumanModel,
    cloud: torch.Tensor,
    counted: torch.Tensor,
    cameras: Cameras,
    *,
    sat_m: float,
    vertex_subsample: int,
    emphasis_lo: float,
    emphasis_hi: float,
    emphasis_radius: float,
    chunk: int,
) -> Term:
    """Build a term: the visible body surface against the depth points.

    The term compares both ways, in metres. Per frame: the weighted mean over visible
    sampled vertices of the distance to the nearest point of the cloud, plus the mean
    over the points of the distance to the nearest visible vertex. A distance d counts
    as sat_m tanh(d / sat_m), so a far outlier stops pulling. The vertex weights favour
    hands and feet (`vertex_emphasis`), whose depth is the least reliable, and a frame
    whose points smear along the view ray weighs less. A vertex is visible if its normal
    faces the camera; nearest neighbours and visibility carry no gradient.

    Args:
        human: The body model.
        cloud: (P, T, M, 3) each person's depth points.
        counted: (P, T, M) bool, the real points; the rest is padding
            (`human_points`).
        cameras: The pair (extrinsics (T, 4, 4), intrinsics (T, 3, 3)).
        sat_m: Distance in metres at which a distance saturates.
        vertex_subsample: Number of vertices sampled, evenly over the vertex ids.
        emphasis_lo: Weight of a vertex far from the hands and feet.
        emphasis_hi: Weight of a vertex on the hands and feet.
        emphasis_radius: Surface distance in metres at which the weight reaches
            emphasis_lo.
        chunk: Rows of the flattened people and frames compared at a time.

    Returns:
        The term, a function of the posed body that returns (P,).
    """
    spec, (extrinsics, _) = human.spec, cameras

    # Vertices sampled evenly over the ids, and the weight of each.
    sample = (
        torch.arange(vertex_subsample, device=spec.device)
        * (spec.num_vertices / vertex_subsample)
    ).long()
    sample = torch.unique(sample.clamp_max(spec.num_vertices - 1))
    emphasis = vertex_emphasis(
        human, low=emphasis_lo, high=emphasis_hi, radius=emphasis_radius
    )[sample]

    # A frame whose points smear along the view ray weighs less.
    people, frames = counted.shape[:2]
    frame_weight = padded_frame_weights(
        cloud.flatten(0, 1),
        counted.flatten(0, 1),
        camera.centers(extrinsics).repeat(people, 1),
    )
    points, real = cloud.flatten(0, 1), counted.flatten(0, 1)

    @torch.no_grad()
    def visible(body: bh.HumanState) -> torch.Tensor:
        mesh = body.vertices
        normals = (
            vertex_normals(mesh, spec.faces)[..., sample, :] @ extrinsics[:, :3, :3].mT
        )
        return (
            (normals * camera.to_camera(mesh[..., sample, :], extrinsics)).sum(dim=-1)
            < 0
        ).flatten(0, 1)

    def loss(body: bh.HumanState) -> torch.Tensor:
        vertices, facing = body.points(sample).flatten(0, 1), visible(body)
        rows = []
        for start in range(0, people * frames, chunk):
            v, p = vertices[start : start + chunk], points[start : start + chunk]
            seen, there = facing[start : start + chunk], real[start : start + chunk]

            # A hidden vertex or a padded point is nobody's nearest, and its own match
            # is unused.
            with torch.no_grad():
                distance = torch.cdist(v, p).masked_fill_(~seen[:, :, None], torch.inf)
                distance.masked_fill_(~there[:, None, :], torch.inf)
                to_cloud, to_body = (
                    distance.min(dim=2).indices,
                    distance.min(dim=1).indices,
                )

            # Each visible vertex to its nearest point, weighted by its emphasis, and
            # each real point to its nearest visible vertex.
            outward = (
                _saturated((v - _take(p, to_cloud)).norm(dim=-1), sat_m)
                * seen
                * emphasis
            )
            inward = _saturated((p - _take(v, to_body)).norm(dim=-1), sat_m) * there
            rows.append(
                outward.sum(dim=1) / (seen * emphasis).sum(dim=1).clamp_min(1e-6)
                + inward.sum(dim=1) / there.sum(dim=1).clamp_min(1)
            )

        # A frame counts with its smear weight where a vertex is visible and a point
        # is real.
        weight = (frame_weight * (facing.any(dim=1) & real.any(dim=1))).view(
            people, frames
        )
        return (torch.cat(rows).view(people, frames) * weight).sum(dim=1) / weight.sum(
            dim=1
        ).clamp_min(1e-6)

    return loss


def pose_prior(start: torch.Tensor) -> Term:
    """Build a term: the body joints near their start rotations.

    The term is 1 - <q, q_start>^2 summed over the 21 body joints and divided by the 51
    joints and by every frame of the clip, tracked or not. The 30 fingers add nothing:
    where they are fitted, the start hand pose is what is no longer trusted. The root is
    `orientation_prior`'s.

    Args:
        start: (P, T, 211) start trajectory.

    Returns:
        The term, a function of the pose (P, T, 211) that returns (P,).
    """

    def loss(pose: torch.Tensor) -> torch.Tensor:
        aligned = (_joint_quaternions(pose) * _joint_quaternions(start)).sum(dim=-1)
        return (1.0 - aligned[..., : BODY_JOINTS - 1].square()).sum(
            dim=(1, 2)
        ) / aligned[0].numel()

    return loss


def orientation_prior(start: torch.Tensor) -> Term:
    """Build a term: the root near its start orientation.

    The term is the mean of 1 - <q, q_start>^2 over every frame of the clip, tracked or
    not.

    Args:
        start: (P, T, 211) start trajectory.

    Returns:
        The term, a function of the pose (P, T, 211) that returns (P,).
    """

    def loss(pose: torch.Tensor) -> torch.Tensor:
        return (1.0 - (pose[..., 3:7] * start[..., 3:7]).sum(dim=-1).square()).mean(
            dim=1
        )

    return loss


def human_points(
    human: bh.HumanModel,
    points: np.ndarray,
    confidence: np.ndarray,
    frame_ids: np.ndarray,
    start_pixels: torch.Tensor,
    tracked: np.ndarray,
    cameras: Cameras,
    *,
    conf_drop_q: float,
    max_points: int,
    limb_quota: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select one person's depth points per frame, hands and feet kept.

    A point belongs to the limb of the nearest start joint in the image: a depth streak
    moves a point along its ray, which keeps its pixel. Within each limb and within the
    rest, the lowest conf_drop_q of a frame's points is dropped (the confidence has no
    fixed scale, and one gate over the whole frame would empty the limbs first). Then
    each hand and foot keeps up to limb_quota points and the rest fills max_points, by
    uniform strides. An untracked frame keeps none.

    Args:
        human: The body model.
        points: (n, 3) the person's fused world points.
        confidence: (n,) depth confidence of each point.
        frame_ids: (n,) frame of each point.
        start_pixels: (T, J, 2) start joints in the image.
        tracked: (T,) bool, whether the person is tracked in each frame.
        cameras: The pair (extrinsics (T, 4, 4), intrinsics (T, 3, 3)).
        conf_drop_q: Quantile of confidence dropped within each limb and the rest.
        max_points: Points a frame fills up to; the rest takes what the hands and
            feet leave.
        limb_quota: Most points each hand and foot keeps.

    Returns:
        (T, M, 3) points per frame and the (T, M) mask of real points, with
        M = max(max_points, 4 limb_quota).
    """
    # Sorted by frame, so that each frame's points are one span.
    order = np.argsort(frame_ids, kind="stable")
    points, confidence, frame_ids = points[order], confidence[order], frame_ids[order]

    # The limb of each point: that of the nearest start joint in the image.
    nearest = []
    for part in torch.arange(len(points)).split(2**20):
        frame = torch.as_tensor(frame_ids[part], device=start_pixels.device)

        # Every point in the camera of its own frame.
        extrinsics, intrinsics = (matrix[frame] for matrix in cameras)
        pixels = camera.project(
            torch.as_tensor(points[part, None], device=frame.device),
            extrinsics,
            intrinsics,
        )

        nearest.append(
            (pixels - start_pixels[frame])
            .square()
            .sum(dim=-1)
            .argmin(dim=-1)
            .cpu()
            .numpy()
        )

    limbs = _limbs(human.spec.joint_names)[np.concatenate(nearest)]

    # The padded cloud, filled frame by frame.
    bounds = np.searchsorted(frame_ids, np.arange(len(tracked) + 1))
    cloud = np.zeros(
        (len(tracked), max(max_points, len(_LIMBS) * limb_quota), 3), np.float32
    )
    counted = np.zeros(cloud.shape[:2], bool)
    for frame in np.flatnonzero(tracked & (bounds[1:] > bounds[:-1])):
        span = slice(bounds[frame], bounds[frame + 1])
        limb, trust = limbs[span], confidence[span]

        # Within each limb and within the rest, the lowest conf_drop_q is dropped.
        keep = np.ones(len(limb), bool)
        for group in np.unique(limb):
            keep &= (limb != group) | (
                trust >= np.quantile(trust[limb == group], conf_drop_q)
            )

        # Each hand and foot keeps up to limb_quota points, and the rest fills
        # max_points.
        chosen = [
            _strided(np.flatnonzero(keep & (limb == group)), limb_quota)
            for group in range(1, len(_LIMBS) + 1)
        ]
        rest = _strided(
            np.flatnonzero(keep & (limb == 0)),
            max(0, max_points - sum(map(len, chosen))),
        )

        # The kept points, in their order, fill the front of the frame's row.
        kept = np.sort(np.concatenate((*chosen, rest)))
        cloud[frame, : len(kept)], counted[frame, : len(kept)] = (
            points[span][kept],
            True,
        )
    return cloud, counted


def vertex_emphasis(
    human: bh.HumanModel, *, low: float, high: float, radius: float
) -> torch.Tensor:
    """Weight each vertex by its distance to the hands and feet.

    The weight is high on the hands and feet, and low at radius metres from them and
    beyond. The distance is along the surface of the template mesh, to the nearest
    vertex skinned mostly to a hand or foot joint. Between the two ends the weight moves
    geometrically, so halfway it is sqrt(low high).

    Args:
        human: The body model.
        low: Weight at radius and beyond.
        high: Weight on the hands and feet.
        radius: Surface distance in metres at which the weight reaches low.

    Returns:
        (V,) weight of each vertex.
    """
    spec = human.spec
    vertices, faces = (
        spec.template_vertices.double().cpu().numpy(),
        spec.faces.cpu().numpy(),
    )

    # The template's edges as a graph weighted by their length.
    tail, head = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]
    ).T
    lengths = np.linalg.norm(vertices[tail] - vertices[head], axis=1)
    graph = csr_matrix((lengths, (tail, head)), shape=(len(vertices), len(vertices)))

    # The distance along it to the nearest vertex skinned mostly to a hand or foot.
    on_limb = (
        _limbs(spec.joint_names)[human.skin_matrix.argmax(dim=1).cpu().numpy()] > 0
    )
    distance = dijkstra(
        graph, directed=False, indices=np.flatnonzero(on_limb), min_only=True
    )
    weight = low * (high / low) ** np.clip(1.0 - distance / radius, 0.0, 1.0)
    return torch.as_tensor(weight, dtype=spec.dtype, device=spec.device)


def smooth(
    tracks: torch.Tensor, counted: torch.Tensor, *, window_s: float, fps: float
) -> torch.Tensor:
    """Smooth pixel tracks within each run of counted frames.

    A quadratic Savitzky-Golay fit over about window_s seconds, so accelerating motion
    survives and frame-to-frame noise does not. It never crosses a frame where counted
    is false; a run too short to fit stays as it is, and so does everything when
    window_s is 0.

    Args:
        tracks: (P, T, K, 2) pixel tracks.
        counted: (P, T, K) whether each point counts in each frame.
        window_s: Window in seconds.
        fps: Frame rate of the clip.

    Returns:
        (P, T, K, 2) smoothed tracks.
    """
    # An odd window of frames, and the order of the fitted polynomial.
    window, order = round(window_s * fps) | 1, 2
    values, runs = tracks.cpu().numpy().copy(), counted.cpu().numpy()

    for person, point in np.ndindex(runs.shape[0], runs.shape[2]):
        # Each run of counted frames, from its first frame to the one after its last.
        edges = np.flatnonzero(
            np.diff(runs[person, :, point].astype(np.int8), prepend=0, append=0)
        )

        # A run is fitted where it is longer than the order, over at most the window.
        for first, last in zip(edges[::2], edges[1::2]):
            width = min(window, (last - first - 1) | 1)
            if width > order:
                values[person, first:last, point] = savgol_filter(
                    values[person, first:last, point],
                    width,
                    order,
                    axis=0,
                    mode="interp",
                )
    return torch.as_tensor(values, device=tracks.device)


def _saturating(squared: torch.Tensor, scale: float) -> torch.Tensor:
    """Apply Geman-McClure in [0, 1): squared / (scale^2 + squared)."""
    return optim.GemanMcClure(c=scale).rho(squared) * (2.0 / scale**2)


def _saturated(distance: torch.Tensor, limit: float) -> torch.Tensor:
    """Saturate a distance at a limit: limit tanh(distance / limit)."""
    return limit * torch.tanh(distance / limit)


def _take(points: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Gather points (B, N, 3) at index (B, M) into (B, M, 3)."""
    return points.gather(1, index[..., None].expand(-1, -1, 3))


def _joint_quaternions(pose: torch.Tensor) -> torch.Tensor:
    """Return the 51 joint quaternions (..., 51, 4) of a trajectory (..., 211)."""
    return pose[..., 7:].unflatten(-1, (-1, 4))


def _limbs(joint_names: tuple[str, ...]) -> np.ndarray:
    """Return the limb of each joint, (J,).

    The limb is 1 to 4 for the hands and feet of _LIMBS, 0 for the rest.
    """
    limbs = np.zeros(len(joint_names), int)
    for limb, (side, parts) in enumerate(_LIMBS, start=1):
        limbs[
            [
                name.startswith(side) and any(part in name for part in parts)
                for name in joint_names
            ]
        ] = limb
    return limbs


def _strided(indices: np.ndarray, count: int) -> np.ndarray:
    """Pick at most count of the indices, evenly spread."""
    if len(indices) <= count:
        return indices
    return indices[np.linspace(0, len(indices) - 1, count).astype(int)]
