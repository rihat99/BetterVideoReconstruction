"""Per-clip reconstruction-quality signals and calibrated failure flags.

Two failure modes have two flags. Their thresholds are in `[quality]` of the
human-optimization TOML, calibrated 2026-08-24 against the user's verdict on 23
labelled clips: high_jump, -bUyE, 1FGkg and pommel_horse are bad, everything else
passes, olympics_2 and balance_beam included.

- `camera`: VGGT hallucinated camera travel (a tripod pan read as a dolly). The flag
  needs both witnesses: a large ratio of camera translation to scene depth, and a
  body carrying acceleration that no contact force can explain. The ratio alone
  cannot tell a real handheld move (boulder_1: 0.71, physics coherent at 1 BW) from
  a fake dolly (1FGkg: 0.68 with 2.8 BW inexplicable). A hallucinated dolly corrupts
  the world and the trajectory, a real one corrupts neither.
- `depth`: the human depth cloud is smeared along the view ray
  (`bvr.geometry.depth_smear`). The threshold is the smear weight's own dead-zone
  edge, one number with one meaning.

`estimate_contacts` computes and saves them: it is the earliest stage where all three
signals exist, since the residual comes from its force witness.
"""

from __future__ import annotations

import numpy as np
import torch

from bvr import camera


def cam_motion_ratio(extrinsics: np.ndarray, scene_points: np.ndarray) -> float:
    """Return the camera translation spread over the median scene distance.

    A hallucinated dolly reads well above 0 (high_jump: 1.3), a static camera about
    0. The ratio is scale invariant: both lengths live in the same, possibly
    up-to-scale, world.

    Args:
        extrinsics: (T, 4, 4) world-to-camera transforms.
        scene_points: (N, 3) world points of the scene.

    Returns:
        Twice the largest camera distance from the mean camera centre, over the
        median distance of the scene points from it.
    """
    cam = camera.centers(torch.as_tensor(extrinsics, dtype=torch.float64)).numpy()
    spread = float(np.linalg.norm(cam - cam.mean(0), axis=1).max()) * 2.0
    depth = float(
        np.median(
            np.linalg.norm(np.asarray(scene_points, np.float64) - cam.mean(0), axis=1)
        )
    )
    return spread / max(depth, 1e-9)


def smear_median(
    human_points: np.ndarray,
    frame_id: np.ndarray,
    obj_id: np.ndarray,
    extrinsics: np.ndarray,
) -> float:
    """Return the median smear over all measurable (person, frame) clouds.

    The clouds are grouped per person, as the scale stage measures smear. Pooling two
    people into one frame cloud would read their separation as smear when it is
    along the view ray, or dilute a real streak when it is lateral.

    Args:
        human_points: (N, 3) world points of every person and frame.
        frame_id: (N,) frame of each point.
        obj_id: (N,) person of each point.
        extrinsics: (T, 4, 4) world-to-camera transforms.

    Returns:
        The median smear, or NaN when no cloud is measurable.
    """
    from .depth_smear import alongray_smear

    cam = camera.centers(torch.as_tensor(extrinsics, dtype=torch.float64)).numpy()
    pts = np.asarray(human_points)
    fr = np.asarray(frame_id, np.int64)
    oid = np.asarray(obj_id, np.int64)
    if not pts.shape[0]:
        return float("nan")

    # Sort the points by (person, frame) and measure each run of one key.
    key = oid * np.int64(len(cam)) + fr
    order = np.argsort(key, kind="stable")
    pts, fr, key = pts[order], fr[order], key[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    bounds = np.r_[starts, key.size]
    smears = [
        alongray_smear(pts[bounds[i] : bounds[i + 1]], cam[fr[bounds[i]]])
        for i in range(starts.size)
    ]

    smears = np.asarray([s for s in smears if np.isfinite(s)])
    if not smears.size:
        return float("nan")
    return float(np.median(smears))


def quality_flag(
    cam_ratio: float,
    res_before_bw: float,
    smear_med: float,
    *,
    cam_depth_max: float,
    res_before_bw_max: float,
    smear_med_max: float,
) -> str:
    """Return the quality flag of a clip from its three signals.

    NaN in any signal never raises a flag: a missing witness is no evidence of
    failure. The camera flag needs both of its signals above their thresholds.

    Args:
        cam_ratio: The clip's `cam_motion_ratio`.
        res_before_bw: Median residual before forces, in body weights.
        smear_med: The clip's `smear_median`.
        cam_depth_max: Largest camera ratio that passes.
        res_before_bw_max: Largest residual that passes.
        smear_med_max: Largest smear that passes.

    Returns:
        "camera", "depth", "camera+depth", or "" when the clip passes.
    """
    flags = []
    if cam_ratio > cam_depth_max and res_before_bw > res_before_bw_max:
        flags.append("camera")
    if smear_med > smear_med_max:
        flags.append("depth")
    return "+".join(flags)
