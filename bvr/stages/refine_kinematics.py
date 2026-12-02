"""Steps kinematics_1 and kinematics_2: fit body trajectories to the video.

kinematics_1 starts from the scale stage's pre-fit bodies (the converter's, where there
is no pre-fit) and fits them to the keypoints, the depth points and the scene, in four
phases:

    root    the root pose alone finds its place
    full    all joints, still without the scene
            contacts are detected once on this body, before any contact term has
            acted, and frozen
    refine  the scene keeps contact frames out of it and holds the detected
            contacts on it
    polish  L-BFGS

kinematics_2 starts from that result and from the labels of contacts_1. In each of its
phases (root, full, refine) a labelled contact frame is pulled to the wall the camera
sees at its own pixel, which seats a body that hovered. The people of a clip are one
batch: one problem, one loss per person. A person without a tracked frame or without
keypoints is written as they came.

Both steps write the same body file (`bvr.body.save`). `drift_pre` and `auto_labels`
are what kinematics_1 detected: how far each contact frame moved across the stillness
window before contact was enforced, and the labels it froze (1, or -1 for none).
kinematics_2 hands both on unchanged, because a drift measured after contact terms held
a frame still would confirm the labels that held it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import better_human as bh
import numpy as np
import torch
from better_robot import optim

from bvr import body, files, fit, paths, run
from bvr.contacts import detector
from bvr.terms import objective

log = logging.getLogger(__name__)

# Coordinates of q: the root pose comes first, then the body joints; the fingers are the
# rest.
ROOT, BODY = 7, 7 + 4 * (body.BODY_JOINTS - 1)


def load(stage: run.Stage) -> Callable[[paths.Clip], None]:
    """Build the process of the step the stage runs.

    Args:
        stage: The stage, naming kinematics_1 or kinematics_2.

    Returns:
        The process, a function of one clip.
    """
    human = body.load(stage.device)
    step = {"kinematics_1": kinematics_1, "kinematics_2": kinematics_2}[stage.step]
    return lambda clip: step(clip, human, stage.config)


def kinematics_1(clip: paths.Clip, human: bh.HumanModel, config: dict) -> None:
    """Fit a clip's pre-fit bodies to its video and write kinematic_1.npz.

    Without a pre-fit the converter's bodies start the fit.

    Args:
        clip: The clip.
        human: The body model.
        config: The config tables.
    """
    prefit = clip.find(paths.PREFIT)
    start = (
        files.load_npz(prefit, "bvr-prefit")
        if prefit.exists()
        else files.load_npz(clip.find(paths.SMPLX_PARAMS), "bvr-smplx")
    )
    evidence = fit.Evidence(clip, human, config, start)
    options, tracked = (
        config["stages"]["kinematics_1"],
        start["valid_mask"].astype(bool),
    )
    betas, q = body.from_classic(human, start, tracked, evidence.cameras[0])

    # Baked before the fit; a bake after it gives the same file: BetterHuman's bake
    # avoids pytorch#203889 (index_add_).
    identity = body.bake(human, betas)
    q = smooth_fingers(q, tracked, options["finger_smooth_s"] * evidence.time.fps)

    # A person who is not fitted keeps a NaN drift and no labels.
    drift = torch.full(
        (*tracked.shape, len(human.contact_frames.names)), torch.nan, device=q.device
    )
    labels = torch.zeros_like(drift, dtype=torch.bool)

    if len(evidence.people):
        fitted, own = body.bake(human, betas[evidence.people]), q[evidence.people]
        problem = evidence.problem(
            fitted,
            own,
            config["auto_contact"],
            cloud=evidence.depth_points(fitted, own),
        )
        iterations, weights, root = (
            options["iterations"],
            options["weights"],
            config["stages"]["root"],
        )
        free = first(BODY, human) if options["freeze_fingers"] else None

        # Phases root and full place the body, still without the scene.
        placed = optim.run(
            problem,
            [
                fit.adam(
                    "root",
                    root["iterations"],
                    config,
                    weights=root["weights"],
                    free=first(ROOT, human),
                ),
                fit.adam(
                    "full",
                    iterations["full"],
                    config,
                    free=free,
                    weights=weights | dict.fromkeys(objective.CONTACT_TERMS, 0.0),
                ),
            ],
        )

        # Contacts are detected once on this body, before any contact term has acted,
        # and frozen.
        labels[evidence.people], drift[evidence.people] = _detect_contacts(
            objective.posed(fitted, placed.x["q"]), evidence, config
        )

        # Phases refine and polish keep the contact frames out of the scene and hold
        # the detected contacts on it.
        look = evidence.scene_refresh(fitted)
        result = optim.run(
            problem.with_(data={"labels": labels[evidence.people]}),
            [
                fit.adam(
                    "refine",
                    iterations["refine"],
                    config,
                    weights=weights,
                    free=free,
                    on_start=look,
                ),
                fit.lbfgs(
                    "polish",
                    iterations["polish"],
                    config,
                    weights=weights,
                    free=free,
                    on_start=look,
                ),
            ],
            x=placed.x,
        )
        q[evidence.people] = objective.posed(fitted, result.x["q"]).q

    body.save(
        clip.path(paths.KINEMATIC_1),
        "bvr-kinematics",
        identity,
        q,
        **evidence.header(start),
        drift_pre=drift.cpu().numpy(),
        auto_labels=np.where(labels.cpu().numpy(), 1, -1).astype(np.int8),
    )


def kinematics_2(clip: paths.Clip, human: bh.HumanModel, config: dict) -> None:
    """Seat the bodies on the labels of contacts_1 and write kinematic_2.npz.

    The bodies are those of kinematic_1.npz, the labels those of contacts_1.npz.

    Args:
        clip: The clip.
        human: The body model.
        config: The config tables.

    Raises:
        ValueError: contacts_1.npz names other contact frames than the body.
    """
    start = files.load_npz(clip.find(paths.KINEMATIC_1), "bvr-kinematics")
    contacts = files.load_npz(clip.find(paths.CONTACTS_1), "bvr-contacts")
    if list(contacts["contact_frame_names"]) != list(human.contact_frames.names):
        raise ValueError(
            f"{clip.find(paths.CONTACTS_1)} names other contact frames than the body; "
            "rerun contacts_1"
        )

    evidence = fit.Evidence(clip, human, config, start)
    options, tensor = config["stages"]["kinematics_2"], evidence.tensor
    betas, q = tensor(start["betas"]), tensor(start["q"])

    if len(evidence.people):
        # A person the contact readout does not list has no labels and is fitted
        # without them.
        listed = {person: row for row, person in enumerate(contacts["object_ids"])}
        nowhere = np.zeros(contacts["frame_contact"].shape[1:], bool)
        labels = (
            tensor(
                np.stack(
                    [
                        contacts["frame_contact"][listed[person]]
                        if person in listed
                        else nowhere
                        for person in evidence.object_ids
                    ]
                )
            )
            & evidence.tracked[..., None]
        )

        # Phases root, full and refine pull each labelled frame to its patch of wall.
        fitted = body.bake(human, betas[evidence.people])
        problem = evidence.problem(
            fitted, q[evidence.people], config["contact_attraction"]
        )
        look = evidence.scene_refresh(fitted, labels)
        result = optim.run(
            problem.with_(data={"labels": labels}),
            [
                fit.adam(
                    name,
                    options["iterations"][name],
                    config,
                    weights=options["weights"],
                    free=free,
                    on_start=look,
                )
                for name, free in (
                    ("root", first(ROOT, human)),
                    ("full", None),
                    ("refine", None),
                )
            ],
        )
        q[evidence.people] = objective.posed(fitted, result.x["q"]).q

    body.save(
        clip.path(paths.KINEMATIC_2),
        "bvr-kinematics",
        body.bake(human, betas),
        q,
        **evidence.header(start),
        drift_pre=start["drift_pre"],
        auto_labels=start["auto_labels"],
    )


def _detect_contacts(
    state: bh.HumanState, evidence: fit.Evidence, config: dict
) -> tuple[torch.Tensor, torch.Tensor]:
    """Detect where each person's contact frames touch the scene.

    A frame touches where it is near the scene and still. The drift is the distance a
    frame covers across the stillness window; it is measured here, on the body no
    contact term has touched, and never again. Returns the labels (P, T, F) bool and the
    drift (P, T, F) in metres.
    """
    gate, auto, fps = config["contact_gate"], config["auto_contact"], evidence.time.fps
    names = evidence.human.contact_frames.names

    # Per person: the drift, the scene near each frame, and the contacts both give.
    labels, drifts = [], []
    for frames, seen in zip(body.contact_frames(state), evidence.tracked):
        drift = detector.drift(
            frames[..., :3], seen, fps=fps, window_s=gate["window_s"]
        )
        signals = detector.scene_signals(
            frames[..., :3],
            body.frame_normals(frames),
            evidence.scene,
            prune_margin_m=auto["prune_margin_m"],
        )

        found = detector.detect(
            signals,
            drift,
            names=names,
            close_thresh_m=auto["detect_thresh_m"],
            exit_thresh_m=auto["detect_exit_m"],
            min_frames=gate["detect_min_frames"],
            still_m=gate["still_m"],
            still_override_m=gate["still_override_m"],
            max_dist_m=auto["max_dist_m"],
            conf_thresh=auto["conf_thresh"],
        )
        labels.append(evidence.tensor(found.contact) & seen[:, None])
        drifts.append(drift)

    labels = torch.stack(labels)
    log.info(
        "detected contacts: %s",
        ", ".join(
            f"{name} {count}"
            for name, count in zip(names, labels.sum(dim=(0, 1)).tolist())
            if count
        ),
    )
    return labels, torch.stack(drifts)


def first(coordinates: int, human: bh.HumanModel) -> dict[str, torch.Tensor]:
    """Free the first coordinates of every frame's q and hold the rest.

    Args:
        coordinates: Number of leading coordinates of q that move.
        human: The body model.

    Returns:
        A phase's free mask, {"q": (nq,) bool}.
    """
    return {"q": torch.arange(human.model.nq, device=human.spec.device) < coordinates}


def smooth_fingers(q: torch.Tensor, tracked: np.ndarray, sigma: float) -> torch.Tensor:
    """Smooth the finger quaternions over time with a Gaussian.

    The fingers are not fitted: they keep the converter's hand pose, and this removes
    its frame-to-frame jitter. Each run of tracked frames is filtered alone, with its
    ends repeated. A quaternion and its negative are one rotation, so a run is first
    brought to one hemisphere; the filtered components are normalised again.

    Args:
        q: (P, T, 211) trajectory.
        tracked: (P, T) bool, whether each person is tracked in each frame.
        sigma: Standard deviation of the Gaussian, in frames.

    Returns:
        (P, T, 211) a copy of q with the fingers smoothed, or q itself when sigma is
        not positive.
    """
    if sigma <= 0:
        return q

    q = q.clone()
    for person, seen in enumerate(tracked):
        # Each run of tracked frames, from its first frame to the one after its last.
        edges = np.flatnonzero(np.diff(seen.astype(np.int8), prepend=0, append=0))
        for first, last in zip(edges[::2], edges[1::2]):
            if last - first < 3:
                continue

            # A Gaussian of 3 sigma either side, its radius at most the run's length
            # less one.
            radius = min(round(3.0 * sigma), last - first - 1)
            kernel = torch.exp(
                -0.5
                * (torch.arange(-radius, radius + 1, device=q.device) / sigma).square()
            )

            # Each quaternion flipped, where needed, to the hemisphere of the one
            # before it.
            fingers = q[person, first:last, BODY:].unflatten(-1, (-1, 4))
            flips = torch.where(
                (fingers[1:] * fingers[:-1]).sum(dim=-1) < 0, -1.0, 1.0
            ).cumprod(dim=0)
            signals = (
                torch.cat((fingers[:1], fingers[1:] * flips[..., None]))
                .flatten(1)
                .T[:, None]
            )

            # Filtered with the run's ends repeated, then normalised again.
            padded = torch.nn.functional.pad(
                signals, (radius, radius), mode="replicate"
            )
            smooth = torch.nn.functional.conv1d(
                padded, (kernel / kernel.sum())[None, None]
            )[:, 0].T
            smooth = torch.nn.functional.normalize(
                smooth.unflatten(-1, (-1, 4)), dim=-1
            )
            q[person, first:last, BODY:] = smooth.flatten(1)
    return q


if __name__ == "__main__":
    run.main(load)
