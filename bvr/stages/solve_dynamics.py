"""Step kindyn_1: fit each person's trajectory and contact forces together.

The steps before it fit the motion first and read contacts from it. Here the pose and
the forces at the labelled contact frames are solved as one problem, so that the physics
can reshape the motion: what the forces cannot explain of the root's six rows is a
residual that pulls on the pose too (`bvr.terms.dynamics`). The problem is the
kinematic one of kinematics_2 without the wall patches, with one more variable, the
force activations, and the dynamics terms. Two solves of L-BFGS:

    forces  the pose is held; the forces find what the motion needs
    joint   pose and forces move together under one line search, with the scene

The first is there because forces start at zero, where the root residual says the body
is in free fall and its gradient on the pose means nothing. At a held pose inverse
dynamics runs once and the torques are affine in the forces
(`bvr.terms.dynamics.balance`), so that solve is a problem of its own with the forces
as its one variable. The people of a clip are one batch. A person without contact
labels has no dynamics term and is fitted kinematically, with no forces; a person
without a tracked frame or without keypoints is written as they came.

The file is a body file (`bvr.body.save`) with the solved forces: `frame_forces` at the
contact frames and `contact_forces_world` summed onto their parent joints (N, world),
`joint_torques` (inverse dynamics, the root rows first), `base_wrench` (the root
residual, in the root's frame) and `force_confidence`. All three inverse-dynamics arrays
are zero on the frames whose stencil reaches an untracked frame; the residual and the
torque sizes are also zero for a person without contact labels, whose inverse dynamics
do not count.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import better_human as bh
import numpy as np
import torch
from better_robot import optim

from bvr import body, files, fit, paths, run
from bvr.contacts import confidence
from bvr.terms import dynamics, motion, objective

log = logging.getLogger(__name__)

# What a body file hands on to the next one beside the bodies.
HEADER = (
    "object_ids",
    "valid_mask",
    "fps",
    "video_width",
    "video_height",
    "drift_pre",
    "auto_labels",
)


def load(stage: run.Stage) -> Callable[[paths.Clip], None]:
    """Build the process of step kindyn_1.

    Args:
        stage: The stage.

    Returns:
        The process, a function of one clip.
    """
    human = body.load(stage.device)
    return lambda clip: kindyn_1(clip, human, stage.config)


def kindyn_1(clip: paths.Clip, human: bh.HumanModel, config: dict) -> None:
    """Fit the bodies and their contact forces together and write kindyn_1.npz.

    The bodies start from kinematic_2.npz, the labels are those of contacts_2.npz.

    Args:
        clip: The clip.
        human: The body model.
        config: The config tables.

    Raises:
        ValueError: contacts_2.npz names other contact frames than the body.
    """
    options, device = config["stages"]["kindyn_1"], human.spec.device
    start = files.load_npz(clip.find(paths.KINEMATIC_2), "bvr-kinematics")
    contacts = files.load_npz(clip.find(paths.CONTACTS_2), "bvr-contacts")
    down = files.load_npz(clip.find(paths.GRAVITY), "bvr-gravity")["gravity_world"]
    if list(contacts["contact_frame_names"]) != list(human.contact_frames.names):
        raise ValueError(
            f"{clip.find(paths.CONTACTS_2)} names other contact frames than the body; "
            "rerun contacts_2"
        )

    evidence = fit.Evidence(clip, human, config, start)
    tensor, time, people = evidence.tensor, evidence.time, evidence.people

    q, tracked = tensor(start["q"]), tensor(start["valid_mask"].astype(bool))
    identity = dynamics.under_gravity(
        body.bake(human, tensor(start["betas"])), tensor(down)
    )

    # A fitted person's contact frame may carry force where contacts_2 labels it, on a
    # tracked frame.
    listed = {object_id: row for row, object_id in enumerate(contacts["object_ids"])}
    held = torch.zeros(
        *tracked.shape, len(human.contact_frames.names), dtype=torch.bool, device=device
    )
    for person in people:
        if (row := listed.get(start["object_ids"][person])) is not None:
            held[person] = (
                tensor(contacts["frame_contact"][row]) & tracked[person, :, None]
            )

    # The pyramids stand where the starting pose puts the skin.
    skin = body.frame_normals(body.contact_frames(objective.posed(identity, q)))
    edges = (
        dynamics.cone_edges(skin, config["friction"]["half_angle_deg"])
        * held[..., None, None]
    )
    activation = torch.zeros(*held.shape, 4, device=device)

    if len(people):
        fitted = dynamics.under_gravity(
            body.bake(human, tensor(start["betas"])[people]), tensor(down)
        )
        physics = {
            "edges": edges[people],
            "held": held[people],
            "tracked": evidence.tracked,
            "time": time,
            "multipliers": config["torque_multipliers"],
        }

        # The forces solve at the held pose first, from zero.
        warm = warm_forces(fitted, q[people], physics, config)
        problem = evidence.problem(
            fitted,
            q[people],
            config["contact_attraction"],
            variables={"activation": warm},
        )
        dynamics.register(problem, fitted, **physics)

        # The joint solve moves pose and forces together, with the scene.
        result = optim.run(
            problem.with_(data={"labels": held[people]}),
            [
                fit.lbfgs(
                    "joint",
                    options["iterations"]["joint"],
                    config,
                    weights=options["weights"],
                    on_start=evidence.scene_refresh(fitted),
                )
            ],
        )
        q[people], activation[people] = (
            objective.posed(fitted, result.x["q"]).q,
            result.x["activation"],
        )

    save(clip, start, identity, q, activation, edges, held, down, time)


def warm_forces(
    identity: bh.Identity, q: torch.Tensor, physics: dict, config: dict
) -> torch.Tensor:
    """Solve the forces that carry the bodies at a held pose.

    This is the solve named forces. The pose is held and the forces start at zero; the
    solve is [stages.kindyn_1]'s.

    Args:
        identity: The bodies, under the clip's gravity.
        q: (P, T, 211) held trajectory.
        physics: What `bvr.terms.dynamics.register` takes besides the problem and the
            identity.
        config: The config tables.

    Returns:
        (P, T, F, 4) activations.
    """
    options = config["stages"]["kindyn_1"]
    problem = optim.Problem({"activation": q.new_zeros(*physics["held"].shape, 4)})
    dynamics.register(problem, identity, **physics, fixed=objective.posed(identity, q))

    # Only the dynamics terms are weighted: the forces are the one variable.
    return optim.run(
        problem,
        [
            fit.lbfgs(
                "forces",
                options["iterations"]["forces"],
                config,
                history=options["forces_history"],
                gradient_tolerance=options["gradient_tolerance"],
                weights={name: options["weights"][name] for name in dynamics.TERMS},
            )
        ],
    ).x["activation"]


def save(
    clip: paths.Clip,
    start: dict[str, np.ndarray],
    identity: bh.Identity,
    q: torch.Tensor,
    activation: torch.Tensor,
    edges: torch.Tensor,
    held: torch.Tensor,
    down: np.ndarray,
    time: motion.Time,
) -> None:
    """Write kindyn_1.npz: the bodies with the forces of their activations.

    Args:
        clip: The clip.
        start: The body file the solve started from, whose HEADER passes on.
        identity: The bodies under the clip's gravity.
        q: (P, T, 211) trajectory.
        activation: (P, T, F, 4) solved activations.
        edges: (P, T, F, 4, 3) the pyramids the forces were solved with.
        held: (P, T, F) bool, the labels the forces were solved with.
        down: (3,) direction of the clip's gravity.
        time: Time axis of the clip.
    """
    human, tracked = (
        identity.human,
        torch.as_tensor(start["valid_mask"].astype(bool), device=q.device),
    )
    state, weight = objective.posed(identity, q), dynamics.weight(identity)
    counted = dynamics.counted_rows(time, tracked, held)
    forces, torques, root, sizes = dynamics.readout(
        state, activation, edges, time=time, tracked=tracked, counted=counted
    )

    # Each contact frame's parent joint, onto which its force is summed.
    parents = torch.as_tensor(
        np.array(human.contact_frames.parent_joints), device=q.device
    )
    joints = len(human.spec.joint_names)

    # The force confidence per frame, and its mean over each person's tracked frames.
    trust = confidence.force_confidence(
        root.cpu().numpy(),
        forces.cpu().numpy(),
        counted.cpu().numpy(),
        weight.cpu().numpy(),
    )
    clip_trust = np.array(
        [
            values[rows].mean() if rows.any() else np.nan
            for values, rows in zip(trust, tracked.cpu().numpy())
        ],
        np.float32,
    )

    # One log line: each person's median root residual and clip force confidence.
    residual = (root[..., :3].norm(dim=-1) / weight[:, None]).cpu().numpy()
    log.info(
        "root residual force, median over counted frames (body weights): %s; "
        "force confidence: %s",
        "/".join(
            f"{np.median(values[rows]) if rows.any() else np.nan:.3f}"
            for values, rows in zip(residual, counted.cpu().numpy())
        ),
        "/".join(f"{value:.3f}" for value in clip_trust),
    )

    body.save(
        clip.path(paths.KINDYN_1),
        "bvr-kindyn",
        identity,
        q,
        **{key: start[key] for key in HEADER},
        frame_forces=forces.cpu().numpy(),
        frame_contact=held.cpu().numpy(),
        contact_frame_parents=parents.cpu().numpy(),
        contact_forces_world=forces.new_zeros(*tracked.shape, joints, 3)
        .index_add(2, parents, forces)
        .cpu()
        .numpy(),
        joint_contact=confidence.fold_contacts(
            held.cpu().numpy(), parents.cpu().numpy(), joints
        ),
        joint_torques=torques.cpu().numpy(),
        torque_mag=sizes.cpu().numpy(),
        base_wrench=root.cpu().numpy(),
        joints_world=state.joint_translations.cpu().numpy(),
        total_mass=(weight / dynamics.GRAVITY).cpu().numpy(),
        gravity_world=down.astype(np.float32),
        force_confidence=trust,
        force_confidence_clip=clip_trust,
    )


if __name__ == "__main__":
    run.main(load)
