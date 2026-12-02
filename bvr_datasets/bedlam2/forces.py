"""BEDLAM2 contact forces from the kindyn_1 force solve at a frozen pose.

BEDLAM2 gives us the motion (mocap, exact), and `bvr_datasets/bedlam2/label_bedlam2.py`
gives us which contact frames are on the floor. What neither states is the force each
contact carries. `kindyn_1` (`bvr.stages.solve_dynamics`) already answers that
question for estimated bodies, in two phases: the forces at the held starting pose,
then pose and forces together. Here the pose is ground truth, so the second phase
would only pull it away from the truth. The first phase alone is the whole solve.

That phase is an L-BFGS over the per-contact-frame forces, every force held inside a
45 degree friction pyramid about its frame's contact normal, with the dynamics terms
of `[stages.kindyn_1.weights]` as the objective (`bvr.terms.dynamics`): root wrench
residual, force size and smoothness, strength-weighted joint torques. The one addition
is the `force_edge` term (the OpenCap work), which prices the force on the first and
last frame of every contact interval so a load ramps in and out instead of stepping.
Its speed scale lets a genuine landing step while a walking heel strike may not.
"""

from __future__ import annotations

import json
from pathlib import Path

import better_human as bh
import numpy as np
import torch
from better_robot import optim

from bvr import body
from bvr.terms import dynamics, motion, objective

FORCE_METHOD = "bedlam2-kindyn-frozen-v2"


def edge_weights(
    held: torch.Tensor, height: torch.Tensor, *, fps: float, speed_m_s: float
) -> torch.Tensor:
    """Weigh where force_edge prices a force: each contact interval's ends.

    The ends are the first and last frame of each contact interval. A switch is scaled
    by 1 / (1 + (v / speed_m_s)^2), with v the body's vertical speed across it:
    downward at an onset, upward at a release. A force step at a contact switch is the
    impulse that changes the whole body's momentum, so the allowed step grows with the
    body's speed. A drop-jump landing at 2.5 m/s may step to a large force, a walking
    heel strike with the body descending at 0.2 m/s may not. It is the body's speed,
    not the foot's: a swinging foot arrives at 1 m/s in ordinary walking, the same as a
    soft landing.

    Args:
        held: (P, T, F) bool, where a contact frame touches.
        height: (P, T) the root's height in metres.
        fps: Frames per second.
        speed_m_s: The speed scale in m/s.

    Returns:
        (P, T, F) weight of force_edge at each frame and contact frame.
    """
    held = held.float()
    onset, release = torch.zeros_like(held), torch.zeros_like(held)
    onset[:, 1:] = held[:, 1:] * (1.0 - held[:, :-1])
    release[:, :-1] = held[:, :-1] * (1.0 - held[:, 1:])

    # The root's vertical speed: downward into an onset, upward out of a release.
    rate = torch.zeros_like(height)
    rate[:, 1:] = (height[:, 1:] - height[:, :-1]) * fps
    rise = torch.zeros_like(rate)
    rise[:, :-1] = torch.relu(rate[:, 1:])
    speed = onset * torch.relu(-rate)[..., None] + release * rise[..., None]
    return (onset + release).clamp(max=1.0) / (1.0 + (speed / speed_m_s) ** 2)


def scene_forces(
    gt_dir: Path,
    *,
    human: bh.HumanModel,
    config: dict,
    edge_weight: float,
    edge_speed_m_s: float,
) -> dict:
    """Solve every person in one BEDLAM2 scene, the people as one batch.

    Args:
        gt_dir: The scene's `features/gt/<aa>/<bb>/<scene_id>` directory, holding
            `smplx.npz`, `gravity.npz` and the `contacts.npz` the labels step wrote.
        human: The pipeline's body (`bvr.body.load`), on the device the solve runs
            on.
        config: The resolved `configs/bvr.toml`. Its `[stages.kindyn_1]` dynamics
            weights and forces phase, `[torque_multipliers]`, `[friction]` and
            `[optimizer]` are used.
        edge_weight: The weight of `force_edge`.
        edge_speed_m_s: The speed scale of `force_edge`.

    Returns:
        The arrays `save_forces` stores, keyed by npz field name.

    Raises:
        ValueError: The labels name other contact frames than the body, or other
            people than smplx.npz.
    """
    device = human.spec.device
    meta = np.load(gt_dir / "smplx.npz")
    gravity = np.load(gt_dir / "gravity.npz")
    labels = np.load(gt_dir / "contacts.npz")
    names = list(human.contact_frames.names)
    label_names = [str(n) for n in labels["contact_frame_names"]]

    # The labels must match the body's contact frames and the scene's people.
    if label_names != names:
        raise ValueError(
            f"{gt_dir / 'contacts.npz'} labels {label_names} "
            f"but the body has contact frames {names}"
        )
    if not np.array_equal(labels["object_ids"], meta["object_ids"]):
        raise ValueError(
            f"{gt_dir / 'contacts.npz'} labels other people than smplx.npz"
        )

    # The scene's trajectory, labels and the body under its gravity.
    options = config["stages"]["kindyn_1"]
    half_angle = float(config["friction"]["half_angle_deg"])
    down = np.asarray(gravity["gravity_world"], np.float32)
    fps = float(meta["fps"])
    q = torch.as_tensor(meta["q"], device=device)
    held = torch.as_tensor(np.asarray(labels["frame_contact"], bool), device=device)
    people, frames = q.shape[:2]
    tracked = torch.ones(people, frames, dtype=torch.bool, device=device)

    time = motion.Time(fps)
    identity = dynamics.under_gravity(
        body.bake(human, torch.as_tensor(meta["betas"], device=device)),
        torch.as_tensor(down, device=device),
    )
    # The pyramids stand where the pose puts the skin.
    state = objective.posed(identity, q)
    edges = (
        dynamics.cone_edges(body.frame_normals(body.contact_frames(state)), half_angle)
        * held[..., None, None]
    )

    # The ends of each contact interval, priced by the root's vertical speed.
    up = -torch.nn.functional.normalize(torch.as_tensor(down, device=device), dim=0)
    edge = edge_weights(
        held,
        state.joint_translations[..., 0, :] @ up,
        fps=fps,
        speed_m_s=edge_speed_m_s,
    )

    weight = dynamics.weight(identity)
    rows = dynamics.counted_rows(time, tracked, held)
    scale = 0.5 / (rows.sum(dim=1).clamp_min(1) * weight.square())

    # The pose is fixed, so inverse dynamics runs once and the torques are affine in
    # the forces (dynamics.balance).
    problem = optim.Problem({"activation": q.new_zeros(*held.shape, 4)})

    dynamics.register(
        problem,
        identity,
        edges=edges,
        held=held,
        tracked=tracked,
        time=time,
        multipliers=config["torque_multipliers"],
        fixed=state,
    )

    problem.scalar(
        "force_edge",
        lambda forces: (
            scale * (edge[..., None] * forces.square()).flatten(1).sum(dim=1)
        ),
        reads=("forces",),
        weight=0.0,
    )

    # One L-BFGS phase over the forces, with the kindyn_1 weights and force_edge.
    weights = {
        **{name: options["weights"][name] for name in dynamics.TERMS},
        "force_edge": edge_weight,
    }

    result = optim.run(
        problem,
        [
            optim.Phase(
                optim.LBFGS(
                    history=options["forces_history"],
                    line_search=config["optimizer"]["lbfgs_line_search"],
                    gradient_tolerance=options["gradient_tolerance"],
                ),
                options["iterations"]["forces"],
                name="forces",
                weights=weights,
            )
        ],
    )

    # The forces, the torques they need and the root residual.
    forces, torques, root, sizes = dynamics.readout(
        state, result.x["activation"], edges, time=time, tracked=tracked, counted=rows
    )
    parents = torch.as_tensor(human.contact_frames.parent_joints, device=device)
    joints = len(human.spec.joint_names)

    # The people the mask step found no usable frame for stay solved (their motion
    # is still ground truth) but flagged, exactly as the bodies are.
    valid = np.ones((people, frames), bool)
    boxes = gt_dir / "bboxes.npz"
    if boxes.is_file():
        valid &= np.asarray(np.load(boxes)["person_valid"], bool)[:, None]

    def numpy(value: torch.Tensor) -> np.ndarray:
        """Return a detached CPU copy of a tensor as an array."""
        return value.detach().cpu().numpy()

    return {
        "force_method": np.str_(FORCE_METHOD),
        "frame_forces": numpy(forces),  # (P, N, F, 3) world N
        "contact_forces_world": numpy(
            forces.new_zeros(people, frames, joints, 3).index_add(2, parents, forces)
        ),
        "joints_world": numpy(state.joint_translations),  # (P, N, J, 3)
        "torque_mag": numpy(sizes),  # (P, N, J)
        "joint_torques": numpy(torques),  # (P, N, nv)
        "base_wrench": numpy(root),  # (P, N, 6) root frame
        "total_mass": numpy(weight / dynamics.GRAVITY),  # (P,) kg
        "frame_contact": numpy(held),  # (P, N, F) labels used
        "contact_frame_names": np.array(names),
        "contact_frame_parents": numpy(parents),
        # Body fields the viewer's force sources carry, so this file reads like
        # kindyn_1.npz.
        "q": meta["q"],
        "betas": meta["betas"],
        "valid_mask": valid,
        "joint_names": meta["joint_names"],
        "parents": meta["parents"],
        "object_ids": np.asarray(meta["object_ids"], np.int32),
        "num_people": np.int32(people),
        "num_frames": np.int32(frames),
        "fps": np.float32(fps),
        "gravity_world": down,
        "cone_half_angle_deg": np.float32(half_angle),
        "edge_speed_m_s": np.float32(edge_speed_m_s),
        "weights": np.str_(
            json.dumps(
                {name: value for name, value in weights.items() if value},
                sort_keys=True,
            )
        ),
    }


def save_forces(path: Path, fields: dict) -> None:
    """Write `gt/forces.npz` with the force fields that kindyn_1.npz carries.

    Args:
        path: The file to write.
        fields: The arrays of `scene_forces`, keyed by npz field name.
    """
    np.savez_compressed(path, **fields)
