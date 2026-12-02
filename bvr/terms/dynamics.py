"""Dynamics: contact forces, and the terms that make pose and forces agree.

Inverse dynamics gives the generalised force a body needs to move the way it does,
once its contact forces f are counted:

    torques = M(q) a + b(q, v) + g(q) - sum over contact frames of J^T f

The first six rows belong to the root, which has no motor: what is left there once the
contact forces f are counted is the root residual, zero for a motion its contacts
explain. The other rows are the joint torques. Velocity and acceleration are central
differences over the stride of the frame-rate rule (`bvr.terms.motion`): row t reads
frames t - h, t and t + h and counts only where those frames, and the frames between
them, are tracked.

A contact frame carries force only where its label says it touches, and only the way
its skin faces: the force is a non-negative combination of the four edges of a friction
pyramid about the negated skin normal (`cone_edges`). Skin pushes; it does not pull.
That is what stops one limb from explaining another's load.

Forces are world vectors in newtons, (P, T, F, 3). Every term is divided by the body
weight squared and by the number of rows that count, so a weight means the same for
every body and every clip length. Tensors carry people first and time second; a term
returns one loss per person, (P,).
"""

from __future__ import annotations

import dataclasses
import math
from functools import partial

import better_human as bh
import torch
from better_robot import Model, kinematics, optim
from better_robot.dynamics import contact_wrenches, inverse_dynamics
from torch.nn.functional import normalize, pad, softplus

from bvr.terms import Term, motion

# Standard gravity (m/s^2).
GRAVITY = 9.81

# The lever arm (m) that puts a root torque beside a root force: the torque over it is a
# force.
LEVER = 0.2

# The terms `register` adds. A phase that solves the forces of a fixed pose weights only
# these.
TERMS = (
    "root_force",
    "root_torque",
    "force_magnitude",
    "force_rate_magnitude",
    "force_rate_direction",
    "force_acceleration_magnitude",
    "force_acceleration_direction",
    "force_jerk_magnitude",
    "force_jerk_direction",
    "torque_magnitude",
    "torque_rate",
    "torque_acceleration",
)


def under_gravity(identity: bh.Identity, down: torch.Tensor) -> bh.Identity:
    """Return the identity in a world where gravity pulls along a direction.

    Args:
        identity: The bodies.
        down: (3,) direction of gravity, of any length.

    Returns:
        The identity, its model's gravity set to standard gravity along down.
    """
    gravity = torch.cat((GRAVITY * normalize(down, dim=0), down.new_zeros(3)))
    return dataclasses.replace(
        identity, model=identity.model.with_values(gravity=gravity)
    )


def weight(identity: bh.Identity) -> torch.Tensor:
    """Return the body weight of each person in newtons.

    Args:
        identity: The bodies, baked by `bvr.body.bake`.

    Returns:
        (P,) body weight of each person in newtons.

    Raises:
        ValueError: The identity carries no mass.
    """
    if not identity.has_mass:
        raise ValueError(
            "the identity carries no mass (identity.has_mass is False): "
            "bake it with mass=True"
        )
    return GRAVITY * identity.model.body_inertias[:, 0, :, 0].sum(dim=-1)


def joint_weights(model: Model, multipliers: dict[str, float]) -> torch.Tensor:
    """Return what a unit of torque costs at each joint coordinate.

    A joint reads the entry of its group, its name without side and number: left_hip is
    hip, spine2 is spine, right_index3 is index. A weak joint costs more, so a load that
    an arm or a leg could carry lands on the leg.

    Args:
        model: The body's kinematic model.
        multipliers: The table [torque_multipliers], a cost per joint group.

    Returns:
        (nv - 6,) cost of each joint coordinate.
    """
    groups = [
        name.removeprefix("left_").removeprefix("right_").rstrip("0123456789")
        for name in model.joint_names
    ]

    # One cost per velocity coordinate, the root's six left out.
    costs = [
        multipliers[group]
        for group, width in zip(groups[2:], model.nvs[2:])
        for _ in range(width)
    ]
    return torch.tensor(costs, dtype=model.dtype, device=model.device)


def cone_edges(normals: torch.Tensor, half_angle_deg: float) -> torch.Tensor:
    """Return the unit edges of the friction pyramid of skin.

    The pyramid opens about the negated normal, the way a surface pushes back on the
    skin that faces it, with its edges half_angle_deg off that axis. A non-negative
    combination of the edges stays inside the friction cone.

    Args:
        normals: (..., 3) outward normals of the skin.
        half_angle_deg: Angle in degrees of each edge off the axis.

    Returns:
        (..., 4, 3) unit edges.
    """
    # Two directions across the axis, from a seed that is not parallel to it.
    axis = -normals
    seed = torch.where(
        axis[..., :1].abs() > 0.9,
        axis.new_tensor([0.0, 1.0, 0.0]),
        axis.new_tensor([1.0, 0.0, 0.0]),
    )
    first = normalize(torch.linalg.cross(axis, seed), dim=-1)
    second = torch.linalg.cross(axis, first)

    slope = math.tan(math.radians(half_angle_deg))
    edges = torch.stack(
        (
            axis + slope * first,
            axis - slope * first,
            axis + slope * second,
            axis - slope * second,
        ),
        -2,
    )
    return normalize(edges, dim=-1)


def cone_forces(
    activation: torch.Tensor, edges: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Return world forces in newtons from activations in body weights.

    This is a cached value of the fit. A force is softplus(weight * activation) newtons
    along each of the four edges of its pyramid: it cannot leave the pyramid, it is the
    activation itself above a newton or so, and it has a gradient everywhere, which a
    coefficient clamped at zero would not. Where a contact frame may carry no force its
    edges are zero. The activations are in body weights so that they are of the size of
    the pose's coordinates: one line search then steps both, and its first step is not
    lost in rounding.

    Args:
        activation: (P, T, F, 4) activation of each edge, in body weights.
        edges: (P, T, F, 4, 3) edges of each pyramid.
        weight: (P,) body weight of each person in newtons.

    Returns:
        (P, T, F, 3) world forces in newtons.
    """
    return torch.einsum(
        "ptfg,ptfgd->ptfd", softplus(weight[:, None, None, None] * activation), edges
    )


def stencil_rows(time: motion.Time, tracked: torch.Tensor) -> torch.Tensor:
    """Return the frames whose stencil is tracked.

    Frame t counts when frames t - h to t + h are all tracked. A frame beyond an end of
    the clip counts as tracked. The first and last h frames have no stencil, and `rates`
    takes the body at rest there: the balance of a body at rest still says which
    contacts hold it. A frame beside a tracking gap does not count: what it would be
    differenced against is a held pose.

    Args:
        time: Time axis of the clip.
        tracked: (P, T) bool, whether each person is tracked in each frame.

    Returns:
        (P, T) bool, whether each frame's stencil is tracked.
    """
    return time.rows(pad(tracked, (time.stride, time.stride), value=True), 2)


def counted_rows(
    time: motion.Time, tracked: torch.Tensor, held: torch.Tensor
) -> torch.Tensor:
    """Return the frames whose inverse dynamics count.

    A frame counts when its stencil is tracked (`stencil_rows`) and the person has a
    contact label somewhere in the clip. A person without one is fitted kinematically:
    nothing holds the body up, so no row of theirs counts.

    Args:
        time: Time axis of the clip.
        tracked: (P, T) bool, whether each person is tracked in each frame.
        held: (P, T, F) bool, the contact labels.

    Returns:
        (P, T) bool, whether each frame counts.
    """
    return stencil_rows(time, tracked) & held.any(dim=(1, 2))[:, None]


def rates(
    time: motion.Time, velocity: torch.Tensor, acceleration: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the velocity and acceleration of the pose at every frame.

    Frame t gets the central differences over t - h, t, t + h; the first and last h
    frames have no such stencil and get zeros, a body at rest.

    Args:
        time: Time axis of the clip.
        velocity: (P, T - h, nv) strided velocity of the pose per reference step
            (`bvr.terms.motion.velocity`).
        acceleration: (P, T - 2h, nv) its difference, per reference step.

    Returns:
        (P, T, nv) velocity per second and (P, T, nv) acceleration per second squared.
    """
    # Per second from per reference step, with zeros at the ends.
    stride, rate = time.stride, motion.REFERENCE_RATE
    ends = (0, 0, stride, stride)
    return pad(0.5 * rate * (velocity[:, :-stride] + velocity[:, stride:]), ends), pad(
        rate**2 * acceleration, ends
    )


def torques(
    body: bh.HumanState,
    velocity: torch.Tensor,
    acceleration: torch.Tensor,
    forces: torch.Tensor,
    *,
    time: motion.Time,
) -> torch.Tensor:
    """Return the inverse dynamics of a moving body under contact forces.

    This is a cached value of the fit. Columns 0 to 2 are the root residual force (N)
    and 3 to 5 the root residual torque (N m), both in the root's own frame; the rest
    are the joint torques. The gradient reaches the pose through the body, its
    derivatives and the lever arms of the forces.

    Args:
        body: The posed bodies.
        velocity: (P, T - h, nv) strided velocity per reference step.
        acceleration: (P, T - 2h, nv) strided acceleration per reference step.
        forces: (P, T, F, 3) world contact forces in newtons.
        time: Time axis of the clip.

    Returns:
        (P, T, nv) generalised forces.
    """
    v, a = rates(time, velocity, acceleration)

    # The contact forces as wrenches on the body, then the inverse dynamics under them.
    wrenches = contact_wrenches(
        body.model,
        body.kinematics,
        forces=forces,
        frames=body.identity.human.contact_frames.names,
    )
    return inverse_dynamics(
        body.model, body.kinematics, v=v, a=a, external_forces=wrenches
    )


@torch.no_grad()
def balance(
    state: bh.HumanState, time: motion.Time
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split the inverse dynamics of a fixed motion by contact frame.

    The parts are the inverse dynamics without contact and what each contact frame
    adds. At a fixed pose inverse dynamics is affine in the contact forces: with forces
    f (P, T, F, 3) it is free - einsum("ptfdr,ptfd->ptr", jacobians, f). One product per
    evaluation instead of an inverse dynamics pass: the form a solve of forces alone
    reads. The first six columns are the root's rows.

    Args:
        state: The posed bodies.
        time: Time axis of the clip.

    Returns:
        free (P, T, nv), the inverse dynamics without contact, and jacobians
        (P, T, F, 3, nv), the contact frames' translation Jacobians.
    """
    model, names = state.model, state.identity.human.contact_frames.names
    velocity = motion.velocity(model, time)(state.q)
    v, a = rates(time, velocity, time.difference(velocity))
    free = inverse_dynamics(model, state.kinematics, v=v, a=a)
    jacobians = kinematics.point_jacobian(
        model, state.kinematics, frames=names, points=free.new_zeros(len(names), 3)
    )
    return free, jacobians


@torch.no_grad()
def readout(
    state: bh.HumanState,
    activation: torch.Tensor,
    edges: torch.Tensor,
    *,
    time: motion.Time,
    tracked: torch.Tensor,
    counted: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Read out a solved activation as the force files store it.

    Args:
        state: The posed bodies.
        activation: (P, T, F, 4) solved activation of each edge, in body weights.
        edges: (P, T, F, 4, 3) edges of each pyramid.
        time: Time axis of the clip.
        tracked: (P, T) bool, whether each person is tracked in each frame.
        counted: (P, T) bool, the frames whose inverse dynamics count.

    Returns:
        (forces, torques, root, sizes): world forces (P, T, F, 3) in newtons, inverse
        dynamics (P, T, nv), zero where the stencil reads a frame that is not tracked,
        the root residual (P, T, 6) and one torque size per joint (P, T, J), both zero
        outside counted.
    """
    forces = cone_forces(activation, edges, weight(state.identity))
    velocity = motion.velocity(state.identity.human.model, time)(state.q)
    generalised = torques(state, velocity, time.difference(velocity), forces, time=time)
    generalised = generalised * stencil_rows(time, tracked)[..., None]

    # One size per joint: the root's six rows, then three rows per joint.
    sizes = torch.cat(
        (
            generalised[..., :6].norm(dim=-1, keepdim=True),
            generalised[..., 6:].unflatten(-1, (-1, 3)).norm(dim=-1),
        ),
        dim=-1,
    )

    # The root residual and the sizes count only on counted frames.
    return (
        forces,
        generalised,
        generalised[..., :6] * counted[..., None],
        sizes * counted[..., None],
    )


def register(
    problem: optim.Problem,
    identity: bh.Identity,
    *,
    edges: torch.Tensor,
    held: torch.Tensor,
    tracked: torch.Tensor,
    time: motion.Time,
    multipliers: dict[str, float],
    fixed: bh.HumanState | None = None,
) -> None:
    """Put the physics on a problem whose variables include the activation.

    Cached values: forces (`cone_forces`) and torques (`torques`). The terms are TERMS,
    each off until a phase weights it: the root residual, then force and joint torque
    and their strided derivatives, the force's split along and across its mean
    direction over the window. A person without a contact has no force to hold the body
    up with, and the root rows alone would pull the fit into free fall: no row counts
    for such a person, so every term here is zero and the fit stays kinematic.

    Args:
        problem: The problem; its variables include activation (P, T, F, 4).
        identity: The bodies, under the clip's gravity (`under_gravity`).
        edges: (P, T, F, 4, 3) the friction pyramids (`cone_edges`), zero where not
            held. They are fixed for the solve: a pyramid that turned with the pose
            would be a target the pose could rotate to make force cheap.
        held: (P, T, F) bool, where a contact frame may carry force: labelled, on a
            tracked frame.
        tracked: (P, T) bool, whether each person is tracked in each frame.
        time: Time axis of the clip.
        multipliers: The table [torque_multipliers].
        fixed: The posed bodies of a motion that the solve does not move. Without it
            the problem is a kinematic one (`bvr.terms.objective.kinematics_problem`)
            and the torques follow its pose. With it the forces are all there is to
            solve: inverse dynamics runs once (`balance`), and the activation is the
            one variable the terms read.
    """
    # Every term is divided by the body weight squared and by the rows that count.
    rows = counted_rows(time, tracked, held)
    newtons = weight(identity)
    scale = 0.5 / (rows.sum(dim=1).clamp_min(1) * newtons.square())
    costs = joint_weights(identity.model, multipliers)

    problem.cached(
        partial(cone_forces, edges=edges, weight=newtons),
        name="forces",
        reads=("activation",),
    )

    # The torques follow the moving pose, or come from one product at a fixed pose.
    if fixed is None:
        problem.cached(
            partial(torques, time=time),
            name="torques",
            reads=("body", "velocity", "acceleration", "forces"),
        )
    else:
        free, jacobians = balance(fixed, time)
        problem.cached(
            lambda forces: free - torch.einsum("ptfdr,ptfd->ptr", jacobians, forces),
            name="torques",
            reads=("forces",),
        )

    # The root residual and the force's size.
    term = partial(problem.scalar, weight=0.0)
    term(
        "root_force", _squares(scale, rows[..., None], slice(0, 3)), reads=("torques",)
    )
    term(
        "root_torque", _squares(scale, rows[..., None], slice(3, 6)), reads=("torques",)
    )
    term("force_magnitude", _squares(scale, 1.0), reads=("forces",))

    # The force's strided derivatives, split along and across its mean direction.
    for order, name in enumerate(("rate", "acceleration", "jerk"), start=1):
        problem.cached(
            partial(force_split, time=time, order=order),
            name=f"force_{name}",
            reads=("forces",),
        )

        # Each part counts on the rows where the label holds on every frame.
        steady = time.rows(held, order)[..., None]
        term(
            f"force_{name}_magnitude",
            _squares(scale, steady, 0),
            reads=(f"force_{name}",),
        )
        term(
            f"force_{name}_direction",
            _squares(scale, steady, 1),
            reads=(f"force_{name}",),
        )

    # The joint torques and their strided derivatives, each priced by its joint.
    term(
        "torque_magnitude",
        _squares(scale, rows[..., None] * costs, slice(6, None)),
        reads=("torques",),
    )

    for order, (lower, name) in enumerate(
        (("torques", "torque_rate"), ("torque_rate", "torque_acceleration")), 1
    ):
        problem.cached(time.difference, name=name, reads=(lower,))
        term(
            name,
            _squares(scale, time.rows(rows, order)[..., None] * costs, slice(6, None)),
            reads=(name,),
        )


def force_split(forces: torch.Tensor, *, time: motion.Time, order: int) -> torch.Tensor:
    """Split a derivative of the forces along and across their mean direction.

    The derivative is the strided one of the given order. The mean is over the frames
    the derivative reads.

    Args:
        forces: (P, T, F, 3) world contact forces.
        time: Time axis of the clip.
        order: Order of the derivative.

    Returns:
        (P, T - order h, F, 3, 2) the part of the derivative that changes the force's
        size, and the part that turns it, each a vector.
    """
    change, stride, frames = forces, time.stride, forces.shape[1] - order * time.stride
    for _ in range(order):
        change = time.difference(change)

    # The mean direction of the order + 1 frames each row reads.
    direction = normalize(
        sum(
            forces[:, step * stride : step * stride + frames]
            for step in range(order + 1)
        ),
        dim=-1,
    )
    along = (change * direction).sum(dim=-1, keepdim=True) * direction
    return torch.stack((along, change - along), dim=-1)


def _squares(
    scale: torch.Tensor,
    counted: torch.Tensor | float,
    columns: slice | int = slice(None),
) -> Term:
    """Build a term: scale times a sum of squares over the counted entries.

    The term is scale (P,) times the sum of squares of the last axis's columns of a
    value (P, ...), over the entries where counted (which broadcasts against them)
    holds.
    """

    def loss(value: torch.Tensor) -> torch.Tensor:
        return scale * (value[..., columns].square() * counted).flatten(1).sum(dim=1)

    return loss
