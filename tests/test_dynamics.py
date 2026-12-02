"""The pieces of the dynamics that are easy to get wrong.

They are the friction pyramid, the stencil and the force split.
"""

from __future__ import annotations

import math

import better_human as bh
import pytest
import torch

from bvr import body
from bvr.terms import dynamics, motion, objective
from bvr.terms.motion import Time


def test_a_cone_force_pushes_back_on_the_skin_and_stays_inside_the_friction_cone() -> (
    None
):
    generator = torch.Generator().manual_seed(0)
    normals = torch.nn.functional.normalize(
        torch.randn(50, 3, generator=generator), dim=-1
    )
    edges = dynamics.cone_edges(normals, 45.0)
    assert torch.allclose(edges.norm(dim=-1), torch.ones(50, 4), atol=1e-6)

    # A positive mix of the edges pushes back on the skin, inside the cone.
    weights_generator = torch.Generator().manual_seed(1)
    force = (torch.rand(50, 4, 1, generator=weights_generator) * edges).sum(dim=-2)
    along = -(force * normals).sum(dim=-1)
    across = (force + along[:, None] * normals).norm(dim=-1)
    assert (along > 0).all() and (
        across <= math.tan(math.radians(45.0)) * along + 1e-6
    ).all()

    # The two sides of a foot's toes face opposite ways, so no force lies in both of
    # their cones.
    assert torch.allclose(
        dynamics.cone_edges(-normals, 45.0).sum(dim=-2), -edges.sum(dim=-2), atol=1e-5
    )


@pytest.mark.parametrize("fps", [25.0, 30.0, 60.0, 120.0])
def test_rates_are_the_velocity_and_acceleration_per_second_at_every_frame_rate(
    fps: float,
) -> None:
    time = Time(fps)
    seconds = torch.arange(40) / fps
    # Accelerates at 3, starts at 2.
    position = (0.5 * 3.0 * seconds.square() + 2.0 * seconds)[None, :, None]
    velocity = time.difference(position)
    v, a = dynamics.rates(time, velocity, time.difference(velocity))

    inside = slice(time.stride, -time.stride)
    assert torch.allclose(a[0, inside, 0], torch.tensor(3.0), atol=2e-2)
    assert torch.allclose(v[0, inside, 0], (3.0 * seconds + 2.0)[inside], atol=1e-3)
    assert not v[0, : time.stride].any() and not a[0, -time.stride :].any()


def test_inverse_dynamics_count_only_where_the_whole_stencil_is_tracked() -> None:
    tracked = torch.ones(1, 12, dtype=torch.bool)
    tracked[0, 6] = False
    # A frame the clip does not have counts as tracked (the body is taken at rest at the
    # clip's ends); a gap does not.
    assert dynamics.stencil_rows(Time(30.0), tracked)[0].tolist() == [
        1,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        1,
        1,
        1,
        1,
    ]

    assert dynamics.stencil_rows(Time(60.0), tracked)[0].tolist() == [
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
        1,
        1,
        1,
    ]


def test_the_force_split_sends_a_change_of_size_and_a_turn_to_different_parts() -> None:
    time = Time(30.0)
    frames = torch.arange(8.0)

    # A force that grows along a fixed direction changes only its size.
    growing = torch.stack(
        (torch.zeros(8), torch.zeros(8), 100.0 + 10.0 * frames), dim=-1
    )[None, :, None]
    rate = dynamics.force_split(growing, time=time, order=1)
    assert (
        torch.allclose(rate[..., 0].norm(dim=-1), torch.tensor(10.0))
        and rate[..., 1].abs().max() < 1e-4
    )
    # A ramp has no acceleration.
    assert dynamics.force_split(growing, time=time, order=2).abs().max() < 1e-4

    # A force of constant size that turns changes only its direction.
    turning = 100.0 * torch.stack(
        (torch.cos(0.1 * frames), torch.sin(0.1 * frames), torch.zeros(8)), dim=-1
    )
    rate = dynamics.force_split(turning[None, :, None], time=time, order=1)
    assert rate[..., 0].abs().max() < 1e-3 and torch.allclose(
        rate[..., 1].norm(dim=-1), torch.tensor(200.0 * math.sin(0.05)), atol=1e-3
    )


def test_the_fixed_pose_form_equals_the_full_inverse_dynamics(
    human: bh.HumanModel,
) -> None:
    # The oracle is torques(), the inverse dynamics with the contact wrenches; balance()
    # is its affine split.
    generator = torch.Generator().manual_seed(0)
    time = Time(60.0)
    baked = body.bake(human, 0.5 * torch.randn(2, 10, generator=generator))
    identity = dynamics.under_gravity(baked, torch.tensor([0.1, -1.0, 0.2]))

    # Two bodies that drift and bend, under random contact forces.
    q = human.model.q_neutral.expand(2, 20, -1).clone()
    q[..., :3] += torch.linspace(0, 1, 20)[None, :, None] * torch.tensor(
        [0.3, 0.5, -0.2]
    )
    q[..., 7:] += 0.05 * torch.randn(2, 20, q.shape[-1] - 7, generator=generator)
    state = objective.posed(identity, q)
    forces = 100.0 * torch.randn(
        2, 20, len(human.contact_frames.names), 3, generator=generator
    )

    free, jacobians = dynamics.balance(state, time)
    velocity = motion.velocity(human.model, time)(state.q)
    acceleration = time.difference(velocity)
    full = dynamics.torques(state, velocity, acceleration, forces, time=time)
    assert full.abs().max() > 100.0  # the forces matter
    torch.testing.assert_close(
        free - torch.einsum("ptfdr,ptfd->ptr", jacobians, forces),
        full,
        atol=1e-3,
        rtol=1e-5,
    )


def test_the_body_weight_of_an_identity_without_mass_is_refused(
    human: bh.HumanModel,
) -> None:
    with pytest.raises(ValueError, match="has_mass"):
        dynamics.weight(human.bake(betas=torch.zeros(2, 1, 10), mass=False))
