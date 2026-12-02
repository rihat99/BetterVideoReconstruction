"""The frame-rate rule of every derivative.

A derivative steps over about 1/30 s and is priced per 1/30 s.
"""

from __future__ import annotations

import better_human as bh
import pytest
import torch

from bvr import body, config
from bvr.terms import motion, objective
from bvr.terms.motion import Time


@pytest.mark.parametrize(
    ("fps", "stride"),
    [(24, 1), (25, 1), (29.97, 1), (30, 1), (60, 2), (100, 3), (120, 4)],
)
def test_the_stride_is_the_whole_number_of_frames_nearest_to_a_thirtieth_of_a_second(
    fps: float, stride: int
) -> None:
    assert Time(fps).stride == stride


def test_at_30_fps_a_difference_is_the_plain_difference_of_neighbouring_frames() -> (
    None
):
    generator = torch.Generator().manual_seed(0)
    values = torch.randn(2, 9, 3, generator=generator)
    assert torch.equal(Time(30.0).difference(values), values[:, 1:] - values[:, :-1])


def test_a_motion_reads_the_same_at_every_frame_rate() -> None:
    # A point moving at 0.6 m/s moves 0.02 m per thirtieth of a second, however often it
    # is filmed.
    for fps in (24.0, 25.0, 30.0, 60.0, 120.0):
        position = 0.6 * torch.arange(40)[None, :, None] / fps
        assert torch.allclose(
            Time(fps).difference(position), torch.tensor(0.02), atol=1e-6
        )


def test_a_row_counts_only_if_every_frame_from_its_first_to_its_last_is_tracked() -> (
    None
):
    tracked = torch.ones(1, 12, dtype=torch.bool)
    tracked[0, 5] = False
    # Stride 2: a second derivative reads t, t + 2, t + 4 and spans the frames between.
    time = Time(60.0)
    rows = time.rows(tracked, 2)
    assert rows.shape == (1, 8)
    assert rows[0].tolist() == [True, False, False, False, False, False, True, True]


@pytest.mark.parametrize("fps", [24.0, 25.0, 30.0])
def test_the_neighbour_term_is_zero_where_the_stride_is_one_frame(fps: float) -> None:
    generator = torch.Generator().manual_seed(0)
    pose = torch.randn(2, 9, 7, generator=generator)
    loss = motion.neighbour(
        None, Time(fps), torch.ones(2, 9, dtype=torch.bool), slice(0, 6)
    )(pose)
    assert loss.tolist() == [0.0, 0.0]


def test_a_clip_shorter_than_the_snap_stencil_is_refused_by_name(
    human: bh.HumanModel,
) -> None:
    def build(frames: int) -> None:
        settings = config.load()

        objective.kinematics_problem(
            body.bake(human, torch.zeros(1, 10)),
            human.model.q_neutral.expand(1, frames, -1).clone(),
            keypoints=torch.zeros(1, frames, 308, 2),
            scores=torch.zeros(1, frames, 308),
            tracked=torch.ones(1, frames, dtype=torch.bool),
            cameras=(
                torch.eye(4).expand(frames, 4, 4),
                torch.eye(3).expand(frames, 3, 3),
            ),
            time=Time(30.0),
            attraction=settings["auto_contact"],
            config=settings,
        )

    # The snap reads frames t to t + 4 at 30 fps.
    build(5)
    with pytest.raises(ValueError, match="has 4 frames; a fit needs at least 5"):
        build(4)
