"""The frame-rate rule, the differences it gives, and the smoothness terms.

Every time derivative of the pipeline steps over a stride of h = round(fps / 30)
frames, so a derivative always spans about one thirtieth of a second, whatever the
clip's rate. A difference is reported per reference step tau0 = 1/30 s: the change over
one stride times tau0 / tau, where tau = h / fps is the stride's time. A weight
therefore prices "change per thirtieth of a second", a fixed physical unit, and at
30 fps a difference is the plain difference of neighbouring frames. A row of a
derivative counts only if every frame from its first to its last is tracked.

Tensors carry people first and time second, (P, T, ...). Every term returns one loss
per person, (P,): a mean over that person's counted rows.

One more term exists because of the stride: `neighbour` holds the frames between the
strides together.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import better_human as bh
import torch
from better_robot import Model, kinematics

from bvr.terms import Term

# The frame rate the weights are tuned at (frames per second); 1 / REFERENCE_RATE is
# tau0.
REFERENCE_RATE = 30.0


@dataclass(frozen=True)
class Time:
    """Time axis of a clip.

    Attributes:
        fps: Frames per second of the clip.
    """

    fps: float

    @property
    def stride(self) -> int:
        """Frames a derivative steps over, h: the whole number nearest to tau0."""
        return max(1, round(self.fps / REFERENCE_RATE))

    @property
    def step(self) -> float:
        """Seconds of one stride, tau."""
        return self.stride / self.fps

    @property
    def rate(self) -> float:
        """Factor tau0 / tau that turns a change over one stride into one per tau0."""
        return self.fps / (REFERENCE_RATE * self.stride)

    def difference(self, values: torch.Tensor) -> torch.Tensor:
        """Return the change per reference step: frame t + h less frame t.

        Args:
            values: (P, T, ...) value of each frame.

        Returns:
            (P, T - h, ...) change per reference step.
        """
        return (values[:, self.stride :] - values[:, : -self.stride]) * self.rate

    def rows(self, tracked: torch.Tensor, order: int) -> torch.Tensor:
        """Return the rows of a derivative of the given order that count.

        Row t reads frames t to t + order h and counts if tracked holds on every one of
        them, the frames between the strides included.

        Args:
            tracked: (P, T, ...) whether each frame is tracked.
            order: Order of the derivative.

        Returns:
            (P, T - order h, ...) bool, whether each row counts.
        """
        return tracked.unfold(1, order * self.stride + 1, 1).all(dim=-1)


def velocity(model: Model, time: Time) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build the cached value: the tangent step of the pose per reference step.

    Row t is difference(pose[t], pose[t + h]): the root's twist in its own frame
    (linear, angular), then three rotation coordinates per joint. `Time.difference` of
    it is the acceleration, and so on.

    Args:
        model: The body's kinematic model.
        time: Time axis of the clip.

    Returns:
        The value, a function of the pose (P, T, nq) that returns (P, T - h, nv).
    """

    def value(pose: torch.Tensor) -> torch.Tensor:
        return (
            kinematics.difference(
                model, pose[:, : -time.stride], pose[:, time.stride :]
            )
            * time.rate
        )

    return value


def mean_square(rows: torch.Tensor, columns: slice) -> Term:
    """Build a term: the mean square of some columns of a derivative.

    Args:
        rows: (P, R) the rows of the derivative that count.
        columns: Columns of the derivative to square.

    Returns:
        The term, a function of the derivative (P, R, C) that returns (P,).
    """

    def loss(derivative: torch.Tensor) -> torch.Tensor:
        return _mean(derivative[..., columns].square(), rows)

    return loss


def neighbour(model: Model, time: Time, tracked: torch.Tensor, columns: slice) -> Term:
    """Build a term: the squared acceleration between neighbouring frames.

    The strided derivatives tie frame t to t + h and never to t + 1, so a clip filmed
    at 60 fps or more is h trajectories that share only their evidence, and they drift
    apart: the root zig-zags by millimetres between neighbours. This term is the mean
    square of columns of the second difference of the pose over neighbouring frames, in
    the rule's unit (times (fps / 30)^2). A real acceleration reads here as it does in
    the strided term, so a weight well below that term's leaves the motion alone at
    every frame rate, while a zig-zag of z reads as 4 z (fps / 30)^2 and is damped.

    At a stride of one frame the acceleration term is this term already, so the term
    is zero there.

    Args:
        model: The body's kinematic model.
        time: Time axis of the clip.
        tracked: (P, T) whether each frame is tracked.
        columns: Columns of the tangent step to square.

    Returns:
        The term, a function of the pose (P, T, nq) that returns (P,).
    """
    if time.stride == 1:
        return lambda pose: pose.new_zeros(len(pose))

    # A row reads three neighbouring frames. The rate turns a second difference over
    # one frame into one per reference step.
    rows = tracked.unfold(1, 3, 1).all(dim=-1)
    rate = (time.fps / REFERENCE_RATE) ** 2

    def loss(pose: torch.Tensor) -> torch.Tensor:
        step = kinematics.difference(model, pose[:, :-1], pose[:, 1:])[..., columns]
        return _mean((rate * (step[:, 1:] - step[:, :-1])).square(), rows)

    return loss


def radial_velocity(time: Time, centers: torch.Tensor, tracked: torch.Tensor) -> Term:
    """Build a term: the squared speed of the joints along their viewing rays.

    The term is the mean of that square, in m per reference step, squared. Depth along
    the ray is what one camera sees worst, so that is where a trajectory jitters. The
    ray, from the camera centre to the joint, is held constant: the term slows motion
    along it and never turns it.

    Args:
        time: Time axis of the clip.
        centers: (T, 3) camera centre of each frame.
        tracked: (P, T) whether each frame is tracked.

    Returns:
        The term, a function of the posed body that returns (P,).
    """
    rows = time.rows(tracked, 1)

    def loss(body: bh.HumanState) -> torch.Tensor:
        joints = body.joint_translations
        ray = torch.nn.functional.normalize(
            joints[:, : -time.stride] - centers[: -time.stride, None], dim=-1
        ).detach()
        return _mean(((time.difference(joints) * ray).sum(dim=-1)).square(), rows)

    return loss


def contact_velocity(time: Time, *, angular_weight: float) -> Term:
    """Build a term: a contact frame that stays labelled stays put.

    The unit is m^2 per reference step squared. The cost of a row is
    |step|^2 + angular_weight (1 - <r, r'>^2) (tau0 / tau)^2, where r and r' are the
    frame's orientation at the two ends of a stride, so the second part is the squared
    sine of half the turn. A row counts where the label holds on every frame it reads.

    Args:
        time: Time axis of the clip.
        angular_weight: Weight of the turn against the step.

    Returns:
        The term, a function of the contact-frame poses frames (P, T, F, 7) and of
        labels (P, T, F), which say where a frame touches, that returns (P,).
    """
    stride = time.stride

    def loss(frames: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        held = time.rows(labels, 1)
        moved = time.difference(frames[..., :3]).square().sum(dim=-1)
        turned = (
            1.0
            - (frames[:, stride:, :, 3:] * frames[:, :-stride, :, 3:])
            .sum(dim=-1)
            .square()
        )
        cost = moved + angular_weight * time.rate**2 * turned

        # The mean over each person's held rows and frames.
        return (cost * held).sum(dim=(1, 2)) / held.sum(dim=(1, 2)).clamp_min(1)

    return loss


def _mean(values: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Average values per person over the rows that count, 0 where none does.

    values (P, R, C) and rows (P, R) give the mean (P,).
    """
    return (values * rows[..., None]).sum(dim=(1, 2)) / (
        rows.sum(dim=1) * values.shape[-1]
    ).clamp_min(1)
