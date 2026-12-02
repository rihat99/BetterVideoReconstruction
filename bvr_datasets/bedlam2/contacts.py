"""Ground contact for BEDLAM2 ground truth: the skin points on the floor.

BEDLAM2 is the easy case for contact detection, and it is worth saying why. The
motion is mocap, so it does not drift or float the way an estimated body does. The
floor is a plane the renderer itself stood everyone on, so it is known exactly rather
than fitted to a point cloud. And the scenes are flat ground, so there is no geometry
to reason about. Three measurements are enough:

* height: how far a contact frame sits above the stored floor plane. The band is
  wide (`[bedlam].enter_m`), and the reason is the shoes. BEDLAM2 lifts the whole
  body by the sole thickness and poses the naked mesh inside a flat shoe, so with the
  heel on the ground the toes ride 5-7 cm up, and a kneeling body's knees and palms
  sit 4-7 cm up, all visibly on the floor in the render.
* stillness: the contact frame's speed. It is BetterRobot's: the frame's Jacobian
  times the generalised velocity of the trajectory (`generalised_velocity`), averaged
  over a tenth of a second on whichever side of now is calmer (`calm_speed`). So a
  plant is still right up to its last frame, and mocap jitter does not flicker a
  label.
* facing: whether the skin at that point looks at the floor. Each contact frame
  carries its own outward surface normal. This is what keeps the wide height band
  honest. The ball of a vertical foot (toes tucked under, kneeling) sits 7-10 cm up
  and perfectly still, and only its normal, 60-75 degrees from straight down, says it
  is not resting on anything. `[bedlam].max_tilt_deg` is set just above the kneeling
  patella (45 degrees) and the sacrum (46 degrees), which are real contacts.

Height alone would label a foot swinging low through mid-stride. Stillness alone
would label a hand held motionless in the air. Facing alone would label the back of
every hand that passes near the ground. The readout is the contact detector's own
rules (`bvr.contacts.detector`) wired to a plane instead of a scene cloud: gate the
height by the speed and the facing, then run hysteresis with a minimum duration so a
label is an episode rather than a flicker.

All 35 contact frames are eligible. BEDLAM2's motion library is full of floor work
(yoga, sitting, lying) where the sacrum, back, head and sit bones are genuinely the
contact, so restricting the readout to feet and hands would be wrong here.

Two limits worth knowing before trusting a label:

* The facing gate is on the authored normal, not the posed skin. The frames were
  authored on the rest mesh, so a rounded part touches with whatever bit of it faces
  down. With the hand flat the thumb pad faces inward (61-69 degrees), so the thumb
  is nearly never labelled on a flat hand. Toes tucked under lose their pad (55-68
  degrees): the toe tip is the contact there, and no frame sits on it. Measured on
  the 200 viewer scenes against the posed mesh vertex under each frame (touching when
  within a centimetre of the plane), the gate costs 4.6 points of recall, almost all
  of it the thumb.
* The floor is one plane per sequence. A person on an unmodelled step is blind to the
  readout. `scene_contacts` reports the share of frames where the whole body is
  between the enter height and `[bedlam].suspect_m` as `plane_suspect`.
"""

from __future__ import annotations

import math
from pathlib import Path

import better_human as bh
import numpy as np
import torch
from better_robot import kinematics

from bvr import body
from bvr.contacts import detector

# The label schema of `contacts_<n>.npz`, which this file shares.
CONTACT_LABEL_SCHEMA = 2
CONTACT_LABEL_METHOD = "bedlam2-gt-floor-speed-v3"

POSE_CHUNK = 256


def generalised_velocity(model, q: torch.Tensor, *, fps: float) -> torch.Tensor:
    """Differentiate a configuration trajectory into tangent-space velocity.

    The velocity is the central difference of neighbouring frames on the BetterRobot
    manifold. At the first and last frame it is the neighbour's: a contact readout
    must not see the clip's edges as still.

    Args:
        model: The BetterRobot model of the trajectory.
        q: (N, nq) configurations.
        fps: Frames per second.

    Returns:
        (N, nv) velocity per second.
    """
    step = kinematics.difference(model, q[:-1], q[1:]) * fps  # (N - 1, nv)
    velocity = 0.5 * (step[:-1] + step[1:])  # (N - 2, nv)
    return torch.cat((velocity[:1], velocity, velocity[-1:]))


def calm_speed(speed: torch.Tensor, *, fps: float, window_s: float) -> torch.Tensor:
    """Average the speed over the calmer half-window either side of now.

    A window centred on t needs the whole window inside a contact and so erodes a foot
    plant by half a window at each end (a 0.4 s stance at 2 m/s got zero frames).
    Averaging forwards and backwards separately and taking the smaller means one side
    lies inside the contact right up to its last frame. Where the clip has no room for
    a half-window the other side decides alone.

    Args:
        speed: (N, F) speed of each contact frame.
        fps: Frames per second.
        window_s: The whole window in seconds.

    Returns:
        (N, F) calm speed, 0 where neither half-window fits.
    """
    reach = max(1, int(round(float(window_s) * float(fps) / 2.0)))
    n, device = speed.shape[0], speed.device
    here = torch.arange(n, device=device)
    step = torch.arange(1, reach + 1, device=device)
    infinity = torch.full((), float("inf"), device=device, dtype=speed.dtype)

    def average(index: torch.Tensor, usable: torch.Tensor) -> torch.Tensor:
        """Average the speed at the (N, reach) indices, inf where not usable."""
        return torch.where(
            usable[:, None], speed[index.clamp(0, n - 1)].mean(dim=1), infinity
        )

    ahead = average(here[:, None] + step, here + reach <= n - 1)
    behind = average(here[:, None] - step, here - reach >= 0)
    calm = torch.minimum(ahead, behind)
    return torch.where(torch.isfinite(calm), calm, torch.zeros_like(calm))


def frame_positions(
    identity: bh.Identity,
    q: torch.Tensor,
    *,
    up: torch.Tensor,
    centroid: torch.Tensor,
    fps: float,
    chunk: int = POSE_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pose one person's whole clip and measure everything the readout needs.

    Args:
        identity: One person's body (`bvr.body.bake` of one shape).
        q: (N, 211) world-frame trajectory.
        up: (3,) unit world up.
        centroid: (3,) any point on the floor plane.
        fps: Frames per second.
        chunk: Frames posed at once.

    Returns:
        frames: (N, F, 3) world positions of the contact frames.
        velocities: (N, F, 3) their world velocities.
        normals: (N, F, 3) the outward direction the skin faces at each of them.
        mesh_low: (N,) how far the body's lowest vertex sits above the floor. It
            comes free from the same forward pass and makes the support check
            independent of the labels: it says whether the body was touching at all,
            without consulting the 35 points the detector looks at.
    """
    names = identity.human.contact_frames.names
    qdot = generalised_velocity(identity.model, q, fps=fps)
    origins = q.new_zeros(len(names), 3)
    parts = []

    # Pose the clip in chunks: positions, Jacobian velocities, normals, lowest vertex.
    for start in range(0, len(q), chunk):
        with torch.no_grad():
            state = identity.forward(q[None, start : start + chunk])
            frames = body.contact_frames(state)[0]
            jacobians = kinematics.point_jacobian(
                state.model, state.kinematics, frames=names, points=origins
            )[0]

            # A frame's velocity is its point Jacobian times the trajectory velocity.
            parts.append(
                (
                    frames[..., :3],
                    (jacobians @ qdot[start : start + chunk, None, :, None])[..., 0],
                    body.frame_normals(frames),
                    ((state.vertices[0] - centroid) @ up).amin(-1),
                )
            )
    return tuple(torch.cat(part) for part in zip(*parts))


def contact_from_floor(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    normals: torch.Tensor,
    *,
    up: torch.Tensor,
    centroid: torch.Tensor,
    fps: float,
    window_s: float,
    still_mps: float,
    enter_m: float,
    exit_m: float,
    min_span_s: float,
    max_tilt_deg: float,
) -> dict[str, torch.Tensor]:
    """Label one person's contact frames against a known floor plane.

    The six knobs are the keys of `[bedlam]` in
    `bvr_datasets/bedlam2/configs/bedlam.toml`, which says what each one means and why
    it has its value.

    Args:
        positions: (N, F, 3) contact-frame world positions.
        velocities: (N, F, 3) their world linear velocities, m/s.
        normals: (N, F, 3) the outward unit normal at each of them.
        up: (3,) unit world up. BEDLAM2's is -y.
        centroid: (3,) any point on the floor plane.
        fps: Frames per second, for the speed window and the minimum span.

    Returns:
        A dict of the (N, F) bool `contact` and the three measurements behind it:
        `height` (N, F) in metres, `speed` (N, F) in m/s as the gate read it
        (`calm_speed`), and `tilt` (N, F) in degrees from straight down.
    """
    height = (positions - centroid) @ up  # (N, F) above the floor
    tilt = torch.rad2deg(torch.arccos((normals @ -up).clamp(-1.0, 1.0)))
    speed = calm_speed(velocities.norm(dim=-1), fps=fps, window_s=window_s)

    # A point that moves, or whose skin faces away from the floor, is not resting on it
    # however low it is. It looks infinitely far from the ground, so it can neither
    # start nor hold a span.
    resting = ((speed < 2.0 * still_mps) & (tilt <= max_tilt_deg)).cpu().numpy()
    gated = np.where(resting, height.cpu().numpy(), np.inf)
    contact = detector.min_span(
        detector.hysteresis(gated < enter_m, gated < exit_m),
        max(1, math.ceil(min_span_s * fps)),
    )

    return {
        "contact": torch.as_tensor(contact),
        "height": height,
        "speed": speed,
        "tilt": tilt,
    }


def scene_contacts(gt_dir: Path, *, human: bh.HumanModel, knobs: dict) -> dict:
    """Label every person in one BEDLAM2 scene.

    Args:
        gt_dir: The scene's `features/gt/<aa>/<bb>/<scene_id>` directory.
        human: The pipeline's body (`bvr.body.load`), on the device the scene is
            posed on.
        knobs: The `[bedlam]` table: the knobs of `contact_from_floor`, `touch_m`
            and `suspect_m`.

    Returns:
        The arrays `save_contacts` stores, keyed by npz field name.
    """
    device = human.spec.device
    knobs = dict(knobs)
    touch_m, suspect_m = knobs.pop("touch_m"), knobs.pop("suspect_m")

    # The scene's floor plane, frame rate and bodies.
    meta = np.load(gt_dir / "smplx.npz")
    grav = np.load(gt_dir / "gravity.npz")
    up = torch.as_tensor(np.asarray(grav["up_world"], np.float32), device=device)
    centroid = torch.as_tensor(
        np.asarray(grav["ground_centroid"], np.float32), device=device
    )
    fps = float(meta["fps"])
    q, betas = meta["q"], meta["betas"]
    people, frames = q.shape[:2]
    names = list(human.contact_frames.names)

    # The labels and the measurements behind them, per person, frame and contact frame.
    contact = np.zeros((people, frames, len(names)), bool)
    height = np.zeros((people, frames, len(names)), np.float32)
    speed = np.zeros((people, frames, len(names)), np.float32)
    tilt = np.zeros((people, frames, len(names)), np.float32)
    lowest = np.zeros((people, frames), np.float32)

    for person in range(people):
        identity = body.bake(
            human, torch.as_tensor(betas[person : person + 1], device=device)
        )
        positions, velocities, normals, mesh_low = frame_positions(
            identity,
            torch.as_tensor(q[person], device=device),
            up=up,
            centroid=centroid,
            fps=fps,
        )

        out = contact_from_floor(
            positions, velocities, normals, up=up, centroid=centroid, fps=fps, **knobs
        )
        contact[person] = out["contact"].cpu().numpy()
        height[person] = out["height"].cpu().numpy()
        speed[person] = out["speed"].cpu().numpy()
        tilt[person] = out["tilt"].cpu().numpy()
        lowest[person] = mesh_low.cpu().numpy()

    return {
        "contact_label_schema": np.int32(CONTACT_LABEL_SCHEMA),
        "contact_label_method": np.str_(CONTACT_LABEL_METHOD),
        "frame_contact": contact,
        "frame_height_m": height,
        "frame_speed_mps": speed,
        "frame_tilt_deg": tilt,
        "mesh_low_m": lowest,
        "touching": lowest <= touch_m,
        # Frames the readout is blind to: above the enter threshold, below airborne.
        "plane_suspect": float(
            np.mean((lowest > knobs["enter_m"]) & (lowest <= suspect_m))
        ),
        "contact_frame_names": np.array(names),
        "frame_parent_joint": np.array(
            human.contact_frames.parent_joints, dtype=np.int64
        ),
        "frame_vertex": np.array(human.contact_frames.vertex_ids, dtype=np.int64),
        "object_ids": np.asarray(meta["object_ids"], np.int32),
        "num_people": np.int32(people),
        "num_frames": np.int32(frames),
        "fps": np.float32(fps),
        **{name: np.float32(value) for name, value in knobs.items()},
        "touch_m": np.float32(touch_m),
        "suspect_m": np.float32(suspect_m),
    }


def save_contacts(path: Path, fields: dict) -> None:
    """Write `gt/contacts.npz` in the label schema the viewer already reads.

    Args:
        path: The file to write.
        fields: The arrays of `scene_contacts`, keyed by npz field name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **fields)
