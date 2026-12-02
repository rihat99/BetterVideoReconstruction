"""A clip as viewer layers, each under the sidebar tag that switches it.

The layers are BetterRobot's and BetterHuman's. `scene_layers` draws what every body
source shares: the scene and human depth points (read when first shown), the camera's
frustum on its path, gravity and the fitted floor. `body_layers` draws the people of
one source:

- the exact posed mesh (BetterHuman's `mesh_layer`);
- the skeleton, a `RobotVisual` without a skin: the joint tree and its spheres, of one
  size and smaller on the fingers. On a dynamics body the torque colours them, or they
  are orange and sized by it;
- the contact frames, red in contact and green free, with their normals and a link to
  the joint each hangs on;
- the contact forces, per joint or per contact frame;
- on a dynamics body, the root's residual force and torque.

Each comes as `(tag, layer, tracked)`, where `tracked` (T,) marks the frames a person
is drawn on. A skinned mesh is not used: viser 1.1.1 turns the page white when one is
removed with a browser open, and the app removes bodies on every switch of clip or
source.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import better_human as bh
import numpy as np
import torch
from better_robot.lie import se3, so3
from better_robot.viewer import (
    MINIMAL,
    ArrowsLayer,
    CameraLayer,
    GroundLayer,
    Layer,
    LinesLayer,
    PointsLayer,
    RobotVisual,
    SkeletonRecipe,
    SpheresLayer,
    Theme,
)

from bvr import body

from .clip import Bodies, ClipData

# The tags of the body layers, which a switch of source replaces, and the tags hidden
# until switched on.
BODY_TAGS = ("body", "skeleton", "contact_frames", "forces", "root_wrench")
HIDDEN = ("human_points", "contact_frames")

# How the contact forces are drawn: summed at the joint their contact frames hang on,
# or one per contact frame.
FORCE_DISPLAYS = ("per joint", "per contact frame")

# The people's colours in order: light blue, salmon, green, lilac and gold.
HUES = tuple(
    (red / 255, green / 255, blue / 255)
    for red, green, blue in (
        (166, 189, 219),
        (242, 153, 102),
        (153, 217, 140),
        (204, 166, 224),
        (242, 217, 115),
    )
)
ACCENT = (31 / 255, 58 / 255, 104 / 255)  # the sidebar's navy (#1f3a68)
# See-through, so the skeleton and the contact frames show.
BODY_OPACITY = 0.7
# Metres per newton and per newton-metre.
FORCE_SCALE, TORQUE_SCALE = 1.5e-3, 4.8e-3
FRAME_RADIUS, NORMAL_LENGTH = 0.012, 0.06
# A contact frame's link to its joint: thin, yet no hairline.
LINK_RADIUS, LINK = 0.0036, (0.59, 0.75, 0.63)
# A joint whose name holds one of these is a finger joint.
FINGERS = ("index", "middle", "pinky", "ring", "thumb")

CONTACT, FREE, UNLABELLED = (0.92, 0.18, 0.18), (0.24, 0.78, 0.35), (0.55, 0.58, 0.62)
FORCE, ROOT_FORCE, ROOT_TORQUE = (
    (0.92, 0.18, 0.18),
    (0.24, 0.86, 0.35),
    (0.86, 0.24, 0.86),
)
CAMERA, PATH, DOWN, FALLBACK_DOWN = (
    (0.92, 0.16, 0.16),
    (1.0, 0.55, 0.0),
    (0.92, 0.16, 0.16),
    (0.96, 0.67, 0.16),
)
# The floor's cell lines, section lines and fill.
FLOOR = ((0.43, 0.43, 0.43), (0.27, 0.27, 0.27), (0.59, 0.59, 0.59))
FLOOR_FILL = 0.25  # the floor's grey fill, see-through
FORCE_ARROW = {"shaft_radius": 0.012, "head_radius": 0.028, "head_length": 0.05}

Placed = tuple[str, Layer, np.ndarray | None]


def scene_layers(
    data: ClipData,
    *,
    point_size: float,
    point_size_spacings: float,
    human_point_size: float,
    camera_scale: float,
) -> list[Placed]:
    """Build the layers of a clip that every body source shares.

    Args:
        data: The clip.
        point_size: Radius of the scene's points where the clip records no sample
            spacing.
        point_size_spacings: Radius of the scene's points in sample spacings, so a
            surface reads closed at any spacing.
        human_point_size: Radius of the human depth points.
        camera_scale: Size of the camera frustum and of the gravity arrow.

    Returns:
        The scene, human point, camera, gravity and floor layers that the clip holds,
        as (tag, layer, tracked).
    """
    poses = camera_poses(data.extrinsics)
    placed: list[Placed] = []

    if data.scene is not None:
        size = (
            point_size if data.spacing is None else point_size_spacings * data.spacing
        )
        placed.append(
            (
                "scene",
                PointsLayer(
                    "points",
                    data.scene[0],
                    colors=data.scene[1] / 255.0,
                    point_size=size,
                ),
                None,
            )
        )
    if data.human is not None:
        placed.append(
            (
                "human_points",
                HumanPoints(data.human, len(poses), point_size=human_point_size),
                None,
            )
        )

    intrinsics = np.median(data.intrinsics, axis=0)
    # The frustum is cut where its volume is 4 camera_scale^3, as viser sizes one, at
    # any field of view. halves holds the tan of the half fields of view, x and y.
    halves = np.asarray(data.size) / (2.0 * intrinsics[[0, 1], [0, 1]])
    placed += [
        (
            "cameras",
            CameraLayer(
                "camera",
                poses,
                intrinsics=intrinsics,
                size=data.size,
                scale=camera_scale / float(np.cbrt(halves.prod() / 3.0)),
                color=CAMERA,
            ),
            None,
        ),
        (
            "cameras",
            LinesLayer(
                "path", np.stack([poses[:-1, :3], poses[1:, :3]], axis=1), colors=PATH
            ),
            None,
        ),
    ]

    if data.gravity is not None:
        down = ArrowsLayer(
            "down",
            poses[:, :3].mean(axis=0)[None],
            vectors=data.gravity[None] * 5.0 * camera_scale,
            colors=FALLBACK_DOWN if data.gravity_source == "fallback_down" else DOWN,
            shaft_radius=0.12 * camera_scale,
            head_radius=0.25 * camera_scale,
            head_length=0.4 * camera_scale,
        )
        placed.append(("gravity", down, None))

    if data.ground is not None:
        centroid, normal, extent = data.ground
        # Ten times the floor's extent in the scene, in half-metre cells, coarser past
        # 80 cells and finer below 8.
        size = 10.0 * extent
        cell = min(max(0.5, size / 80.0), size / 8.0)
        floor = GroundLayer(
            "floor",
            size=size,
            cell_size=cell,
            section_size=5.0 * cell,
            origin=centroid,
            normal=normal,
            fill=FLOOR_FILL,
            cell_color=FLOOR[0],
            section_color=FLOOR[1],
            fill_color=FLOOR[2],
        )
        placed.append(("ground_plane", floor, None))
    return placed


def body_layers(
    bodies: Bodies,
    human: bh.HumanModel,
    theme: Theme,
    *,
    opacity: float,
    joint_radius: float,
    finger_joint_radius: float,
    torque_size: bool,
    torque_shrink: float,
    torque_growth: float,
    force_display: str,
) -> list[Placed]:
    """Build the layers of the people of one body source.

    Each person is drawn in the theme's hue for them. The skeleton's joints are spheres.
    With `torque_size`, a dynamics body's torque sizes them instead of colouring them,
    from `torque_shrink` times their radius at no torque to `torque_growth` times it at
    the clip's 95th percentile. The bones keep their thickness.

    Args:
        bodies: The people of the source.
        human: The body model.
        theme: The viewer's theme: each person's hue and the torque ramp.
        opacity: Opacity of the meshes.
        joint_radius: Radius of the skeleton's joint spheres.
        finger_joint_radius: Radius of the joint spheres on the fingers.
        torque_size: Whether torque sizes the joint spheres instead of colouring them.
        torque_shrink: Sphere radius at no torque, as a multiple of the sphere's own
            radius.
        torque_growth: Sphere radius at the clip's 95th percentile of torque, as a
            multiple of the sphere's own radius.
        force_display: How the contact forces are drawn, one of `FORCE_DISPLAYS`.

    Returns:
        The body, skeleton, contact frame, force and root wrench layers of each person
        with a tracked frame, as (tag, layer, tracked).
    """
    placed: list[Placed] = []
    radii = {
        name: finger_joint_radius
        if any(finger in name for finger in FINGERS)
        else joint_radius
        for name in human.model.joint_names[1:]
    }

    # A joint with a torque is drawn in the top colour of the torque ramp, orange:
    # torque as colour paints over it, torque as size keeps it, and it stands out of
    # the person's hue.
    torqued = (
        {}
        if bodies.torques is None
        else dict.fromkeys(human.model.joint_names[2:], theme.ramp[1])
    )
    growth = (torque_shrink, torque_growth)
    medium = SkeletonRecipe(
        joint_radius=radii, bodies=False, color=torqued, growth=growth
    )
    minimal = replace(MINIMAL, bodies=False, color=torqued, growth=growth)

    # The joint each contact frame hangs on, in joint_poses, which leaves out the
    # universe (joint 0 of the model).
    hung = [
        human.model.frame_parent_joint_ids[frame] - 1
        for frame in human.contact_frames.frame_ids
    ]
    forces, per_joint = bodies.forces, force_display == FORCE_DISPLAYS[0]
    if forces is not None and per_joint:
        # Per joint: each frame's force summed at the joint it hangs on, a finger's at
        # its wrist, so a gripping hand gets one arrow.
        summed_at = []
        for joint in hung:
            while any(finger in human.spec.joint_names[joint] for finger in FINGERS):
                joint = human.spec.parents[joint]
            summed_at.append(joint)
        forces = np.zeros(
            (*bodies.forces.shape[:2], len(human.spec.joint_names), 3), np.float32
        )
        np.add.at(forces, (slice(None), slice(None), summed_at), bodies.forces)

    # (P, T, 51) torque magnitude of each joint past the root; the clip's 95th
    # percentile over tracked frames tops the torque scale.
    torques = (
        None
        if bodies.torques is None
        else np.linalg.norm(
            bodies.torques[..., 6:].reshape(*bodies.torques.shape[:2], -1, 3), axis=-1
        )
    )
    drawn = None if torques is None else torques[bodies.tracked]
    top = (
        1.0
        if drawn is None or np.isnan(drawn).all()
        else float(np.nanpercentile(drawn, 95)) or 1.0
    )

    for person, object_id in enumerate(bodies.object_ids):
        tracked, q, hue, name = (
            bodies.tracked[person],
            bodies.q[person],
            theme.hue(person),
            f"person_{object_id}",
        )
        if not tracked.any():
            continue

        identity = human.bake(betas=torch.as_tensor(bodies.betas[person]))
        with torch.no_grad():
            state = identity.forward(torch.as_tensor(q))
            frames = body.contact_frames(state)
            normals = body.frame_normals(frames).numpy()
            joints = state.joint_poses[..., :3].numpy()
        positions = frames[..., :3].numpy()
        anchors = joints[:, hung]

        # The universe and the free root keep the skeleton's colour (NaN); the root's
        # wrench is drawn as arrows.
        values = (
            None
            if torques is None
            else np.pad(torques[person], ((0, 0), (2, 0)), constant_values=np.nan)
        )
        colors = (
            UNLABELLED
            if bodies.contact is None
            else np.where(bodies.contact[person][..., None], CONTACT, FREE)
        )

        placed += [
            (
                "body",
                bh.viz.mesh_layer(state, name=name, color=hue, opacity=opacity),
                tracked,
            ),
            (
                "skeleton",
                RobotVisual(
                    identity.model,
                    q,
                    name=name,
                    style="medium",
                    medium=medium,
                    minimal=minimal,
                    hue=hue,
                    joint_values=values,
                    value_range=(0.0, top),
                    values_as="size" if torque_size else "color",
                ),
                tracked,
            ),
            (
                "contact_frames",
                SpheresLayer(
                    name,
                    positions,
                    radii=np.full(positions.shape[1], FRAME_RADIUS),
                    colors=colors,
                    opacity=1.0,
                ),
                tracked,
            ),
            (
                "contact_frames",
                ArrowsLayer(
                    f"{name}_normals",
                    positions,
                    vectors=normals * NORMAL_LENGTH,
                    colors=colors,
                    shaft_radius=0.003,
                    head_radius=0.007,
                    head_length=0.018,
                ),
                tracked,
            ),
            (
                "contact_frames",
                ArrowsLayer(
                    f"{name}_links",
                    anchors,
                    vectors=positions - anchors,
                    colors=LINK,
                    shaft_radius=LINK_RADIUS,
                    head_radius=LINK_RADIUS,
                    head_length=0.0,
                ),
                tracked,
            ),
        ]

        if forces is not None:
            placed.append(
                (
                    "forces",
                    ArrowsLayer(
                        name,
                        joints if per_joint else positions,
                        vectors=forces[person],
                        scale=FORCE_SCALE,
                        colors=FORCE,
                        **FORCE_ARROW,
                    ),
                    tracked,
                )
            )

        if bodies.torques is not None:
            # The root's residual force and torque, stored in the root's frame: a
            # consistent solve makes them short.
            wrench = so3.act(
                torch.as_tensor(q[:, None, 3:7]),
                torch.as_tensor(bodies.torques[person, :, :6].reshape(-1, 2, 3)),
            ).numpy() * [[FORCE_SCALE], [TORQUE_SCALE]]
            placed.append(
                (
                    "root_wrench",
                    ArrowsLayer(
                        name,
                        q[:, None, :3].repeat(2, axis=1),
                        vectors=wrench,
                        colors=[ROOT_FORCE, ROOT_TORQUE],
                        **FORCE_ARROW,
                    ),
                    tracked,
                )
            )
    return placed


def camera_poses(extrinsics: np.ndarray) -> np.ndarray:
    """Invert world-to-camera matrices into camera-to-world poses.

    Args:
        extrinsics: (T, 4, 4) world-to-camera matrices.

    Returns:
        (T, 7) camera-to-world poses [tx, ty, tz, qx, qy, qz, qw].
    """
    return se3.inverse(
        se3.from_matrix(torch.as_tensor(extrinsics, dtype=torch.float64))
    ).numpy()


class HumanPoints(Layer):
    """The human depth points, one cloud per frame, read when first shown.

    `read()` returns the points (N_t, 3) and colours (N_t, 3) uint8 of each frame the
    first time the layer is shown. Their file is large (310 MB on boulder_1) and the
    layer starts hidden, so a switch of clip does not read it.

    Args:
        read: Reads the points and colours of every frame.
        frames: Number of frames.
        point_size: Radius of the points.
    """

    def __init__(
        self,
        read: Callable[[], tuple[list[np.ndarray], list[np.ndarray]]],
        frames: int,
        *,
        point_size: float,
    ) -> None:
        super().__init__("points", frames)
        self.read, self.point_size = read, point_size
        self.cloud: PointsLayer | None = None
        self._root: tuple[Any, str] | None = None

    def build(self, scene: Any, root: str) -> None:
        """Keep where to build the cloud when it is first shown.

        Args:
            scene: The viewer's scene.
            root: The scene path to build under.
        """
        self._root = scene, root

    def set_step(self, step: int) -> None:
        """Show the cloud of a step, reading the points on the first visible call.

        Args:
            step: The frame to show.
        """
        if not self.visible:
            return

        if self.cloud is None:
            points, colors = self.read()
            self.cloud = PointsLayer(
                "points",
                points,
                colors=[rgb / 255.0 for rgb in colors],
                point_size=self.point_size,
            )
            self.cloud.build(*self._root)
        self.cloud.set_step(step)

    def set_visible(self, visible: bool) -> None:
        """Show or hide the layer and its cloud.

        Args:
            visible: True to show.
        """
        super().set_visible(visible)
        if self.cloud is not None:
            self.cloud.set_visible(visible)

    def dispose(self) -> None:
        """Dispose of the cloud, then of the layer."""
        if self.cloud is not None:
            self.cloud.dispose()
        super().dispose()
