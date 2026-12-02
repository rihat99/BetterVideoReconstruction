"""What the fitting steps share: a clip's evidence and its solver phases.

`kinematics_1`, `kinematics_2` and `kindyn_1` fit the same people to the same files
of a clip: its cameras, its static scene and its Sapiens keypoints. `Evidence` reads
them once on the device, names the people a step can fit and builds their problem
(`bvr.terms.objective.kinematics_problem`). `adam` and `lbfgs` are the two kinds of
phase a step runs; each logs every person's loss and terms as it goes.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import better_human as bh
import numpy as np
import torch
from better_robot import optim

from bvr import body, camera, files, paths
from bvr.geometry.normals import load_scene_cloud
from bvr.terms import motion, objective, scene, visual

log = logging.getLogger(__name__)


class Evidence:
    """What a clip's files say about the people a step can fit, on the device.

    Args:
        clip: The clip.
        human: The body model, whose device the evidence goes to.
        config: The step's config tables.
        start: The arrays of the start file, with `valid_mask` and `object_ids`.

    Attributes:
        human: The body model.
        tensor: Turns an array into a tensor on the model's device.
        cameras: The clip's `(extrinsics (T, 4, 4), intrinsics (T, 3, 3))`.
        time: The clip's `motion.Time`.
        image_size: (2,) the frame's width and height in pixels.
        scene: The clip's static cloud.
        keypoints: The arrays of the Sapiens keypoint file.
        people: Rows of the start file with a tracked frame and Sapiens keypoints.
        object_ids: (P,) object id of each of those people.
        tracked: (P, T) bool, their tracked frames.
    """

    def __init__(
        self,
        clip: paths.Clip,
        human: bh.HumanModel,
        config: dict,
        start: dict[str, np.ndarray],
    ) -> None:
        self.clip, self.human, self.config, device = (
            clip,
            human,
            config,
            human.spec.device,
        )
        self.tensor = lambda array: torch.as_tensor(array, device=device)

        # The clip's cameras and static scene.
        transform = files.load_npz(clip.find(paths.TRANSFORM), "bvr-transform")
        self.cameras = (
            self.tensor(transform["extrinsics"]),
            self.tensor(transform["intrinsics_px_orig"]),
        )
        self.time = motion.Time(float(transform["fps"]))
        self.image_size = self.tensor(
            [int(transform["image_width"]), int(transform["image_height"])]
        )

        self.scene = scene.Scene(
            *load_scene_cloud(
                files.load_npz(clip.find(paths.SCENE), "bvr-scene"),
                conf_drop_q=config["penetration"]["conf_drop_q"],
                device=device,
            )
        )

        # The people with a tracked frame and Sapiens keypoints.
        self.keypoints = files.load_npz(clip.find(paths.SAPIENS_POSE), "bvr-keypoints")
        tracked = start["valid_mask"].astype(bool)
        self.people = np.flatnonzero(
            tracked.any(axis=1)
            & np.isin(start["object_ids"], self.keypoints["object_ids"])
        )
        self.object_ids, self.tracked = (
            start["object_ids"][self.people],
            self.tensor(tracked[self.people]),
        )

    def depth_points(
        self, identity: bh.Identity, start: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample each person's depth points for the chamfer around a start.

        Args:
            identity: The people's bodies.
            start: (P, T, 211) start trajectory.

        Returns:
            `(points, mask)`: (P, T, M, 3) depth points and the (P, T, M) mask of the
            real ones.
        """
        points = files.load_npz(self.clip.find(paths.HUMAN), "bvr-human-points")
        pixels = camera.project(
            objective.posed(identity, start).joint_translations, *self.cameras
        )
        sampling = {
            key: self.config["chamfer"][key]
            for key in ("conf_drop_q", "max_points", "limb_quota")
        }

        clouds = []
        for person, start_pixels, seen in zip(
            self.object_ids, pixels, self.tracked.cpu().numpy()
        ):
            own = points["obj_id"] == person
            clouds.append(
                visual.human_points(
                    self.human,
                    points["points"][own],
                    points["confidence"][own],
                    points["frame_id"][own],
                    start_pixels,
                    seen,
                    self.cameras,
                    **sampling,
                )
            )

        return tuple(self.tensor(np.stack(part)) for part in zip(*clouds))

    def problem(
        self, identity: bh.Identity, start: torch.Tensor, attraction: dict, **more
    ) -> optim.Problem:
        """Build the kinematic problem of the people.

        Args:
            identity: The people's bodies.
            start: (P, T, 211) start trajectory.
            attraction: The band of the attraction term, `[auto_contact]` or
                `[contact_attraction]`.
            **more: `cloud=` or `variables=` of
                `bvr.terms.objective.kinematics_problem`.

        Returns:
            The problem, not yet solved.
        """
        rows = [
            list(self.keypoints["object_ids"]).index(person)
            for person in self.object_ids
        ]

        return objective.kinematics_problem(
            identity,
            start,
            keypoints=self.tensor(self.keypoints["keypoints"][rows]),
            scores=self.tensor(self.keypoints["keypoint_scores"][rows]),
            tracked=self.tracked,
            cameras=self.cameras,
            time=self.time,
            attraction=attraction,
            config=self.config,
            **more,
        )

    def scene_refresh(self, identity: bh.Identity, labels: torch.Tensor | None = None):
        """Return a phase's `on_start` on this clip's scene and cameras.

        Args:
            identity: The people's bodies.
            labels: (P, T, F) contact labels, or None; see `scene_refresh`.
        """
        return scene_refresh(
            identity,
            self.scene,
            self.tracked,
            self.cameras,
            self.image_size,
            self.config,
            labels,
        )

    def header(self, start: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Return the arrays every body file of the clip carries beside the bodies.

        Args:
            start: The arrays of the start file.
        """
        width, height = self.image_size.tolist()
        return {
            "object_ids": start["object_ids"],
            "valid_mask": start["valid_mask"],
            "fps": np.float32(self.time.fps),
            "video_width": np.int32(width),
            "video_height": np.int32(height),
        }


def scene_refresh(
    identity: bh.Identity,
    cloud: scene.Scene,
    tracked: torch.Tensor,
    cameras: camera.Cameras,
    image_size: torch.Tensor,
    config: dict,
    labels: torch.Tensor | None = None,
):
    """Return a phase's `on_start` that sets the scene candidates and patches.

    The candidates are taken around the standing body, and the patches only when
    `labels` are given.

    Args:
        identity: The people's bodies.
        cloud: The clip's static scene.
        tracked: (P, T) bool, the people's tracked frames.
        cameras: The clip's cameras.
        image_size: (2,) the frame's width and height in pixels.
        config: The step's config tables.
        labels: (P, T, F) contact labels whose patches on `cloud` the `cameras` see.
    """
    prune = {
        key: config["penetration"][key] for key in ("prune_margin_m", "max_candidates")
    }
    patch = {
        key: config["contact_acquisition"][key]
        for key in ("radius_px", "patch_k", "conf_thresh")
    }

    def on_start(
        problem: optim.Problem, x: dict[str, torch.Tensor]
    ) -> tuple[dict, dict]:
        state = objective.posed(identity, x["q"])
        data = {
            "scene": scene.candidates(cloud, objective.reach(state), tracked, **prune)
        }

        if labels is not None:
            data["patches"] = scene.patches(
                cloud, body.contact_frames(state), labels, cameras, image_size, **patch
            )
            log.info(
                "contact patches: %d of %d labelled contacts resolved",
                len(data["patches"].person),
                int(labels.sum()),
            )
        return x, data

    return on_start


def adam(name: str, iterations: int, config: dict, **phase) -> optim.Phase:
    """Build a phase of Adam at the config's learning rate.

    The rate is cut by the config's decay at one half and at three quarters of the
    phase.

    Args:
        name: Name of the phase, as the log shows it.
        iterations: Steps of the phase.
        config: The step's config tables, with `[optimizer]`.
        **phase: More arguments of `optim.Phase`.
    """
    rate, decay = (
        config["optimizer"]["learning_rate"],
        config["optimizer"]["learning_rate_decay"],
    )

    solver = optim.TorchOptim(
        lambda parameters: torch.optim.Adam(parameters, lr=rate),
        scheduler=lambda optimizer: torch.optim.lr_scheduler.MultiStepLR(
            optimizer, [iterations // 2, 3 * iterations // 4], gamma=decay
        ),
    )

    return optim.Phase(
        solver,
        iterations,
        name=name,
        on_step=_report(name, iterations, stops=False),
        stop_every=0,
        **phase,
    )


def lbfgs(
    name: str,
    iterations: int,
    config: dict,
    *,
    history: int | None = None,
    gradient_tolerance: float | None = None,
    **phase,
) -> optim.Phase:
    """Build a phase of BetterRobot's L-BFGS.

    The solver keeps one memory and one line search per person. The phase ends early
    once no person's search finds a step.

    Args:
        name: Name of the phase, as the log shows it.
        iterations: Most steps of the phase.
        config: The step's config tables, with `[optimizer]`.
        history: Length of the memory. None takes `[optimizer].lbfgs_history`.
        gradient_tolerance: None takes the solver's own.
        **phase: More arguments of `optim.Phase`.
    """
    search = config["optimizer"]
    solver = optim.LBFGS(
        history=search["lbfgs_history"] if history is None else history,
        line_search=search["lbfgs_line_search"],
        gradient_tolerance=gradient_tolerance,
    )

    return optim.Phase(
        solver,
        iterations,
        name=name,
        on_step=_report(name, iterations, stops=True),
        **phase,
    )


def _report(
    name: str, iterations: int, *, stops: bool
) -> Callable[[optim.Problem, optim.State], None]:
    """Return a phase's `on_step` that logs each person's loss and terms.

    It logs at every quarter of the phase and at its end. `stops` says whether the
    phase can end early: only then is `state.done` read, a host sync per step (a
    `TorchOptim` phase never sets it).
    """

    def on_step(problem: optim.Problem, state: optim.State) -> None:
        step = state.iteration - 1

        if (
            step % max(1, iterations // 4) == 0
            or step == iterations - 1
            or (stops and bool(state.done.all()))
        ):
            values = {
                term: loss / problem.weights[term]
                for term, loss in state.extra["terms"].items()
            }
            numbers = "  ".join(
                f"{term} {_numbers(value)}" for term, value in values.items()
            )

            log.info("%-6s %4d  loss %s  %s", name, step, _numbers(state.loss), numbers)

    return on_step


def _numbers(values: torch.Tensor) -> str:
    return "/".join(f"{value:.4g}" for value in values.tolist())
