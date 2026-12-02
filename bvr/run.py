"""The stage table and the code that runs it.

The chain, in order:

    sam3 -> vggt -> sapiens -> sam3d -> smplx -> fuse -> scale -> gravity
         -> kinematics_1 -> contacts_1 -> kinematics_2 -> contacts_2 -> kindyn_1

`STEPS` has one row per step: its stage module, the config tables it reads, and the
files it reads and writes under a clip's directory. Stages meet only through those
files.

`chain` runs steps over the clips of a source, one process per step over all its
clips, so a model loads once and its memory is gone before the next step. `main` is
the entry point of every stage module, which makes `python -m bvr.stages.<module>`
the same command the chain starts. A clip that fails is data: its manifest says
`failed`, the other clips go on, and the exit code is 1 at the end.
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from bvr import config as configuration
from bvr import manifest, paths
from bvr.paths import Clip

if TYPE_CHECKING:
    import torch

log = logging.getLogger("bvr.run")

# The clip's video, as an input of a step.
VIDEO = "video"


@dataclass(frozen=True)
class Step:
    """One row of the stage table.

    Attributes:
        name: What --steps, the manifests and the logs call the step.
        module: The stage module, run as `python -m bvr.stages.<module>`.
        sections: The config tables the step reads, as dotted paths.
        inputs: `VIDEO`, and files and folders relative to the clip.
        outputs: Files and folders relative to the clip.
        mode: What a load other than the module's does instead (`bvr.run.stage`),
            hashed with the config.
    """

    name: str
    module: str
    sections: tuple[str, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    mode: str = ""


_GEOMETRY = (paths.TRANSFORM, paths.SCENE, paths.HUMAN)
# The files, not the folder: a folder's checksum covers names and sizes, and an npz
# keeps its size when values change.
_FUSED = tuple(
    f"{paths.FUSED}/{name}" for name in ("transform.npz", "scene.npz", "human.npz")
)
_KINEMATIC = (
    "optimizer",
    "chamfer",
    "keypoints",
    "reprojection_start",
    "penetration",
    "contact_attraction",
    "contact_acquisition",
    "contact_velocity",
    "auto_contact",
    "contact_gate",
)
_CONTACTS = (
    "contacts",
    "contact_force",
    "contact_gate",
    "contact_confidence",
    "quality",
    "friction",
)

STEPS = (
    Step("sam3", "track_sam3", ("sam3",), (VIDEO,), (paths.SAM3,)),
    Step("vggt", "estimate_camera_vggt", ("vggt",), (VIDEO,), (paths.VGGT,)),
    Step(
        "sapiens",
        "estimate_sapiens",
        ("sapiens",),
        (VIDEO, paths.SAM3_BBOXES),
        (paths.SAPIENS,),
    ),
    Step(
        "sam3d",
        "estimate_body_sam3d",
        ("sam3d",),
        (VIDEO, paths.SAM3, paths.SAM3_BBOXES, paths.VGGT_CAMERA),
        (paths.SAM3D_PARAMS, paths.SAM3D_OVERLAY),
    ),
    Step(
        "smplx",
        "convert_mhr_to_smplx",
        ("smplx",),
        (paths.SAM3D_PARAMS,),
        (paths.SMPLX_PARAMS,),
    ),
    Step(
        "fuse",
        "fuse_geometry",
        ("fuse",),
        (
            VIDEO,
            paths.VGGT_CAMERA,
            paths.VGGT_DEPTH,
            paths.SAM3,
            paths.SAM3_BBOXES,
            paths.SMPLX_PARAMS,
        ),
        (paths.FUSED,),
    ),
    Step(
        "scale",
        "estimate_scale",
        ("scale",),
        (*_FUSED, paths.SAPIENS_POSE, paths.SMPLX_PARAMS),
        (*_GEOMETRY, paths.SCALE, paths.PREFIT),
    ),
    Step(
        "gravity",
        "estimate_gravity",
        ("gravity",),
        (VIDEO, paths.TRANSFORM, paths.SCENE),
        (paths.GEOCALIB,),
    ),
    Step(
        "kinematics_1",
        "refine_kinematics",
        (*_KINEMATIC, "stages.root", "stages.kinematics_1"),
        (paths.SMPLX_PARAMS, paths.PREFIT, paths.SAPIENS_POSE, *_GEOMETRY),
        (paths.KINEMATIC_1,),
    ),
    Step(
        "contacts_1",
        "estimate_contacts",
        _CONTACTS,
        (paths.KINEMATIC_1, *_GEOMETRY, paths.SCALE, paths.GRAVITY),
        (paths.CONTACTS_1,),
    ),
    Step(
        "kinematics_2",
        "refine_kinematics",
        (*_KINEMATIC, "stages.kinematics_2"),
        (paths.KINEMATIC_1, paths.CONTACTS_1, paths.SAPIENS_POSE, *_GEOMETRY),
        (paths.KINEMATIC_2,),
    ),
    Step(
        "contacts_2",
        "estimate_contacts",
        _CONTACTS,
        (paths.KINEMATIC_2, *_GEOMETRY, paths.SCALE, paths.GRAVITY),
        (paths.CONTACTS_2,),
    ),
    Step(
        "kindyn_1",
        "solve_dynamics",
        (*_KINEMATIC, "stages.kindyn_1", "torque_multipliers", "friction"),
        (
            paths.KINEMATIC_2,
            paths.CONTACTS_2,
            paths.GRAVITY,
            paths.SAPIENS_POSE,
            paths.TRANSFORM,
            paths.SCENE,
        ),
        (paths.KINDYN_1,),
    ),
)


def chain(
    source: Path,
    save_dir: Path,
    *,
    config_path: Path | None = None,
    steps: Sequence[str] | None = None,
    upstream: Path | None = None,
    skip_existing: bool = False,
    shard: tuple[int, int] = (1, 1),
    dry_run: bool = False,
) -> int:
    """Run steps of the chain over the clips of a source.

    Args:
        source: A video, or a folder of videos (each a clip).
        save_dir: The run root; a clip's tree is `<save_dir>/<stem>/`.
        config_path: A delta over `configs/bvr.toml`.
        steps: Steps to run, in chain order. None runs `[run].steps` of the config.
        upstream: Another run root; a stage reads from it what this run does not
            have.
        skip_existing: Skip a step for a clip whose manifest still vouches for it.
        shard: `(i, n)` takes every n-th clip starting at the i-th, so n runs fill
            one root.
        dry_run: Log the commands and touch nothing.

    Returns:
        The process exit code: 1 when a clip failed, else 0.
    """
    _log_to_console(logging.getLogger("bvr"))
    config = configuration.load(config_path)
    selected = _steps(config["run"]["steps"] if steps is None else steps)
    clips = paths.clips(source, save_dir, upstream)[shard[0] - 1 :: shard[1]]
    code, dependencies = (
        manifest.code(None if dry_run else save_dir),
        manifest.dependencies(),
    )
    log.info(
        "%d clip(s) -> %s; steps: %s",
        len(clips),
        save_dir,
        ", ".join(step.name for step in selected),
    )

    failed: set[str] = set()
    rewritten: set[str] = set()
    for step in selected:
        # A clip that failed a step runs no later one. With --skip-existing, a clip
        # runs only where its manifest does not vouch for the step, or where a
        # step before it would have rerun in this dry run.
        todo = [clip for clip in clips if clip.name not in failed]
        if skip_existing:
            todo = [
                clip
                for clip in todo
                if clip.name in rewritten
                or _stale(step, clip, config, code, dependencies)
            ]
        if not todo:
            log.info("%s: nothing to do", step.name)
            continue

        command = [
            sys.executable,
            "-m",
            f"bvr.stages.{step.module}",
            "--step",
            step.name,
            "--source",
            str(source),
            "--save-dir",
            str(save_dir),
            *([] if config_path is None else ["--config", str(config_path)]),
            *([] if upstream is None else ["--upstream", str(upstream)]),
            # One token: a clip named "-x" after a bare --clips would read as an option.
            "--clips=" + ",".join(clip.name for clip in todo),
        ]

        log.info("%s", shlex.join(command))
        if dry_run:
            # A step that would run rewrites the inputs of the steps after it.
            rewritten.update(clip.name for clip in todo)
            continue
        subprocess.run(command, check=False)

        # Done means a manifest that vouches for this config, code, libraries and
        # inputs. A stage that died before writing one (a load that raised, a killed
        # process) leaves the previous run's manifest in place.
        failed.update(
            clip.name for clip in todo if _stale(step, clip, config, code, dependencies)
        )

    for name in sorted(failed):
        log.error("%s failed; see %s", name, save_dir / name / "manifests")
    return 1 if failed else 0


@dataclass(frozen=True)
class Stage:
    """What a stage module's `load` receives: one step of one run.

    Attributes:
        step: The step's name; a module that serves two steps reads it.
        config: The config tables of the step's row, and `[run]`.
        device: The device of `[run].device`.
    """

    step: str
    config: dict
    device: torch.device


def main(load: Callable[[Stage], Callable[[Clip], None]]) -> None:
    """Run a stage module's step over the clips named on the command line.

    This is the entry point of every stage module, and it exits the process with the
    exit code of `stage`.

    Args:
        load: Called once, after the settings of `[run]` are applied and only if a
            clip has work to do. It loads what the clips share (a model, the body)
            and returns the function that processes one clip, which reads through
            `clip.find` and writes through `clip.path`.
    """
    module = sys.modules[load.__module__].__spec__.name.rpartition(".")[2]
    sys.exit(stage(module, load, sys.argv[1:]))


def stage(
    module: str,
    load: Callable[[Stage], Callable[[Clip], None]],
    arguments: Sequence[str],
    *,
    inputs: Sequence[str] = (),
    mode: str = "",
) -> int:
    """Run one step of `bvr.stages.<module>` over its clips.

    A recipe whose `load` is not the module's names what that load does differently,
    so that a resume never takes the outputs of one for the other's.

    Args:
        module: The stage module's name, without `bvr.stages.`.
        load: The `load` of `main`.
        arguments: The command line, without the program.
        inputs: Files the recipe's load reads beyond the step's row, relative to the
            clip; the manifest records and checks them like the row's.
        mode: What the recipe's load does differently; it joins the config that the
            manifest hashes.

    Returns:
        The process exit code: 1 when a clip failed, else 0.

    Raises:
        ValueError: The module has no row in `STEPS`.
    """
    # Imported here, so that the chain's own process, which starts the stages, does
    # not load cv2 or torch.
    import cv2
    import torch

    steps = {step.name: step for step in STEPS if step.module == module}
    if not steps:
        raise ValueError(f"bvr.stages.{module} has no row in bvr.run.STEPS")

    parser = argparse.ArgumentParser(prog=f"python -m bvr.stages.{module}")
    parser.add_argument(
        "--source", type=Path, required=True, help="a video, or a folder of videos"
    )
    parser.add_argument(
        "--save-dir", type=Path, required=True, help="the run root: <save-dir>/<stem>/"
    )
    parser.add_argument("--config", type=Path, help="a delta over configs/bvr.toml")
    parser.add_argument(
        "--upstream", type=Path, help="a run root to read missing inputs from"
    )

    parser.add_argument(
        "--step",
        choices=sorted(steps),
        required=len(steps) > 1,
        default=next(iter(steps)),
    )
    parser.add_argument(
        "--clips", help="comma-separated clip names (default: every clip of the source)"
    )

    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip clips whose manifest still holds",
    )
    options = parser.parse_args(arguments)

    step = replace(
        steps[options.step], inputs=(*steps[options.step].inputs, *inputs), mode=mode
    )
    config = configuration.load(options.config)
    clips = paths.clips(options.source, options.save_dir, options.upstream)
    if options.clips is not None:
        names = options.clips.split(",")
        if unknown := sorted(set(names) - {clip.name for clip in clips}):
            parser.error(f"no clip named {', '.join(unknown)} at {options.source}")
        clips = [clip for clip in clips if clip.name in names]

    # A module started with `python -m` is `__main__`: its own logger is outside
    # `bvr`.
    loggers = [
        logging.getLogger(name)
        for name in {"bvr", load.__module__}
        if name == "bvr" or name[:4] != "bvr."
    ]
    for logger in loggers:
        _log_to_console(logger)

    code, environment = manifest.code(options.save_dir), manifest.environment()
    if options.skip_existing:
        clips = [
            clip for clip in clips if _stale(step, clip, config, code, environment)
        ]
    if not clips:
        log.info("%s: nothing to do", step.name)
        return 0

    stage_config = _config(step, config)
    settings = stage_config["run"]
    torch.set_num_threads(settings["threads"])
    # OpenCV keeps a pool of its own, one thread per core of the host unless capped.
    cv2.setNumThreads(settings["threads"])
    torch.manual_seed(settings["seed"])
    if settings["deterministic"]:
        # cuBLAS reads this when it creates its handle, so it is set before the first
        # CUDA call.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False

    device = torch.device(settings["device"])
    on_gpu = device.type == "cuda"
    command = ["python", "-m", f"bvr.stages.{module}", *arguments]
    process = load(Stage(step.name, stage_config, device))

    failed = 0
    for clip in clips:
        # Clear the old outputs, and log the clip to a file of its own.
        inputs = _inputs(step, clip)
        _clear(step, clip)
        clip.log(step.name).parent.mkdir(parents=True, exist_ok=True)
        file_log = logging.FileHandler(clip.log(step.name), mode="w")
        for logger in loggers:
            logger.addHandler(file_log)
        log.info("%s: %s", step.name, clip.name)

        # Process the clip and check that it wrote an output.
        if on_gpu:
            torch.cuda.reset_peak_memory_stats(device)
        started, clock = datetime.now(UTC), time.monotonic()

        try:
            process(clip)
            outputs = {
                name: manifest.checksum(clip.path(name)) for name in step.outputs
            }
            if not any(outputs.values()):
                raise FileNotFoundError(
                    f"{step.name} wrote none of {', '.join(step.outputs)}"
                )
            error = None
        except Exception as raised:
            # A clip that fails is data: it is recorded and the next one runs.
            log.exception("%s: %s failed", step.name, clip.name)
            outputs, error, failed = (
                {},
                f"{type(raised).__name__}: {raised}",
                failed + 1,
            )

        manifest.write(
            clip.manifest(step.name),
            manifest.record(
                step=step.name,
                status="complete" if error is None else "failed",
                error=error,
                started=started.isoformat(timespec="seconds"),
                finished=datetime.now(UTC).isoformat(timespec="seconds"),
                seconds=round(time.monotonic() - clock, 3),
                command=command,
                config=stage_config,
                code=code,
                environment=environment,
                seed=settings["seed"],
                device=f"{device} ({torch.cuda.get_device_name(device)})"
                if on_gpu
                else str(device),
                peak_gpu_bytes=torch.cuda.max_memory_allocated(device) if on_gpu else 0,
                inputs=inputs,
                outputs=outputs,
            ),
        )

        for logger in loggers:
            logger.removeHandler(file_log)
        file_log.close()
    return 1 if failed else 0


def _steps(names: Sequence[str]) -> list[Step]:
    """Return the rows of `names`, which must be steps in the chain's order.

    Raises:
        ValueError: A name is no step, or the names are out of the chain's order.
    """
    order = [step.name for step in STEPS]
    if unknown := [name for name in names if name not in order]:
        raise ValueError(
            f"unknown step(s) {', '.join(unknown)}; the chain is {', '.join(order)}"
        )

    places = [order.index(name) for name in names]
    if any(first >= second for first, second in zip(places, places[1:])):
        raise ValueError(
            f"steps must follow the chain's order {', '.join(order)}; "
            f"got {', '.join(names)}"
        )
    return [STEPS[place] for place in places]


def _config(step: Step, config: dict) -> dict:
    """Return what `step` reads: its row's tables and `[run]` without `steps`.

    A step with a mode also reads `mode`.
    """
    selected = configuration.select(config, step.sections)
    selected["run"] = {
        key: value for key, value in config["run"].items() if key != "steps"
    }
    if step.mode:
        selected["mode"] = step.mode
    return selected


def _inputs(step: Step, clip: Clip) -> dict:
    """Return where each input of `step` is read for `clip`, with its checksum.

    The checksum is None for an absent input.
    """
    found = {
        name: clip.video if name == VIDEO else clip.find(name) for name in step.inputs
    }
    return {
        name: {"path": str(path), "checksum": manifest.checksum(path)}
        for name, path in found.items()
    }


def _stale(step: Step, clip: Clip, config: dict, code: dict, environment: dict) -> bool:
    reason = manifest.stale(
        manifest.read(clip.manifest(step.name)),
        config=_config(step, config),
        code=code,
        environment=environment,
        inputs=_inputs(step, clip),
    )
    log.info("%s: %s: %s", step.name, clip.name, reason or "complete")
    return reason is not None


def _clear(step: Step, clip: Clip) -> None:
    """Move what a rerun of `step` replaces to the trash.

    That is the outputs, their stagings and the manifest.
    """
    label = f"{step.name}_{time.strftime('%Y%m%d-%H%M%S')}"
    trash, attempt = clip.trash(label), 1
    # A second rerun within the same second: nothing in the trash is overwritten.
    while trash.exists():
        attempt += 1
        trash = clip.trash(f"{label}_{attempt}")

    replaced = [clip.manifest(step.name)]
    for name in step.outputs:
        replaced += [clip.path(name), clip.path(name + ".staging")]
    for path in replaced:
        if path.exists():
            target = trash / path.relative_to(clip.directory)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target)


def _log_to_console(logger: logging.Logger) -> None:
    """Send a logger to the console at INFO.

    A stage adds a DEBUG file per clip.

    Args:
        logger: The logger, left as it is when it has a handler.
    """
    if not logger.handlers:
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        console.setFormatter(logging.Formatter("[%(name)s] %(message)s"))
        logger.addHandler(console)
        logger.setLevel(logging.DEBUG)
