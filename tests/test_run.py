"""The glue of a run.

The tests cover the stage table, the loop over clips, manifests, resume, the trash and
upstream.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bvr import config, files, manifest, paths, run
from bvr.paths import Clip

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """Make a folder of two clips.

    No stage here decodes them, so a clip is a few bytes.
    """
    folder = tmp_path / "videos"
    folder.mkdir()
    for name in ("one", "two"):
        (folder / f"{name}.mp4").write_bytes(name.encode())
    return folder


@pytest.fixture
def arguments(tmp_path: Path, source: Path) -> list[str]:
    """Return the arguments of a run over `source` on the CPU, with one thread."""
    delta = tmp_path / "cpu.toml"
    delta.write_text('base = "configs/bvr.toml"\n[run]\ndevice = "cpu"\nthreads = 1\n')

    return [
        "--source",
        str(source),
        "--save-dir",
        str(tmp_path / "out"),
        "--config",
        str(delta),
    ]


def gravity(calls: list[str], fail: str | None = None):
    """Return a stand-in for the load of the gravity stage.

    Its process writes `geocalib/gravity.npz` and counts its calls.

    Args:
        calls: The list that each processed clip's name is appended to.
        fail: The name of a clip whose process raises.
    """

    def load(stage: run.Stage):
        assert stage.step == "gravity" and set(stage.config) == {"gravity", "run"}

        def process(clip: Clip) -> None:
            calls.append(clip.name)
            if clip.name == fail:
                raise RuntimeError("no floor")
            files.save_npz(
                clip.path(paths.GRAVITY),
                "bvr-gravity",
                gravity_world=np.array([0.0, 1.0, 0.0]),
            )

        return process

    return load


def test_every_step_has_its_module() -> None:
    missing = [
        step.module
        for step in run.STEPS
        if not (REPO_ROOT / "bvr" / "stages" / f"{step.module}.py").exists()
    ]
    assert not missing, missing


def test_a_stage_writes_a_manifest_with_every_field(
    tmp_path: Path, arguments: list[str]
) -> None:
    calls: list[str] = []
    assert run.stage("estimate_gravity", gravity(calls), arguments) == 0
    assert calls == ["one", "two"]

    written = json.loads(
        (tmp_path / "out" / "one" / "manifests" / "gravity.json").read_text()
    )
    assert list(written) == [
        "format",
        "format_version",
        "step",
        "status",
        "error",
        "started",
        "finished",
        "seconds",
        "command",
        "config",
        "config_sha256",
        "code",
        "environment",
        "device",
        "seed",
        "peak_gpu_bytes",
        "inputs",
        "outputs",
    ]

    assert (written["format"], written["step"], written["status"]) == (
        "bvr-stage",
        "gravity",
        "complete",
    )
    assert (
        written["config"]["gravity"]["num_frames"] == 48
        and written["config"]["run"]["device"] == "cpu"
    )

    assert set(written["code"]) == {"commit", "dirty", "diff_sha256", "diff"}
    assert set(written["environment"]) == {
        "python",
        "torch",
        "cuda",
        "uv_lock_sha256",
        "libraries",
        "submodules",
    }
    assert set(written["environment"]["libraries"]) == {"better-robot", "better-human"}

    assert written["inputs"]["video"]["checksum"].startswith("sha256:")
    assert written["inputs"]["geometry/transform.npz"]["checksum"] is None
    assert written["outputs"]["geocalib"].startswith("listing:")

    assert (tmp_path / "out" / "one" / "logs" / "gravity.log").exists()
    assert files.load_npz(tmp_path / "out" / "one" / paths.GRAVITY, "bvr-gravity")[
        "gravity_world"
    ].shape == (3,)


def test_resume_trusts_the_manifest_and_a_rerun_moves_the_old_output_to_the_trash(
    tmp_path: Path, arguments: list[str], source: Path, monkeypatch
) -> None:
    calls: list[str] = []
    run.stage("estimate_gravity", gravity(calls), arguments)

    assert (
        run.stage("estimate_gravity", gravity(calls), [*arguments, "--skip-existing"])
        == 0
    )
    assert calls == ["one", "two"]  # both manifests still hold: nothing ran

    # An input changed: that clip alone reruns.
    (source / "two.mp4").write_bytes(b"another video")
    run.stage("estimate_gravity", gravity(calls), [*arguments, "--skip-existing"])
    assert calls == ["one", "two", "two"]
    trashed = list((tmp_path / "out" / "_trash" / "two").glob("gravity_*"))
    assert len(trashed) == 1
    assert (trashed[0] / paths.GRAVITY).exists() and (
        trashed[0] / "manifests" / "gravity.json"
    ).exists()
    assert not (tmp_path / "out" / "_trash" / "one").exists()

    # A key the step reads changed: both rerun.
    changed = tmp_path / "changed.toml"
    changed.write_text(
        f'base = "{tmp_path / "cpu.toml"}"\n[gravity]\nnum_frames = 12\n'
    )
    run.stage(
        "estimate_gravity",
        gravity(calls),
        [*arguments[:4], "--config", str(changed), "--skip-existing"],
    )
    assert calls[3:] == ["one", "two"]
    # The first copy is kept.
    assert len(list((tmp_path / "out" / "_trash" / "two").glob("gravity_*"))) == 2

    # A library moved: both rerun.
    moved = manifest.dependencies() | {
        "libraries": {"better-robot": "0.1.0@moved", "better-human": "0.1.0@moved"}
    }
    monkeypatch.setattr(manifest, "dependencies", lambda: moved)
    run.stage(
        "estimate_gravity",
        gravity(calls),
        [*arguments[:4], "--config", str(changed), "--skip-existing"],
    )
    assert calls[5:] == ["one", "two"]


def test_resume_sees_a_fused_file_whose_values_changed(
    tmp_path: Path, arguments: list[str]
) -> None:
    # np.savez does not compress: new normals of the same shape leave every file's size
    # as it was.
    calls: list[str] = []

    def scale(stage: run.Stage):
        def process(clip: Clip) -> None:
            calls.append(clip.name)
            files.save_npz(clip.path(paths.SCALE), "bvr-scale", scale=np.float32(1.0))

        return process

    def fuse(name: str, normals: float) -> None:
        folder = tmp_path / "out" / name / paths.FUSED
        files.save_npz(
            folder / "scene.npz",
            "bvr-scene",
            points=np.zeros((4, 3)),
            normals=np.full((4, 3), normals),
        )

        files.save_npz(
            folder / "transform.npz", "bvr-transform", extrinsics=np.eye(4)[None]
        )
        files.save_npz(
            folder / "human.npz", "bvr-human-points", points=np.zeros((4, 3))
        )

    fuse("one", 0.0)
    fuse("two", 0.0)
    run.stage("estimate_scale", scale, arguments)

    fuse("two", 1.0)
    run.stage("estimate_scale", scale, [*arguments, "--skip-existing"])
    assert calls == ["one", "two", "two"]


def test_a_recipe_that_labels_another_way_is_not_taken_for_the_stage(
    tmp_path: Path, arguments: list[str]
) -> None:
    # bvr_datasets/peter/chain.py --measured: the contact steps read a sensor file and
    # label from it.
    calls: list[str] = []

    def contacts(stage: run.Stage):
        def process(clip: Clip) -> None:
            calls.append(clip.name)
            files.save_npz(
                clip.path(paths.CONTACTS_1),
                "bvr-contacts",
                frame_contact=np.zeros(1, bool),
            )

        return process

    sensors = tmp_path / "out" / "one" / "human_optim" / "sensors.npz"
    sensors.parent.mkdir(parents=True)
    np.savez(sensors, force=np.zeros(3))
    step = [*arguments, "--step", "contacts_1", "--clips", "one"]
    measured = {"inputs": ("human_optim/sensors.npz",), "mode": "measured"}

    run.stage("estimate_contacts", contacts, step)
    # Estimated labels do not hold.
    run.stage("estimate_contacts", contacts, [*step, "--skip-existing"], **measured)
    # Measured ones do.
    run.stage("estimate_contacts", contacts, [*step, "--skip-existing"], **measured)
    assert calls == ["one", "one"]
    written = manifest.read(tmp_path / "out" / "one" / "manifests" / "contacts_1.json")
    assert (
        written["config"]["mode"] == "measured"
        and written["inputs"]["human_optim/sensors.npz"]["checksum"]
    )

    # The sensors changed: the labels do not hold.
    np.savez(sensors, force=np.ones(3))
    run.stage("estimate_contacts", contacts, [*step, "--skip-existing"], **measured)
    # Nor for the estimating stage.
    run.stage("estimate_contacts", contacts, [*step, "--skip-existing"])
    assert calls == ["one", "one", "one", "one"]


def test_a_clip_that_fails_is_recorded_and_the_others_run(
    tmp_path: Path, arguments: list[str]
) -> None:
    calls: list[str] = []
    assert run.stage("estimate_gravity", gravity(calls, fail="one"), arguments) == 1
    assert calls == ["one", "two"]

    failed = manifest.read(tmp_path / "out" / "one" / "manifests" / "gravity.json")
    assert (failed["status"], failed["error"]) == ("failed", "RuntimeError: no floor")

    assert (
        manifest.read(tmp_path / "out" / "two" / "manifests" / "gravity.json")["status"]
        == "complete"
    )
    assert (
        manifest.stale(
            failed,
            config=failed["config"],
            code=failed["code"],
            environment=failed["environment"],
            inputs=failed["inputs"],
        )
        == "status is failed"
    )


def test_a_step_whose_stage_dies_leaves_its_clips_failed(
    tmp_path: Path, source: Path, arguments: list[str], monkeypatch
) -> None:
    calls: list[str] = []

    def kinematics(stage: run.Stage):
        def process(clip: Clip) -> None:
            calls.append(clip.name)
            files.save_npz(
                clip.path(paths.KINEMATIC_1), "bvr-kinematics", q=np.zeros(1)
            )

        return process

    def broken(stage: run.Stage):
        raise RuntimeError("model weights missing")

    loads = {"gravity": gravity(calls), "kinematics_1": kinematics}

    def in_process(command: list[str], check: bool) -> SimpleNamespace:
        """Run the stage process of `command` here.

        A load that raises ends it with exit code 1.
        """
        try:
            return SimpleNamespace(
                returncode=run.stage(
                    command[2].rpartition(".")[2],
                    loads[command[command.index("--step") + 1]],
                    command[3:],
                )
            )
        except RuntimeError:
            return SimpleNamespace(returncode=1)

    monkeypatch.setattr(run, "subprocess", SimpleNamespace(run=in_process))
    delta = Path(arguments[-1])
    steps = ["gravity", "kinematics_1"]
    assert run.chain(source, tmp_path / "out", config_path=delta, steps=steps) == 0
    assert calls == ["one", "two", "one", "two"]

    changed = tmp_path / "changed.toml"
    changed.write_text(f'base = "{delta}"\n[gravity]\nnum_frames = 12\n')
    # The first run's gravity manifests stay, "complete" for 48 frames.
    loads["gravity"] = broken
    assert run.chain(source, tmp_path / "out", config_path=changed, steps=steps) == 1
    assert calls == ["one", "two", "one", "two"]  # kinematics_1 did not run on them


def test_a_clip_reads_from_upstream_what_its_run_does_not_have(tmp_path: Path) -> None:
    clip = Clip(
        "one", tmp_path / "one.mp4", tmp_path / "out" / "one", tmp_path / "up" / "one"
    )
    assert clip.find(paths.SCENE) == tmp_path / "up" / "one" / paths.SCENE

    files.save_npz(clip.path(paths.SCENE), "bvr-scene", points=np.zeros((1, 3)))
    assert (
        clip.find(paths.SCENE)
        == clip.path(paths.SCENE)
        == tmp_path / "out" / "one" / paths.SCENE
    )


def test_a_dry_run_names_every_step_and_touches_nothing(
    tmp_path: Path, source: Path, caplog
) -> None:
    caplog.set_level("INFO", logger="bvr")
    assert run.chain(source, tmp_path / "out", dry_run=True) == 0

    commands = [
        record.getMessage()
        for record in caplog.records
        if " -m bvr.stages." in record.getMessage()
    ]
    assert [
        command.split(" --step ")[1].split()[0] for command in commands
    ] == config.load()["run"]["steps"]
    assert all(command.endswith("--clips=one,two") for command in commands)
    assert not (tmp_path / "out").exists()


def test_a_clip_whose_name_starts_with_a_dash_reaches_its_stage(
    tmp_path: Path, source: Path, arguments: list[str], caplog
) -> None:
    (source / "-zq.mp4").write_bytes(b"dash")
    caplog.set_level("INFO", logger="bvr")
    run.chain(source, tmp_path / "out", steps=["gravity"], dry_run=True)
    command = next(
        record.getMessage()
        for record in caplog.records
        if " -m bvr.stages." in record.getMessage()
    )

    # The stage reads the chain's own token for the clips, after the fixture's source,
    # root and config.
    calls: list[str] = []
    assert (
        run.stage("estimate_gravity", gravity(calls), [*arguments, command.split()[-1]])
        == 0
    )
    assert calls == ["-zq", "one", "two"]


def test_steps_follow_the_chain(tmp_path: Path, source: Path) -> None:
    with pytest.raises(ValueError, match="unknown step"):
        run.chain(source, tmp_path / "out", steps=["sam4"], dry_run=True)
    with pytest.raises(ValueError, match="chain's order"):
        run.chain(source, tmp_path / "out", steps=["vggt", "sam3"], dry_run=True)


def test_an_old_file_reads_with_the_new_frame_name(tmp_path: Path) -> None:
    np.savez(
        tmp_path / "old.npz",
        contact_frame_names=np.array(["head", "left_palm"]),
        joint_names=np.array(["head"]),
    )
    old = files.load_npz(tmp_path / "old.npz", "bvr-contacts")
    assert list(old["contact_frame_names"]) == ["head_top", "left_palm"] and list(
        old["joint_names"]
    ) == ["head"]

    files.save_npz(
        tmp_path / "new.npz", "bvr-contacts", contact_frame_names=np.array(["head_top"])
    )
    with pytest.raises(ValueError, match="expected bvr-kindyn"):
        files.load_npz(tmp_path / "new.npz", "bvr-kindyn")


def test_only_the_old_bounding_box_file_reads_with_pickle(tmp_path: Path) -> None:
    # As old sam3/bboxes.npz.
    np.savez(tmp_path / "old.npz", labels=np.array(["person", "person"], dtype=object))
    assert list(files.load_npz(tmp_path / "old.npz", "bvr-bboxes")["labels"]) == [
        "person",
        "person",
    ]
    with pytest.raises(ValueError, match="allow_pickle"):
        files.load_npz(tmp_path / "old.npz", "bvr-kinematics")


def test_a_dirty_library_checkout_is_named_by_its_diff(monkeypatch) -> None:
    # A library installed from a local checkout, and git, stood in for.
    library = SimpleNamespace(
        version="0.1.0", read_text=lambda name: '{"url": "file:///lib", "dir_info": {}}'
    )
    monkeypatch.setattr(
        manifest.importlib.metadata, "distribution", lambda name: library
    )
    outputs = {"status": " M a.py", "rev-parse": "abc", "diff": "one edit"}
    monkeypatch.setattr(manifest, "_git", lambda command, *rest, cwd: outputs[command])

    first = manifest._library("better-robot")
    outputs["diff"] = "another edit"
    assert (
        first.startswith("0.1.0@abc+dirty:")
        and manifest._library("better-robot") != first
    )

    outputs["status"] = ""
    assert manifest._library("better-robot") == "0.1.0@abc"
