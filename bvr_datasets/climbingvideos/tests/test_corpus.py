"""The corpus tools: the run-root view, the scene selection, the settings.

The view lets the pipeline read the stage-first corpus as a clip-first run root.
"""

from __future__ import annotations

import sqlite3

import pytest

from bvr import config, paths
from bvr_datasets.climbingvideos import corpus, scene_db


def test_the_view_is_a_run_root_of_the_corpus(tmp_path):
    data = scene_db.ScenePaths(tmp_path / "corpus")
    # An id that starts with a dash, as many do.
    scene = "-4dCpR9i6tQ_0025"
    video = data.scenes_root / "-4" / "dC" / f"{scene}.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"video")

    contacts = data.feature_dir("human_optim", scene) / "contacts_1.npz"
    contacts.parent.mkdir(parents=True)
    contacts.write_bytes(b"labels")

    with sqlite3.connect(":memory:") as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            "SELECT ? AS scene_id, ? AS rel_path", (scene, f"-4/dC/{scene}.mp4")
        ).fetchone()

    root = tmp_path / "view"
    corpus.view(data, [row], root)
    # A second build adds, and keeps what is there.
    corpus.view(data, [row], root, create={"geometry"})

    (clip,) = paths.clips(root, tmp_path / "run", upstream=root)
    assert clip.name == scene and clip.video.read_bytes() == b"video"
    # Read through the link, from the corpus.
    assert clip.find(paths.CONTACTS_1).read_bytes() == b"labels"
    assert (root / scene / "geometry").resolve() == data.feature_dir("geometry", scene)
    assert not (root / scene / "sam3").exists()  # a stage the scene lacks is not linked


def test_a_scene_id_outside_the_target_set_raises():
    """A `--scenes` id outside the target set raises, naming the id.

    A misspelled id must not print a warning and run on the rest.
    """
    with sqlite3.connect(":memory:") as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT 'a0000001' AS scene_id UNION SELECT 'a0000002'"
        ).fetchall()

    assert [
        row["scene_id"]
        for row in scene_db.resolve_rows(rows, scenes="a0000002", seed=0)
    ] == ["a0000002"]
    with pytest.raises(ValueError, match="a0000003"):
        scene_db.resolve_rows(rows, scenes="a0000002,a0000003", seed=0)


def test_a_delta_over_the_corpus_settings_is_strict(tmp_path):
    """The corpus settings go through the one strict loader.

    A delta changes a key, and a misspelled key raises.
    """
    delta = tmp_path / "delta.toml"
    delta.write_text(
        'base = "bvr_datasets/climbingvideos/configs/corpus.toml"\n'
        "[split]\ntest_frames_frac = 0.2\n"
    )
    settings = config.load(delta, defaults=corpus.CONFIG)
    assert settings["split"]["test_frames_frac"] == 0.2
    assert settings["corpus"] == config.load(defaults=corpus.CONFIG)["corpus"]

    delta.write_text(
        'base = "bvr_datasets/climbingvideos/configs/corpus.toml"\n'
        "[split]\ntest_frame_frac = 0.2\n"
    )
    with pytest.raises(
        config.ConfigError, match="the nearest is split.test_frames_frac"
    ):
        config.load(delta, defaults=corpus.CONFIG)
