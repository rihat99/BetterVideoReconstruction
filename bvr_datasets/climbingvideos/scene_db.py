"""ClimbingVideos scene database access, feature layout and row selection.

The corpus tools, and BEDLAM2's, whose copy has the same layout, resolve scenes, paths
on disk and the target set the same way, so that logic lives here.

The feature layout is stage-first, matching the existing database folders
(`features/{yolo,tracking,vlm,sam3}/<aa>/<bb>/<scene_id>`): each stage writes under
`features/<stage>/<aa>/<bb>/<scene_id>/`, where `<aa>/<bb>` is
`scene_id[:2]/scene_id[2:4]`.

The scenes database (`scenes/scenes.db`) is owned by the upstream `../BetterParsing`
pipeline and is opened read-only here. `ScenePaths.connect_rw` exists only for the
explicit, auditable writes: the train/test split, and BEDLAM2's unselection of scenes
without a valid person.
"""

from __future__ import annotations

import random
import sqlite3
from pathlib import Path


def shard(scene_id: str) -> tuple[str, str]:
    """Return the two-level shard of a scene id.

    Args:
        scene_id: The scene id.

    Returns:
        Its first two characters and its next two, `(aa, bb)`.
    """
    return scene_id[:2], scene_id[2:4]


class ScenePaths:
    """Paths of the clips and features of database rows, under one data root.

    Attributes:
        data_root: The corpus root.
        scenes_root: `<data_root>/scenes`, the clips and the database.
        scenes_db: `<data_root>/scenes/scenes.db`, the scenes database.
        features_root: `<data_root>/features`, the stage-first features.
    """

    def __init__(self, data_root: Path):
        self.data_root = Path(data_root)
        self.scenes_root = self.data_root / "scenes"
        self.scenes_db = self.scenes_root / "scenes.db"
        self.features_root = self.data_root / "features"

    # ----- DB connections --------------------------------------------------

    def connect(self) -> sqlite3.Connection:
        """Open the scenes database read-only, with rows as `sqlite3.Row`."""
        # Read-only: this DB is owned by the upstream BetterParsing pipeline.
        conn = sqlite3.connect(f"file:{self.scenes_db}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def connect_rw(self) -> sqlite3.Connection:
        """Open the scenes database for writing, in WAL journal mode."""
        # Read-write, only for the explicit writes the module docstring names.
        conn = sqlite3.connect(self.scenes_db)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    # ----- path resolution -------------------------------------------------

    def clip_path(self, row: sqlite3.Row) -> Path:
        """Return the clip file of a scenes row.

        Args:
            row: A row of the scenes table with its `rel_path`.

        Returns:
            The clip under `scenes_root`.
        """
        return self.scenes_root / row["rel_path"]

    def feature_dir(self, stage: str, scene_id: str) -> Path:
        """Return the folder of one stage's features for one scene.

        Args:
            stage: The stage folder name, such as "sam3".
            scene_id: The scene id.

        Returns:
            `features/<stage>/<aa>/<bb>/<scene_id>` under the data root.
        """
        aa, bb = shard(scene_id)
        return self.features_root / stage / aa / bb / scene_id


def select_targets(
    conn: sqlite3.Connection,
    *,
    categories: tuple[int, ...],
    rope_supported: int | None,
) -> list[sqlite3.Row]:
    """Return the curated target scenes, ordered by scene id.

    Args:
        conn: The scenes database.
        categories: The VLM categories to keep; empty keeps every category.
        rope_supported: The `vlm_rope_supported` value to keep; None keeps any.

    Returns:
        The human-selected rows, in the stable order of their `scene_id`.
    """
    query = (
        "SELECT scene_id, video_id, rel_path, width, height, fps, n_frames, "
        "vlm_category "
        "FROM scenes WHERE human_selected = 1"
    )

    # Each filter adds a condition and its parameters.
    params: list = []
    if categories:
        query += f" AND vlm_category IN ({','.join('?' * len(categories))})"
        params += list(categories)
    if rope_supported is not None:
        query += " AND vlm_rope_supported = ?"
        params.append(rope_supported)
    query += " ORDER BY scene_id"

    return conn.execute(query, params).fetchall()


def resolve_rows(
    rows: list[sqlite3.Row],
    *,
    scenes: str | None = None,
    sample: int | None = None,
    limit: int | None = None,
    seed: int,
) -> list[sqlite3.Row]:
    """Narrow the rows by the mutually exclusive selection flags.

    `scenes` wins, then a random `sample`, then a `limit` prefix; without any of them
    every row is kept.

    Args:
        rows: The target rows, each with its `scene_id`.
        scenes: Comma-separated scene ids, returned in that order.
        sample: How many rows to draw at random, returned in `scene_id` order.
        limit: How many leading rows to keep.
        seed: The seed of the random sample, so the draw is deterministic.

    Returns:
        The selected rows.

    Raises:
        ValueError: An id of `scenes` is not among the rows.
    """
    if scenes is not None:
        want = [s.strip() for s in scenes.split(",") if s.strip()]
        by_id = {r["scene_id"]: r for r in rows}
        if missing := [s for s in want if s not in by_id]:
            raise ValueError(
                f"{len(missing)} scene(s) not in the target set (a typo, or excluded "
                f"by the selection's filters): {missing}"
            )
        return [by_id[s] for s in want]

    if sample is not None:
        k = min(sample, len(rows))
        picked = random.Random(seed).sample(rows, k)
        return sorted(picked, key=lambda r: r["scene_id"])

    if limit is not None:
        return rows[:limit]
    return rows
