"""Assign train/test ``dataset_split`` labels to new curated scenes.

The split is decided per SOURCE VIDEO — every scene of a video lands on one
side, never both. Videos that already carry a label keep it (and pass it on to
any of their scenes that are still unlabelled). Among the fully-new videos,
test videos are drawn at random from the SMALL ones only (few scenes — big
videos are too self-similar to make good test material) until test holds about
``test_frames_frac`` of the corpus frames. Everything else becomes train.

Knobs live in ``bvr_datasets/climbingvideos/configs/corpus.toml`` ``[split]``; the CLI takes only
``--config`` and ``--dry-run``. Applying writes the labels into ``scenes.db``
(a deliberate, user-approved write to the upstream DB, alongside the QA
discard) and saves the applied assignment as JSON next to ``scenes.db``.
"""  # noqa: E501, W505

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from datetime import datetime
from pathlib import Path

from bvr import config
from bvr_datasets.climbingvideos.corpus import CONFIG
from bvr_datasets.paths import CLIMBING
from bvr_datasets.climbingvideos.scene_db import ScenePaths, select_targets


def main(argv: list[str] | None = None) -> int:
    """Assign a side to every unlabelled target scene, and write the labels.

    Args:
        argv: Command-line arguments; None reads `sys.argv`.

    Returns:
        0, the exit code.

    Raises:
        SystemExit: A video already has scenes on both sides.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="a delta over configs/corpus.toml")
    parser.add_argument(
        "--dry-run", action="store_true", help="print the plan, write nothing"
    )
    args = parser.parse_args(argv)

    cfg = config.load(args.config, defaults=CONFIG)
    corpus = cfg["corpus"]
    split = cfg["split"]
    test_frac = split["test_frames_frac"]
    max_scenes = split["max_test_video_scenes"]
    seed = split["seed"]

    paths = ScenePaths(CLIMBING)
    conn = paths.connect()
    rows = select_targets(
        conn,
        categories=tuple(corpus["categories"]),
        rope_supported=None
        if corpus["rope_supported"] < 0
        else corpus["rope_supported"],
    )

    # The label of every scene of the database, targets or not; None when unlabelled.
    labels = {
        r["scene_id"]: r["dataset_split"]
        for r in conn.execute("SELECT scene_id, dataset_split FROM scenes")
    }

    by_video: dict[str, list[sqlite3.Row]] = {}
    for row in rows:
        by_video.setdefault(row["video_id"], []).append(row)

    total_frames = sum(r["n_frames"] for r in rows)
    target = round(test_frac * total_frames)
    # The side of each previously unlabelled scene, by scene id.
    assign: dict[str, str] = {}

    # 1) Existing labels win; unlabelled scenes of a labelled video inherit its side.
    test_frames = 0
    candidates: list[str] = []
    for video, scenes in by_video.items():
        sides = {labels[r["scene_id"]] for r in scenes} - {None}
        if len(sides) > 1:
            raise SystemExit(
                f"video {video} already has scenes on BOTH sides — fix manually"
            )

        if sides:
            side = sides.pop()
            for r in scenes:
                if labels[r["scene_id"]] is None:
                    assign[r["scene_id"]] = side
            if side == "test":
                test_frames += sum(r["n_frames"] for r in scenes)
        else:
            candidates.append(video)

    # 2) Draw small new videos into test until the frame target is reached.
    small = [v for v in candidates if len(by_video[v]) <= max_scenes]
    random.Random(seed).shuffle(small)
    chosen: list[str] = []
    for video in small:
        if test_frames >= target:
            break
        chosen.append(video)
        test_frames += sum(r["n_frames"] for r in by_video[video])
        for r in by_video[video]:
            assign[r["scene_id"]] = "test"

    # 3) Every remaining unlabelled scene is train.
    for row in rows:
        if labels[row["scene_id"]] is None and row["scene_id"] not in assign:
            assign[row["scene_id"]] = "train"

    # Print the plan: the corpus and the target, then the new labels.
    n_test = sum(1 for side in assign.values() if side == "test")
    print(
        f"corpus: {len(rows)} scenes / {len(by_video)} videos / {total_frames} frames"
    )
    print(
        f"target test frames: {target} ({test_frac:.0%}); "
        f"reached: {test_frames} ({test_frames / total_frames:.1%})"
    )

    print(
        f"new test videos ({len(chosen)}, ≤{max_scenes} scenes each): {sorted(chosen)}"
    )
    print(
        f"assigning: {n_test} test + {len(assign) - n_test} train "
        "(previously unlabelled scenes)"
    )

    if args.dry_run:
        return 0

    # The assignment goes to a JSON file first, so it can be rolled back.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = paths.scenes_db.parent / f"dataset_split_assign_{stamp}.json"
    out.write_text(json.dumps(assign, indent=1, sort_keys=True))
    print(f"assignment saved: {out} (rollback = set these scene_ids back to NULL)")

    rw = paths.connect_rw()
    with rw:
        rw.executemany(
            "UPDATE scenes SET dataset_split = ? WHERE scene_id = ?",
            [(side, sid) for sid, side in assign.items()],
        )
    rw.close()
    print("scenes.db updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
