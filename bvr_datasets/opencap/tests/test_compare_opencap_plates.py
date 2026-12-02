"""The plate comparison's summary rows.

Counts are summed, metrics averaged, and a run whose every clip has an uncertain sync
still writes its summary.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bvr import paths
from bvr_datasets.opencap import compare_opencap_plates


@pytest.fixture
def run(tmp_path: Path, monkeypatch) -> Path:
    """A run root of three clips whose series and metrics are stood in for.

    The clips' files are not read.
    """
    clips = {
        "subject2_walking1": ("walking", "subject2", 10.0),
        "subject3_walking1": ("walking", "subject3", 30.0),
        "subject3_squats1": ("squats", "subject3", 20.0),
    }

    for clip in clips:
        (tmp_path / "run" / clip / Path(paths.KINDYN_1).parent).mkdir(parents=True)
        (
            tmp_path
            / "run"
            / clip
            / Path(paths.KINDYN_1).with_name("estimated_forces.npz")
        ).touch()

    def series(clip: Path, run_dir: Path) -> dict:
        kind, subject, frames = clips[clip.name]
        return {
            "clip": clip.name,
            "type": kind,
            "subject": subject,
            "frames": frames,
            "sync_uncertain": False,
        }

    def metrics(series: dict) -> dict:
        names = ("MAE V [%BW]", "r V", "CoP hip-aligned [mm]", "stance F1")
        return {"stance frames": series["frames"], **dict.fromkeys(names, 1.0)}

    monkeypatch.setattr(compare_opencap_plates, "clip_series", series)
    monkeypatch.setattr(compare_opencap_plates, "clip_metrics", metrics)
    return tmp_path / "run"


def rows(run: Path) -> dict:
    """Return the summary rows that the comparison wrote.

    Args:
        run: The run root.
    """
    with np.load(run / "_plates" / "metrics.npz", allow_pickle=True) as saved:
        return saved["rows"].item()


def test_the_pooled_rows_sum_the_stance_frames(run: Path) -> None:
    assert compare_opencap_plates.main(["--save-dir", str(run)]) == 0
    assert rows(run)["ALL (mean of clips)"]["stance frames"] == 60.0
    assert rows(run)["ALL (mean of activities)"]["stance frames"] == 60.0
    assert rows(run)["ALL (mean of clips)"]["MAE V [%BW]"] == 1.0


def test_a_run_whose_every_sync_is_uncertain_writes_its_summary(
    run: Path, monkeypatch
) -> None:
    series = compare_opencap_plates.clip_series
    monkeypatch.setattr(
        compare_opencap_plates,
        "clip_series",
        lambda *a: {**series(*a), "sync_uncertain": True},
    )

    assert compare_opencap_plates.main(["--save-dir", str(run)]) == 0
    assert list(rows(run)) == ["sync uncertain, excluded above"]
    assert rows(run)["sync uncertain, excluded above"]["stance frames"] == 60.0
