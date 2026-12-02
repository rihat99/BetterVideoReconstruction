"""``bvr.stages.track_sam3``: a prompts file is read as written, and a key the stage does not read is refused."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bvr.stages import track_sam3


def test_a_misspelled_prompt_key_is_refused(tmp_path: Path) -> None:
    prompts, settings = (
        tmp_path / "prompts.json",
        {"prompts": str(tmp_path / "prompts.json"), "text": "person"},
    )
    entries = [
        {"label": "climber", "text": "person", "top_k": 1},
        {"points": {"positive": [[1, 2]], "negative": []}},
    ]
    prompts.write_text(json.dumps(entries))
    assert track_sam3._prompts(settings) == entries

    prompts.write_text(json.dumps([{"text": "person", "topk": 1}]))
    with pytest.raises(ValueError, match="unknown key.* topk"):
        track_sam3._prompts(settings)
    prompts.write_text(
        json.dumps([{"points": {"positive": [[1, 2]], "negatives": [[3, 4]]}}])
    )
    with pytest.raises(ValueError, match="unknown key.* negatives"):
        track_sam3._prompts(settings)
