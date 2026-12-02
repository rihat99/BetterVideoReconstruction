"""`bvr.stages.track_sam3`: a prompts file is read as written.

A key the stage does not read is refused.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bvr.stages import track_sam3


def test_a_misspelled_prompt_key_is_refused(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.json"
    settings = {"prompts": str(tmp_path / "prompts.json"), "text": "person"}

    # A file of known keys is read as written.
    entries = [
        {"label": "climber", "text": "person", "top_k": 1},
        {"points": {"positive": [[1, 2]], "negative": []}},
    ]
    prompts.write_text(json.dumps(entries))
    assert track_sam3._prompts(settings) == entries

    # A misspelled key, of a text prompt or of a point prompt, is refused.
    prompts.write_text(json.dumps([{"text": "person", "topk": 1}]))
    with pytest.raises(ValueError, match="unknown key.* topk"):
        track_sam3._prompts(settings)

    prompts.write_text(
        json.dumps([{"points": {"positive": [[1, 2]], "negatives": [[3, 4]]}}])
    )
    with pytest.raises(ValueError, match="unknown key.* negatives"):
        track_sam3._prompts(settings)
