"""The measurements of every climber but ``a`` stay out of the tracked code: ``bvr_datasets/peter/gt/shape.py`` reads
them from a local file git ignores, and stops before any fit, naming the file and its format, when they are missing.
The climber ``c`` and its numbers are made up."""

from __future__ import annotations

import pytest

from bvr_datasets.peter.gt import shape


def test_a_private_climber_without_the_local_file_stops_and_names_it(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(shape, "LOCAL", tmp_path / "climbers.local.toml")
    with pytest.raises(LookupError, match="climbers.local.toml") as error:
        shape.measured("b")
    assert "[b]\nheight_m = <metres>\nmass_kg = <kilograms>" in str(error.value)


def test_the_local_file_gives_a_climber_their_measurements(tmp_path, monkeypatch):
    local = tmp_path / "climbers.local.toml"
    monkeypatch.setattr(shape, "LOCAL", local)
    local.write_text("[c]\nheight_m = 1.7\nmass_kg = 60.5\n")
    assert shape.measured("c") == (1.7, 60.5)
    with pytest.raises(LookupError):
        shape.measured("b")
    local.write_text("[c]\nheight_m = 1.7\n")
    with pytest.raises(LookupError):
        shape.measured("c")
