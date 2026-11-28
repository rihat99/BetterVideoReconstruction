"""Make repository namespace modules win over similarly named site packages; the body every body test shares."""

from __future__ import annotations

import sys
from pathlib import Path

import better_human as bh
import pytest

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT in sys.path:
    sys.path.remove(REPO_ROOT)
sys.path.insert(0, REPO_ROOT)


@pytest.fixture(scope="session")
def human() -> bh.HumanModel:
    """The pipeline's body on the CPU, loaded once: a load takes most of a body test's time."""
    from bvr import body  # after the path above

    return body.load("cpu")
