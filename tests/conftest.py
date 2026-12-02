"""Put the repository first on the path and share one body between tests.

The repository's namespace modules win over similarly named site packages, and every
body test shares the pipeline's body.
"""

from __future__ import annotations

import sys
from pathlib import Path

import better_human as bh
import pytest

# The repository's modules win over similarly named site packages.
REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT in sys.path:
    sys.path.remove(REPO_ROOT)
sys.path.insert(0, REPO_ROOT)


@pytest.fixture(scope="session")
def human() -> bh.HumanModel:
    """Load the pipeline's body on the CPU, once per session.

    A load takes most of a body test's time.
    """
    from bvr import body  # after the path above

    return body.load("cpu")
