"""The ported environments reproduce the original code's episodes exactly (see tests/golden_cases.py).

The fast suite replays every fifth pinned episode and every text-task episode; the others carry the marker ``slow``
(run all of them with ``python -m pytest -m "slow or not slow" tests/test_golden.py``).

The digests hold on Python 3.12 and later. The original runs used Python 3.13; since Python 3.12 the built-in sum()
of floats is compensated, so on Python 3.10 and 3.11 sums differ in their last digits, and with them some scores and,
through thresholds, some decisions. On those versions the comparison is skipped: the package runs, but its episodes
are not bit for bit those of the paper.
"""
import json
import sys
from pathlib import Path

import pytest

import golden_cases as G

DIGESTS = json.loads((Path(__file__).parent / "golden" / "episodes.json").read_text())
NS = G.load()
CASES = dict(G.cases(NS))
NAMES = list(CASES)
FAST = {n for i, n in enumerate(NAMES) if i % 5 == 0 or n.startswith("text/")}


def test_the_pinned_set_is_the_set_of_cases():
    assert set(DIGESTS) == set(NAMES) and len(NAMES) == 660


EXACT = pytest.mark.skipif(sys.version_info < (3, 12), reason="float sums differ before Python 3.12 (see the module docstring)")


@EXACT
@pytest.mark.parametrize("name", [pytest.param(n, marks=() if n in FAST else pytest.mark.slow) for n in NAMES])
def test_episode_is_identical_to_the_original_code(name):
    assert G.digest(CASES[name]()) == DIGESTS[name]
