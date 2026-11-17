"""The example scripts (examples/): each runs offline and prints the output stored in examples/expected/."""
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted(p.stem for p in (ROOT / "examples").glob("*.py"))
EXACT = pytest.mark.skipif(sys.version_info < (3, 12), reason="float sums differ before Python 3.12 (see tests/test_golden.py)")


def test_every_example_has_an_expected_output():
    assert EXAMPLES == sorted(p.stem for p in (ROOT / "examples" / "expected").glob("*.txt"))
    assert {"quickstart", "two_designs_one_mission", "record_and_view_trace", "fit_span_law"} <= set(EXAMPLES)


@EXACT
@pytest.mark.parametrize("name", EXAMPLES)
def test_example_prints_its_expected_output(name, tmp_path, monkeypatch, capsys):
    argv = [f"{name}.py"] + ([str(tmp_path / "traces")] if name == "record_and_view_trace" else [])
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(ROOT / "examples" / f"{name}.py"), run_name="__main__")
    out = capsys.readouterr().out.replace(str(tmp_path / "traces"), "<output folder>")
    assert out == (ROOT / "examples" / "expected" / f"{name}.txt").read_text()
    assert "What to expect" in out or name == "compare_designs"
