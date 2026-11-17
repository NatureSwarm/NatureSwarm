"""``natureswarm report``, ``natureswarm run --trace`` and ``natureswarm render``: reading results and watching runs."""
import json
import shutil

import pytest

from natureswarm import cli, report, run_natureenv, run_rescue
from natureswarm.viz import render, schema


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Twelve model-free episodes: two designs, two team sizes, three seeds, stored as an experiment stores them."""
    out = tmp_path_factory.mktemp("results")
    for design in ("coordinator", "natureswarm-neighbour"):
        for n in (8, 16):
            for seed in (0, 1, 2):
                rec = run_rescue(design, seed=seed, world="simple", n_drones=n)
                rec["cell"] = f"simple-{n}"
                p = out / "classic" / rec["cell"] / design / f"s{seed}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(rec))
    (out / "summary.csv").write_text("not an episode\n")
    return out


def test_the_report_reads_every_episode_and_gives_means_by_cell_and_design(results):
    recs = report.load(results)
    table = report.score_table(recs)
    assert len(recs) == 12 and set(table) == {("classic", "simple-8"), ("classic", "simple-16")}
    mean, n = table[("classic", "simple-16")]["natureswarm-neighbour"]
    by_hand = [r["score"] for r in recs if r["cell"] == "simple-16" and r["design"] == "natureswarm-neighbour"]
    assert n == 3 and mean == pytest.approx(sum(by_hand) / 3)
    row = table[("classic", "simple-8")]
    assert report.advantage(row) == pytest.approx(row["coordinator"][0] - row["natureswarm-neighbour"][0])


def test_the_design_table_counts_calls_and_orders(results):
    rows = {r["design"]: r for r in report.design_table(report.load(results))}
    assert rows["coordinator"]["episodes"] == 6 and rows["coordinator"]["orders_per_call"] > 1
    assert rows["natureswarm-neighbour"]["calls_per_episode"] > rows["coordinator"]["calls_per_episode"]
    assert rows["coordinator"]["cost_usd_per_episode"] == 0.0            # model-free: nothing is charged


def test_a_comparison_is_paired_and_its_interval_holds_the_difference(results):
    recs = report.load(results)
    c = report.compare(recs, "natureswarm-neighbour", "coordinator")
    assert (c["pairs"], c["seeds"], c["cells"]) == (6, 3, 2)
    assert c["a_higher"] + c["b_higher"] + c["equal"] == 6
    assert c["ci95"][0] <= c["difference"] <= c["ci95"][1]
    assert report.compare(recs, "coordinator", "natureswarm-neighbour")["difference"] == pytest.approx(-c["difference"])
    with pytest.raises(ValueError):
        report.compare(recs, "bee", "coordinator")


def test_foraging_scores_are_divided_by_the_best_of_the_directory(tmp_path):
    for design in ("ant", "solitary"):
        rec = run_natureenv("trail-static", design, seed=0)
        (tmp_path / f"{design}.json").write_text(json.dumps(rec))
    recs = report.load(tmp_path)
    assert max(r["value"] for r in recs) == 1.0 and all(0 < r["value"] <= 1 for r in recs)
    assert {r["cell"] for r in recs} == {"trail-static"}


def test_the_report_command_prints_tables_and_writes_json(results, tmp_path, capsys):
    out = tmp_path / "report.json"
    assert cli.main(["report", str(results), "--compare", "natureswarm-neighbour", "coordinator", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "12 episodes" in text and "coordinator advantage" in text and "95% interval" in text
    assert "not results of the paper" in text
    saved = json.loads(out.read_text())
    assert saved["episodes"] == 12 and len(saved["scores"]) == 4 and len(saved["comparisons"]) == 1
    assert cli.main(["report", str(tmp_path / "nothing-here")]) == 2


def test_a_run_writes_its_trace(tmp_path, capsys):
    t = tmp_path / "rescue.json"
    assert cli.main(["run", "rescue", "--design", "natureswarm-neighbour-fade10", "--world", "simple", "--drones", "16",
                     "--without", "searched-cells", "--trace", str(t)]) == 0
    tr = json.loads(t.read_text())
    schema.validate(tr)
    assert tr["meta"]["n_agents"] == 16 and "without the record of searched cells" in tr["meta"]["design"]
    b = tmp_path / "birds.json"
    assert cli.main(["run", "natureenv", "--mission", "migrate-f30-hawks", "--design", "coordinator", "--trace", str(b)]) == 0
    tr = json.loads(b.read_text())
    schema.validate(tr)
    assert tr["meta"]["design"] == "coordinator" and tr["meta"]["policy"] == "classic"
    assert cli.main(["run", "natureenv", "--mission", "nest-k12-rival", "--design", "bee", "--trace", str(b)]) == 2
    assert cli.main(["run", "rescue", "--mission", "rescue-basefail", "--trace", str(b)]) == 2
    assert "district worlds" in capsys.readouterr().out


def test_modules_are_listed_and_refused_where_they_do_not_apply(capsys):
    assert cli.main(["designs", "--modules"]) == 0
    assert "searched-cells" in capsys.readouterr().out
    assert cli.main(["run", "rescue", "--design", "coordinator", "--without", "status"]) == 2
    assert cli.main(["run", "natureenv", "--design", "natureswarm", "--without", "status"]) == 2


def test_render_says_what_is_missing_or_writes_the_file(tmp_path, capsys):
    t = tmp_path / "birds.json"
    assert cli.main(["record", "birds", "--agents", "10", "-o", str(t)]) == 0
    assert cli.main(["render", str(t), "-o", str(tmp_path / "x.txt")]) == 2
    assert cli.main(["render", str(tmp_path / "none.json"), "-o", str(tmp_path / "x.gif")]) == 2
    capsys.readouterr()
    tools = cli.viewer_dir() / "tools"
    lacking = render.missing(False, tools)
    code = cli.main(["render", str(t), "-o", str(tmp_path / "still.png")])
    if lacking:                                    # the optional tools are not installed: a clear message, exit 3
        assert code == 3 and "optional tool" in capsys.readouterr().out
    else:
        assert code == 0 and (tmp_path / "still.png").stat().st_size > 10_000
        if shutil.which("ffmpeg"):
            assert cli.main(["render", str(t), "-o", str(tmp_path / "ep.gif"), "--fps", "4", "--width", "320"]) == 0
            assert (tmp_path / "ep.gif").read_bytes()[:4] == b"GIF8"
