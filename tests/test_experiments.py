"""Every experiment script runs offline in its smoke mode, resumes from its stored episodes and writes its tables."""
import csv
import json
import runpy
import sys
from pathlib import Path

import pytest

from natureswarm import experiments as X
from natureswarm.experiments import common as C
from natureswarm.experiments import natureenv_grid, span_law, team_evolution
from natureswarm.rescueenv import evo_regimes as E

ROOT = Path(__file__).resolve().parents[1]
# name -> extra arguments that keep the smoke run short in the test suite
SMOKE = {
    "natureenv-grid": ["--missions", "nest-k4-static,forage-patchy,migrate-f30"],
    "rescue-scaling": ["--sizes", "8,16", "--designs", "coordinator,response-threshold,natureswarm-neighbour"],
    "hub-failures": ["--missions", "rescue-basefail,rescue-clustered,nest-k7-liars,trail-block-early"],
    "realtime": ["--designs", "coordinator,response-threshold,natureswarm-neighbour-fade10"],
    "adaptive": ["--sizes", "8,16", "--designs", "coordinator,natureswarm-adaptive"],
    "span-law": [],
    "padding-planner": ["--kinds", "neutral", "--sizes", "8,16", "--designs", "coordinator,planner-tool-coordinator,greedy-planner"],
    "coupled-districts": ["--coupling", "0.75", "--designs", "coordinator,response-threshold,natureswarm-adaptive,district-planner"],
    "text-task": [],
    "team-evolution": ["--population", "4", "--heldout-seeds", "200"],
    "natureenv-hard": ["--missions", "nest-k12-rival,trail-maze,migrate-f30-barrier", "--designs", "coordinator,bee,natureswarm"],
}


def test_eleven_experiments_are_registered_with_letters():
    assert list(X.EXPERIMENTS) == list(SMOKE) and sorted(X.LETTERS) == list("abcdefghijk")
    assert X.resolve("b") == X.resolve("rescue_scaling") == "rescue-scaling"
    with pytest.raises(KeyError):
        X.resolve("z")


@pytest.mark.parametrize("name", [n for n in SMOKE if n != "span-law"])
def test_smoke_run_writes_episodes_and_a_summary_and_resumes(name, tmp_path, capsys):
    out = tmp_path / name
    assert X.main_of(name)(["--smoke", "--quiet", "--out", str(out)] + SMOKE[name]) == 0
    text = capsys.readouterr().out
    assert "NOT results of the paper" in text
    episodes = sorted(out.rglob("s*.json"))
    assert episodes and all(0.0 <= json.loads(p.read_text())["score"] for p in episodes[:5])
    stamps = {p: p.stat().st_mtime_ns for p in episodes}
    assert X.main_of(name)(["--smoke", "--quiet", "--out", str(out)] + SMOKE[name]) == 0        # resume: nothing reruns
    assert {p: p.stat().st_mtime_ns for p in sorted(out.rglob("s*.json"))} == stamps
    assert "0 failed" in capsys.readouterr().out or name == "team-evolution"
    if name != "team-evolution":
        rows = list(csv.DictReader(open(next(out.rglob("summary.csv")))))
        assert rows and all(int(r["episodes"]) >= 1 for r in rows)
        eps = list(csv.DictReader(open(out / "episodes.csv")))
        assert len(eps) == len(episodes) and {"model", "cell", "design", "seed", "score"} <= set(eps[0])


def test_plan_lists_the_paper_grid_without_running(tmp_path, capsys):
    assert X.main_of("rescue-scaling")(["--plan", "--out", str(tmp_path / "x")]) == 0
    text = capsys.readouterr().out
    assert "720 episodes planned" in text and not (tmp_path / "x").exists()         # 3 models x 2 worlds x 5 sizes x 8 designs x 3 seeds
    assert X.main_of("natureenv-grid")(["--plan", "--out", str(tmp_path / "x")]) == 0
    assert "3456 episodes planned" in capsys.readouterr().out                       # 8 models x 24 missions x 6 designs x 3 seeds
    assert X.main_of("text-task")(["--plan", "--models", "gemini-2.5-flash-lite", "--sizes", "64", "--out", str(tmp_path / "x")]) == 0
    assert "30 episodes planned" in capsys.readouterr().out                         # 6 instances x 5 designs, one team of 64


def test_span_law_on_the_paper_points(tmp_path, capsys):
    assert span_law.main(["--out", str(tmp_path / "law")]) == 0
    text = capsys.readouterr().out
    assert "12 of 14 larger teams inside the interval" in text and "Gemini 4 Argon" in text
    rows = json.loads((tmp_path / "law" / "span_law_paper_points.json").read_text())
    assert len(rows) == 7 and {r["model"] for r in rows} >= {"Llama 4 Maverick", "gpt-oss 20B"}


def test_span_law_from_episode_files(tmp_path, capsys):
    runs = tmp_path / "runs"
    for model, slope in (("m-a", 0.05), ("m-b", 0.0)):
        for w in ("simple", "complex"):
            for n in (8, 16, 32, 64, 128):
                for s in (0, 1, 2):
                    for design, score in (("coordinator", 0.8 - slope * (n.bit_length() - 4) + 0.01 * s),
                                          ("response-threshold", 0.7), ("bee", 0.5), ("natureswarm", 0.6)):
                        p = runs / model / f"{w}-{n}" / design / f"s{s}.json"
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(json.dumps({"env": "rescueenv", "world": w, "n_drones": n, "coupling": 0.0, "design": design,
                                                 "model": model, "seed": s, "score": score}))
    assert span_law.main(["--runs", str(runs), "--boot", "100", "--out", str(tmp_path / "law")]) == 0
    rows = {r["model"]: r for r in json.loads((tmp_path / "law" / "span_law.json").read_text())}
    assert rows["m-a"]["D8"] == pytest.approx(0.11) and rows["m-a"]["beta"] == pytest.approx(0.05)
    assert rows["m-a"]["n_star"] == "36.8" and rows["m-b"]["n_star"] == "beyond 128"
    assert [t["n"] for t in rows["m-a"]["tests"]] == [64, 128] and all(t["inside"] for t in rows["m-a"]["tests"])
    cur = span_law.curves(span_law.load(runs), "m-a")
    assert cur[("simple", 8, 0)] == (pytest.approx(0.8), 0.7)                        # the best decentralized design per cell


def test_natureenv_normalization_uses_the_first_designs_as_the_scale():
    recs = [{"family": "forage", "mission": "m", "seed": 0, "design": "coordinator", "result": {"food": 40.0}},
            {"family": "forage", "mission": "m", "seed": 0, "design": "bee", "result": {"food": 50.0}},
            {"family": "forage", "mission": "m", "seed": 0, "design": "natureswarm", "result": {"food": 60.0}},
            {"family": "compete", "mission": "c", "seed": 0, "design": "bee", "result": {"food": 9.0, "share": 0.6}},
            {"family": "nest", "mission": "n", "seed": 0, "design": "bee", "result": {"score": 0.9}}]
    assert [r["norm"] for r in natureenv_grid.normalize(recs)] == pytest.approx([0.8, 1.0, 1.2, 0.6, 0.9])


def test_evolution_line_is_the_registered_procedure(tmp_path):
    ev = team_evolution.Evaluator("classic", tmp_path, None, parallel=1)
    hist = team_evolution.evolve_line(ev, "R0", 0, pop_size=4, generations=2, seeds_per_gen=1, quiet=True)
    ev.pool.shutdown(wait=True)
    rng = E.line_rng("R0", 0)
    pop = E.initial_population(rng, 4)
    assert sorted(E.key(g) for g in pop) == sorted(p["key"] for p in hist[0]["population"])
    assert hist[0]["seeds"] == E.train_seeds("R0", 0, 0, 1) and hist[1]["seeds"] == E.train_seeds("R0", 0, 1, 1)
    fit = [p["fitness"] for p in hist[0]["population"]]
    assert fit == sorted(fit, reverse=True)                                           # ranked by fitness
    survivors = [p["key"] for p in hist[0]["population"][:2]]
    assert all(k in [p["key"] for p in hist[1]["population"]] for k in survivors)     # the best half survives
    assert json.loads((tmp_path / "classic" / "R0" / "line0.json").read_text()) == json.loads(json.dumps(hist))
    assert team_evolution.describe(E.NAMED["mosaic"]) == "NatureSwarm, network-wide sharing (no fading; coverage, status, verify, pairing)"
    assert team_evolution.describe(dict(E.NAMED["mosaic"], mos_relay="contact", mos_fade=10)).startswith(
        "NatureSwarm, neighbour sharing (reports fade after 10 time steps")
    assert team_evolution.describe(E.NAMED["coordinator"]) == "coordinator"


def test_helpers():
    assert C.seeds_arg("0-2") == [0, 1, 2] and C.seeds_arg("0,3,600-601") == [0, 3, 600, 601]
    assert C.ints_arg("8,16") == [8, 16] and C.strs_arg("a,,b") == ["a", "b"]
    assert C.mean([1.0, None, 3.0, float("nan")]) == 2.0


@pytest.mark.parametrize("script", sorted(p.name for p in (ROOT / "scripts").glob("*.py")))
def test_scripts_folder_wraps_the_experiments(script, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [script, "--plan", "--smoke", "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(ROOT / "scripts" / script), run_name="__main__")
    assert e.value.code == 0
    assert capsys.readouterr().out.strip()


def test_an_experiment_with_a_model_goes_through_the_client_and_respects_the_spend_cap(tmp_path, monkeypatch, capsys):
    """The --models path with a fake client: prompts go out, labelled replies come back, costs are counted."""
    import re

    from natureswarm import llm

    def reply(model, system, user):
        ids = re.findall(r"^DRONE (\d+): <option number", user, flags=re.M)
        return "\n".join(f"DRONE {i}: 1" for i in ids) if ids else "Search first.\nSIGNAL: 5\nDECISION: 1"
    fake = llm.FakeLLM(reply)
    monkeypatch.setattr(C, "make_client", lambda models, concurrency=48: fake)
    out = tmp_path / "with-model"
    argv = ["--models", "gemini-2.5-flash-lite", "--sizes", "8", "--worlds", "simple", "--seeds", "0,1", "--quiet",
            "--designs", "coordinator,response-threshold", "--out", str(out)]
    assert X.main_of("rescue-scaling")(argv) == 0
    text = capsys.readouterr().out
    assert "NOT results" not in text and "API spend on uncached calls US$" in text and "4 episodes" in text
    rec = json.loads((out / "gemini-2.5-flash-lite" / "simple-8" / "response-threshold" / "s0.json").read_text())
    assert rec["model"] == "gemini-2.5-flash-lite" and rec["llm"]["calls"] > 0 and rec["llm"]["cost_usd"] > 0 and "policy" not in rec
    assert len(fake.calls) > 0 and {c["model"] for c in fake.calls} == {"gemini-2.5-flash-lite"}
    out2 = tmp_path / "capped"
    assert X.main_of("rescue-scaling")(argv[:-1] + [str(out2), "--max-spend", "0.000001", "--parallel", "1"]) == 0
    text = capsys.readouterr().out
    assert "stopped by --max-spend" in text and len(list(out2.rglob("s*.json"))) == 1
