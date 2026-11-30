"""The command line (natureswarm/cli.py): listings, single episodes, the trace recorder and the viewer's server."""
import json
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

from natureswarm import __version__, cli

ROOT = Path(__file__).resolve().parents[1]


def run(capsys, *argv):
    code = cli.main(list(argv))
    return code, capsys.readouterr().out


def test_module_entry_point_and_version():
    out = subprocess.run([sys.executable, "-m", "natureswarm", "--version"], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0 and out.stdout.strip() == f"natureswarm {__version__}"
    out = subprocess.run([sys.executable, "-m", "natureswarm"], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0 and "natureswarm experiment rescue-scaling --smoke" in out.stdout


def test_designs_lists_paper_names_with_their_code_names(capsys):
    code, out = run(capsys, "designs")
    assert code == 0
    for text in ("natureswarm-neighbour", "NatureSwarm, network-wide sharing", "response-threshold drones", "RescueEnv, districts: roost-v1",
                 "NatureEnv: hierarchy", "coordinator with the planner tool", "Aliases:"):
        assert text in out
    code, out = run(capsys, "designs", "--json")
    rows = json.loads(out)
    assert {r["name"] for r in rows} >= {"coordinator", "natureswarm", "natureswarm-adaptive", "shared-board"}


def test_missions_and_experiments(capsys):
    code, out = run(capsys, "missions")
    assert code == 0 and "nest-k7-static" in out and "rescue-basefail" in out and "1024" in out and "silent base" in out
    code, out = run(capsys, "experiments")
    assert code == 0 and all(f"({c})" in out for c in "abcdefghijk") and "team-evolution" in out
    code, out = run(capsys, "experiment", "no-such-experiment")
    assert code == 2 and "unknown experiment" in out


@pytest.mark.parametrize("argv,expect", [
    (["run", "rescue", "--design", "natureswarm", "--mission", "rescue-basefail", "--seed", "3"],
     ["NatureSwarm, network-wide sharing | rescue-basefail, 8 drones | model classic | seed 3", "victims rescued:", "natureswarm-rule"]),
    (["run", "rescue", "--design", "response-threshold", "--world", "simple", "--drones", "16"],
     ["response-threshold drones | simple world, 16 drones", "threshold-rule"]),
    (["run", "rescue", "--design", "coordinator", "--realtime", "realistic", "--drones", "16"], ["rt-clustered world, 16 drones"]),
    (["run", "natureenv", "--mission", "migrate-f30-hawks", "--design", "flock"], ["flock | migrate-f30-hawks", "score:"]),
    (["run", "natureenv", "--mission", "forage-patchy", "--design", "ant"], ["units of food"]),
    (["run", "text", "--design", "neighbour-exchange", "--agents", "8"], ["neighbour exchange | text task, 8 agents", "cases answered correctly:"]),
])
def test_run_one_episode_offline(capsys, argv, expect):
    code, out = run(capsys, *argv)
    assert code == 0
    for text in expect:
        assert text in out


def test_run_writes_the_record_and_refuses_a_design_that_is_not_there(capsys, tmp_path):
    p = tmp_path / "rec" / "episode.json"
    code, out = run(capsys, "run", "rescue", "--design", "coordinator", "--mission", "rescue-clustered", "--json", str(p))
    rec = json.loads(p.read_text())
    assert code == 0 and rec["design"] == "coordinator" and rec["env"] == "rescueenv" and 0 <= rec["score"] <= 1
    assert rec["result"]["victims"] == 18 and len(rec["result"]["curve"]) == 60
    code, out = run(capsys, "run", "rescue", "--design", "shared-board", "--mission", "rescue-clustered")
    assert code == 2 and "does not run in this test bed" in out


def test_record_writes_a_trace_for_an_animal_scene_and_for_a_rescue(capsys, tmp_path):
    p = tmp_path / "t" / "birds.json"
    code, out = run(capsys, "record", "birds", "--seed", "1", "--agents", "12", "-o", str(p))
    tr = json.loads(p.read_text())
    assert code == 0 and "wrote" in out and tr["meta"]["scene"] == "birds" and tr["meta"]["n_agents"] == 12 and tr["meta"]["seed"] == 1
    code, out = run(capsys, "record", "rescue", "--drones", "16", "-o", str(tmp_path / "r.json"))
    tr = json.loads((tmp_path / "r.json").read_text())
    assert code == 0 and "wrote" in out and tr["meta"]["scene"] == "rescue" and tr["meta"]["n_agents"] == 16


def test_viewer_server_serves_the_page_the_examples_and_local_traces(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"schema": "natureswarm.trace/1", "which": "a"}))
    b.write_text(json.dumps({"schema": "natureswarm.trace/1", "which": "b"}))
    srv = cli.make_server(cli.viewer_dir(), [str(a), str(b)])
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        def get(path):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/{path}", timeout=10) as r:
                return r.read().decode()
        assert "NatureSwarm episode viewer" in get("index.html")
        assert "NatureSwarmPlayer" in get("js/natureswarm-player.js")
        files = [f for e in json.loads(get("traces/index.json"))["episodes"] for f in e["traces"]]
        assert {"traces/bees.json", "traces/ants.json", "traces/birds.json", "traces/rescue_natureswarm_32.json"} <= set(files)
        assert json.loads(get("local/0.json"))["which"] == "a" and json.loads(get("local/1.json?x=1"))["which"] == "b"
    finally:
        srv.shutdown()
        srv.server_close()
    assert cli.viewer_url("127.0.0.1", port, 2) == f"http://127.0.0.1:{port}/index.html?trace=local/0.json&compare=local/1.json"
    assert cli.viewer_url("127.0.0.1", port, 0).endswith("/index.html")


def test_view_refuses_missing_files_and_more_than_two_traces(capsys, tmp_path):
    code, out = run(capsys, "view", str(tmp_path / "missing.json"), "--no-browser")
    assert code == 2 and "no such file" in out
    code, out = run(capsys, "view", "a", "b", "c", "--no-browser")
    assert code == 2 and "two to compare" in out
    assert cli.viewer_dir().name == "viewer"
    with pytest.raises(FileNotFoundError):
        cli.viewer_dir(str(tmp_path / "nowhere"))
