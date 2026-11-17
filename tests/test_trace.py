"""The trace recorder (natureswarm/viz/trace.py), the schema check and the traces bundled with the viewer."""
import copy
import json
import sys
from pathlib import Path

import pytest

from natureswarm.viz import schema, trace

VIEWER = Path(__file__).resolve().parents[1] / "viewer"
SCENES = ["bees", "ants", "birds"]


@pytest.fixture(scope="module")
def traces():
    return {s: trace.record(s, seed=0, agents=24) for s in SCENES}


@pytest.mark.parametrize("scene", SCENES)
def test_recorded_traces_follow_the_schema(traces, scene):
    tr = traces[scene]
    assert schema.validate(tr) == []
    m = tr["meta"]
    assert tr["schema"] == schema.SCHEMA == trace.SCHEMA == "natureswarm.trace/1"
    assert m["env"] == "natureenv" and m["policy"] == "classic" and m["scene"] == scene and m["seed"] == 0
    assert m["n_agents"] == 24 and m["mission"] == trace.DEFAULTS[scene][0]
    assert all(len(f["agents"]) == 24 for f in tr["frames"])
    once = json.loads(json.dumps(tr))                               # plain JSON: a round trip changes nothing more
    assert json.loads(json.dumps(once)) == once and once["frames"][0]["agents"] == tr["frames"][0]["agents"]


@pytest.mark.parametrize("scene", SCENES)
def test_recording_is_deterministic_and_the_bundled_examples_are_these_recordings(traces, scene):
    assert trace.record(scene, seed=0, agents=24) == traces[scene]
    if sys.version_info < (3, 12):
        pytest.skip("the bundled traces were recorded on Python 3.13; float sums differ before Python 3.12")
    bundled = json.loads((VIEWER / "traces" / f"{scene}.json").read_text())
    assert bundled == json.loads(json.dumps(traces[scene]))


def test_scene_contents(traces):
    bees, ants, birds = traces["bees"], traces["ants"], traces["birds"]
    assert bees["meta"]["design"] == "bee" and {s["kind"] for s in bees["frames"][0]["sites"]} == {"cavity"}
    assert any(m["kind"] == "dance" for f in bees["frames"] for m in f["marks"])
    assert bees["meta"]["outcome"]["chosen"] is not None and any(f["events"] for f in bees["frames"])
    assert ants["meta"]["design"] == "ant" and len(ants["frames"]) == ants["meta"]["ticks"] == 72
    assert {m["kind"] for f in ants["frames"] for m in f["marks"]} == {"trail"} and len(ants["meta"]["static"]["routes"]) == 3
    assert ants["frames"][-1]["score"]["done"] == ants["meta"]["outcome"]["food"] > 0
    assert birds["meta"]["design"] == "flock" and birds["frames"][0]["t"] == 0
    assert {s["kind"] for s in birds["frames"][0]["sites"]} == {"goal", "hawk"}
    assert birds["frames"][-1]["score"]["done"] == birds["meta"]["outcome"]["arrived"]
    assert all(len(link) == 2 for f in birds["frames"] for link in f["links"])


def test_other_seeds_missions_and_team_sizes():
    a = trace.record_bees("nest-k4-static", seed=3, n_agents=10)
    b = trace.record_ants("trail-block", seed=1, n_agents=12)
    c = trace.record_birds("migrate-f10", seed=2, n_agents=16)
    for tr, n in ((a, 10), (b, 12), (c, 16)):
        assert schema.validate(tr) == [] and tr["meta"]["n_agents"] == n
    assert any("blocked" in e for f in b["frames"] for e in f["events"])


def test_the_rescue_recorder_records_an_episode_exactly():
    tr = trace.record_rescue("natureswarm-neighbour-fade10", "simple", 16, 600)
    assert schema.validate(tr) == [] and tr["meta"]["scene"] == "rescue" and tr["meta"]["policy"] == "classic"
    assert tr == trace.record("rescue", seed=600, design="natureswarm-neighbour-fade10", world="simple", drones=16)
    assert trace.RECORDERS["rescue"] is trace.record_rescue and "note" not in tr["meta"]
    last, out = tr["frames"][-1], tr["meta"]["outcome"]
    assert last["score"]["done"] == out["rescued"] and last["score"]["total"] == out["victims"]
    assert sum(s["value"] for s in last["sites"]) == out["victims"]
    assert len(tr["frames"]) == tr["meta"]["ticks"] // 2 + 1 and all(len(f["agents"]) == 16 for f in tr["frames"])
    fire = tr["meta"]["static"]["fire"]
    assert len(fire["ign"]) == fire["w"] * fire["h"]
    # a design without a model-free policy in district worlds says so
    assert "drawn at random" in trace.record_rescue("coordinator", "simple", 16, 600)["meta"]["note"]


def test_a_stored_rescue_episode_becomes_a_trace_with_the_stored_totals():
    from natureswarm import run_rescue
    rec = run_rescue("natureswarm-neighbour-fade10", world="simple", n_drones=16, seed=600, keep_trace=True)
    tr = trace.record_rescue_stored(json.loads(json.dumps(rec)))
    # a stored episode keeps the positions after every second time step; the trace shows exactly those
    for k, row in enumerate(rec["result"]["trace"]):
        assert [(a["x"], a["y"]) for a in tr["frames"][k + 1]["agents"]] == [(p[0], p[1]) for p in row]
    exact = trace.record_rescue("natureswarm-neighbour-fade10", "simple", 16, 600)
    assert schema.validate(tr) == [] and tr["meta"]["outcome"] == exact["meta"]["outcome"]
    total = rec["result"]["victims"]
    for f, g in zip(tr["frames"], exact["frames"]):
        assert f["t"] == g["t"] and f["score"]["done"] == g["score"]["done"]            # totals per time step are the stored ones
        assert sum(s["value"] - s["waiting"] for s in f["sites"]) >= f["score"]["done"]  # rescued or lost, never more waiting than exist
    same = sum(a["waiting"] == b["waiting"] for f, g in zip(tr["frames"], exact["frames"]) for a, b in zip(f["sites"], g["sites"]))
    cells = sum(len(g["sites"]) for g in exact["frames"])
    assert same / cells > 0.85                       # which site a rescue belongs to is reconstructed, most states are exact
    assert tr["meta"]["reconstruction"]["victims_dead_stored"] == rec["result"]["dead"] and total == f["score"]["total"]
    with pytest.raises(ValueError, match="district world"):
        trace.record_rescue_stored(run_rescue("natureswarm", mission="rescue-basefail", seed=3, keep_trace=True))


def test_the_two_rule_recorders_say_what_they_are():
    flock = trace.record_flock("migrate-f30-hawks", seed=0, n_agents=24)
    demo = trace.record_flock_demo("migrate-f30-hawks", seed=0, n_agents=24)
    alone = trace.record_flock_demo("migrate-f30-hawks", seed=0, n_agents=24, social=False)
    for tr in (flock, demo, alone):
        assert schema.validate(tr) == [] and tr["meta"]["policy"] == "rule" and tr["meta"]["scene"] == "birds"
    assert flock["meta"]["design"] == "flock2-v1" and flock["meta"]["outcome"]["neighbours"] == 7
    assert demo["meta"]["design"] == "flock (three-rule model)" and alone["meta"]["design"] == "each bird alone"
    assert "not a design of the paper" in " ".join(trace.record_flock_demo.__doc__.split())
    assert any(f["links"] for f in demo["frames"]) and not any(f["links"] for f in alone["frames"])


def test_the_schema_check_names_what_is_wrong(traces):
    tr = copy.deepcopy(traces["birds"])
    tr["schema"] = "something/2"
    tr["meta"]["policy"] = "a model"
    del tr["frames"][3]["agents"][0]["state"]
    tr["frames"][5]["orders"] = [{"agent": 1, "to": [0, 0], "class": "excellent"}]
    tr["frames"][7]["t"] = -1
    problems = "\n".join(schema.validate(tr))
    for word in ("schema", "meta.policy", "frame 3: agent", "frame 5: order", "frame 7: t goes back"):
        assert word in problems
    with pytest.raises(ValueError, match="invalid trace"):
        schema.assert_valid(tr)
    assert schema.validate([]) == ["the trace is not an object"]
    ok = copy.deepcopy(traces["birds"])
    ok["meta"]["policy"] = "llm:gemini-2.5-flash-lite"
    ok["frames"][0]["orders"] = [{"agent": 1, "to": [1.5, 2], "class": "duplicate"}, {"agent": 2, "to": None, "class": None}]
    assert schema.assert_valid(ok) is ok


def test_the_viewer_folder_is_complete_and_needs_nothing_from_the_network():
    from natureswarm.viz import pack
    idx = json.loads((VIEWER / "traces" / "index.json").read_text())
    assert idx["schema"] == "natureswarm.trace-index/2" and len({e["id"] for e in idx["episodes"]}) == len(idx["episodes"])
    groups = {g["id"] for g in idx["groups"]}
    listed = sorted(Path(t).name for e in idx["episodes"] for t in e["traces"])
    assert listed == sorted(p.name for p in (VIEWER / "traces").glob("*.json") if p.name != "index.json")
    for e in idx["episodes"]:
        assert e["group"] in groups and e["name"] and e["about"] and 1 <= len(e["traces"]) <= 3
        assert (e.get("method") or next(g for g in idx["groups"] if g["id"] == e["group"])["method"])       # says how it was recorded
        assert ("command" in e) != ("source" in e)                   # recorded by this package, or says where it is from
        worlds = set()
        for t in e["traces"]:
            raw = json.loads((VIEWER / t).read_text())
            tr = pack.unpack(raw)
            assert schema.validate(tr) == [] and (not raw.get("packed") or pack.pack(tr) == raw), t
            worlds.add((tr["meta"]["env"], tr["meta"]["mission"], tr["meta"]["seed"]))
            if "command" in e:
                assert tr["meta"]["policy"] == "classic" and Path(t).name in e["command"]
        assert len(worlds) == 1, e["id"]                           # panels of one entry show the same world and seed
    assert [e["traces"] for e in idx["episodes"] if "command" in e] == [[f"traces/{n}.json"] for n in ("rescue_natureswarm_32", "bees", "ants", "birds")]
    if sys.version_info >= (3, 12):
        bundled = json.loads((VIEWER / "traces" / "rescue_natureswarm_32.json").read_text())
        assert bundled == json.loads(json.dumps(trace.record_rescue("natureswarm-neighbour-fade10", "simple", 32, 600)))
    html = (VIEWER / "index.html").read_text()
    for src in ('src="js/natureswarm-player.js"', 'src="js/trace-pack.js"', 'src="js/viewer.js"', 'href="css/viewer.css"'):
        assert src in html
    for f in ("index.html", "js/viewer.js", "js/natureswarm-player.js", "js/trace-pack.js", "css/viewer.css"):
        text = (VIEWER / f).read_text()
        assert "http://" not in text.replace("http://localhost", "") and "https://" not in text, f
    assert "NatureSwarmPlayer" in (VIEWER / "js" / "natureswarm-player.js").read_text()
    for control in ('id="play"', 'id="scrub"', 'id="speed"', 'id="file"', 'id="events"', 'id="meta"', 'id="list"', 'id="about"', 'id="method"'):
        assert control in html


def test_packing_a_rescue_trace_loses_nothing():
    from natureswarm.viz import pack
    tr = json.loads(json.dumps(trace.record_rescue("natureswarm-neighbour-fade10", "simple", 16, 600)))
    packed = pack.pack(tr)
    assert packed["packed"] == 1 and pack.unpack(packed) == tr and pack.unpack(tr) is tr
    assert len(json.dumps(packed)) < 0.5 * len(json.dumps(tr))
    with pytest.raises(ValueError, match="only rescue traces"):
        pack.pack(trace.record("bees", seed=0, agents=24))
