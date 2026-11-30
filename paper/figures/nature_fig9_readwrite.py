"""Fig. 9 of the Nature draft (draft): what a centre and a Mosaic drone read and write.

One tick of two real RescueEnv episodes, replayed deterministically from the call cache (no model is called: a cache
miss raises), and the stored load measurements of the studies behind the main text.

  a  map of one tick of the raw-report coordinator (span study, experiments/nc/span): districts, bases, victim sites
     with victims waiting, drones, and the coordinator's orders of that tick as arrows from each ordered drone to its
     target, coloured by the span study's order classes (scripts/nc_span.py load(); rescueenv/span.py assign()):
     useful (a valid order that is neither duplicate nor stale; search and return orders count as useful, as in the
     span study's order quality), duplicate (a site order to a site already approached or worked by as many drones as
     it can use, normal + 2 x trapped victims waiting, in truth: already >= need > 0) and stale (a site order to a site
     where no victim is waiting any more: need = 0); counts in the side column
  b  the same world (rescueenv/span.py builds the same districts, sites, victims and fire from the seed), seed and tick
     for neighbour-only Mosaic (Mosaic with contact relay, the information-load study's design mosaic-11101-con-f0,
     experiments/nc/info_load/span; identical to the span study's roost-v1 except that records pass only between drones
     in radio range, one hop per tick): each choice made at that tick, classified by the same rule applied to the
     drones' own site choices (the span study's dup_own and stale_own), and the radio links over which records pass
     that tick (alive drones within the radio range)
  c  anatomy of the coordinator's call of that tick: verbatim excerpts of its prompt and reply (shortened only with
     [...]), the duplicate order marked; bars: prompt tokens per call and orders per call of the raw-report coordinator
     with 8, 32 and 128 drones (RESULTS_NC.md, "### T2. Reading and bookkeeping", levels table)
  d  anatomy of one Mosaic drone's call of that tick (the decider with the median prompt length): its own record, the
     records relayed to it, the option menu and its reply, verbatim; bars on the scale of c: prompt tokens per drone
     call of Mosaic with contact relay (RESULTS_NC.md, "### Study D: information load and mechanism")
  e  the load as the team grows, log axes: prompt tokens read per call and orders written per call for the
     raw-report coordinator (three inexpensive models, T2 levels table; Gemini 4 Argon, "## Where a frontier centre's
     span ends", mean of its simple- and complex-world rows) and for a Mosaic drone (contact relay, three inexpensive
     models, Study D; contact relay with fading reports, Gemini 2.5 Flash-Lite, to 1,024 drones, the frontier-span
     study's span-meter table, mean of both worlds); a Mosaic drone writes one decision per call (rescueenv/mission.py
     decide(): one DECISION per drone call). Right: the centre's order quality against prompt tokens per call (each of the
     three inexpensive models separately, from the per-model bins of "## Fig. 3e: the coordinator's order quality by
     prompt length, per model" written by scripts/nature_quality_by_model.py, a model's bin drawn only with at least
     MIN_CALLS calls; v34: the span study's pooled table is no longer drawn, because its last bin held only two of the
     three models; Gemini 4 Argon: check A for 8-128 drones and the frontier-
     span study for 128-1,024 drones, the shared 8,000-16,000 bin pooled weighted by calls)

Selection rule (fixed in this file before the replayed ticks were looked at):
  world simple, 32 drones, Gemini 2.5 Flash-Lite (the 32-drone cell of the span study's first model);
  seed: of seeds 0-2, the one whose fractions rescued for the coordinator (span study) and for neighbour-only Mosaic
        (information-load study) lie closest to each design's mean over the three seeds (smallest summed absolute
        deviation; ties to the lower seed), the rule of scripts/nc_case_studies.py pick_seed();
  tick: among the coordinator's calls of that episode from tick 2 on (at tick 0 no site has been reported, so every
        order is a search order) that ordered at least one drone, the call whose share of wasted orders (no valid
        order, duplicate or stale, i.e. 1 - the span study's order quality) is the lower median; among calls with that
        share, the one whose number of drones ordered is closest to the median number ordered; then the earliest;
  Mosaic drone of panel d: of the drones that decided at that tick, the one whose prompt (input tokens of its stored
        call row) is the lower median; ties to the lower drone number.
Every printed number is read from RESULTS_NC.md or computed here from the stored or replayed episodes; the replays are
checked against the stored episodes (every stored result field and the number of calls) before they are used.

  python3 scripts/nature_fig9_readwrite.py [--out nat_fig9_readwrite] [--outdir dir] [--dump]
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import nature_typeset as nt  # noqa: E402

MODEL = "gemini-2.5-flash-lite"
MODEL_LABEL = "Gemini 2.5 Flash-Lite"
WORLD, N, SEEDS = "simple", 32, (0, 1, 2)
COORD_DIR = ROOT / f"experiments/nc/span/rescue/{MODEL}/{WORLD}-{N}/hierarchy"
MOSAIC_KEY = "mosaic-11101-con-f0"
MOSAIC_DIR = ROOT / f"experiments/nc/info_load/span/rescue/{MODEL}/{WORLD}-{N}/{MOSAIC_KEY}"
RESULTS = ROOT / "experiments/RESULTS_NC.md"
FIRST_TICK = 2
MIN_CALLS = 30          # e, right: a model's bin of prompt tokens is drawn only with at least this many calls


# ============================================================================= selection rule (stored data only)
# key text for the ring drawn where an order or choice is too short for an arrow (v38 names the missing arrow)
RING_TEXT = "target within 2 cells"
OVERLAY_TEXT = ""                # v38 sets it; empty keeps the v37 key

def stored(dirpath: Path, seed: int) -> dict:
    return json.loads((dirpath / f"s{seed}.json").read_text())


def pick_seed() -> tuple:
    scores = {"coordinator": {s: stored(COORD_DIR, s)["result"]["score"] for s in SEEDS},
              "Mosaic": {s: stored(MOSAIC_DIR, s)["result"]["score"] for s in SEEDS}}
    means = {k: float(np.mean([v[s] for s in SEEDS])) for k, v in scores.items()}
    dev = {s: sum(abs(scores[k][s] - means[k]) for k in scores) for s in SEEDS}
    seed = min(SEEDS, key=lambda s: (round(dev[s], 9), s))
    return seed, scores, means, dev


def call_table(rec: dict) -> list:
    """the coordinator's calls as in scripts/nc_span.py load(): [i, tick, ready, sites listed, missing, duplicate,
    stale, wasted share]"""
    sp = rec["result"]["span"]
    out = []
    for i, (t, agent, ready, menu, sites, missing, chars) in enumerate(sp["calls"]):
        if ready <= 0:
            continue
        aa = [a for a in sp["assign"] if a[2] == i]
        dup = sum(1 for a in aa if a[3] == "site" and a[5] >= a[6] > 0)
        stale = sum(1 for a in aa if a[3] == "site" and a[6] == 0)
        out.append([i, t, ready, sites, missing, dup, stale, (missing + dup + stale) / ready])
    return out


def pick_tick(rec: dict) -> tuple:
    calls = [c for c in call_table(rec) if c[1] >= FIRST_TICK]
    w = sorted(c[7] for c in calls)
    med = w[(len(w) - 1) // 2]                                   # lower median
    at = [c for c in calls if c[7] == med]
    nmed = sorted(c[2] for c in calls)[(len(calls) - 1) // 2]
    best = min(at, key=lambda c: (abs(c[2] - nmed), c[1]))
    return best, med, nmed, calls


# ============================================================================= cache-only replay
class CacheMiss(RuntimeError):
    pass


def cache_client():
    from natureswarm.llm import LLMClient

    class CacheOnly(LLMClient):
        """answers only from the call cache; a miss raises and nothing is ever sent or written"""

        def __init__(self):
            super().__init__(api_key="cache-only", max_concurrency=32, cache_dir=str(ROOT / ".cache/llm"))

        def _read_cache(self, key):
            r = super()._read_cache(key)
            if r is None:
                raise CacheMiss(f"reply not in the cache ({key[:12]}); this script makes no API calls")
            return r

        def _request(self, *a, **k):
            raise CacheMiss("request blocked")

        def _write_cache(self, *a, **k):
            raise CacheMiss("cache write blocked")
    return CacheOnly()


def engine(seed: int):
    """the span runner's engine settings (scripts/nc_span_run.py engine_settings) with a recorder of every decision"""
    from natureswarm.natureenv.common import DecisionEngine
    from natureswarm.rescueenv.run import MAX_OUTPUT, thinking_for

    class Recorder(DecisionEngine):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.decisions = []

        def run(self, decisions):
            out = super().run(decisions)
            for d in out:
                self.decisions.append({"agent": d.agent, "tick": d.tick, "system": d.system, "prompt": d.prompt,
                                       "reply": d.raw, "out": dict(d.out)})
            return out
    return Recorder(cache_client(), MODEL, temperature=0.7, max_output_tokens=MAX_OUTPUT, workers=32,
                    thinking=thinking_for(MODEL), base_seed=seed)


def same(replayed, stored_res) -> bool:
    """every field of the stored result is reproduced exactly (fields added by later code are ignored)"""
    def sub(a, b):
        if isinstance(b, dict):
            return isinstance(a, dict) and all(k in a and sub(a[k], v) for k, v in b.items())
        return a == b
    return sub(json.loads(json.dumps(replayed)), stored_res)


def snapshot(m, t: int) -> dict:
    """the state of the world at the decisions of tick t (positions before the drones move)"""
    from natureswarm.rescueenv.world import R
    drones = [{"aid": d.aid, "pos": tuple(d.pos), "alive": bool(d.alive), "idle": bool(d.idle),
               "task": (d.task or {}).get("kind"), "status": m.status(d) if d.alive else "lost"} for d in m.drones]
    sites = []
    for s in m.live_sites(t):
        n, k = m.waiting(s)
        sites.append({"sid": s.sid, "pos": tuple(s.pos), "normal": n, "trapped": k,
                      "detected": m.detected.get(s.sid, 10 ** 9) <= t, "victims": len(s.victims)})
    burnt = (m.ign + 14 <= t) & (m.ign <= t)
    return {"t": t, "drones": drones, "sites": sites, "burn": np.argwhere(m.burn) - R,
            "burnt": np.argwhere(burnt) - R, "comms": float(m.cfg.comms)}


def replay(kind: str, seed: int, tick: int) -> dict:
    """Replay the stored episode of `kind` (coordinator or Mosaic) and keep the state, the decisions and the
    assignments of tick `tick`."""
    from natureswarm.rescueenv import span as RS
    from natureswarm.rescueenv.world import eucl
    eng = engine(seed)
    cap = {"assign": [], "snap": None, "links": []}
    if kind == "coordinator":
        from natureswarm.rescueenv.orgs import ORGS
        cfg = RS.span_config(WORLD, N)
        Base = RS.classes(cfg.districts).Rescue
        rec = stored(COORD_DIR, seed)

        class Hooked(Base):
            def coordinate(self, ready, t):
                if t == tick:
                    cap["snap"] = snapshot(self, t)
                    cap["board"] = {sid: (k.pos, k.normal, k.trapped, k.tick) for sid, k in self.board.items()}
                    cap["n_span_assign"] = len(self.span["assign"])
                return super().coordinate(ready, t)

            def assign(self, d, choice, t, src_override=None):
                if t == tick:
                    n0 = len(self.span["assign"])
                    out = super().assign(d, choice, t, src_override)
                    cap["assign"].append((d.aid, choice, self.span["assign"][n0]))
                    return out
                return super().assign(d, choice, t, src_override)
        m = Hooked(cfg, ORGS["hierarchy"], eng, seed)
    else:
        import nc_info_load_run as NC
        from natureswarm.rescueenv import evo_regimes as E
        from natureswarm.rescueenv.orgs import RescueOrg
        cfg = RS.span_config(WORLD, N)
        Base = E.span_classes(cfg.districts).Mosaic
        rec = stored(MOSAIC_DIR, seed)
        assert E.key(NC.genome("contact")) == MOSAIC_KEY

        class Hooked(Base):
            def decide(self, t):
                if t == tick:
                    cap["snap"] = snapshot(self, t)
                    alive = [d for d in self.drones if d.alive]
                    cap["links"] = [(a.aid, b.aid) for i, a in enumerate(alive) for b in alive[i + 1:]
                                    if eucl(a.pos, b.pos) <= self.cfg.comms]
                return super().decide(t)

            def assign(self, d, choice, t, src_override=None):
                if t == tick and self._cur_call < 0:
                    n0 = len(self.span["assign"])
                    out = super().assign(d, choice, t, src_override)
                    cap["assign"].append((d.aid, choice, self.span["assign"][n0]))
                    return out
                return super().assign(d, choice, t, src_override)
        m = Hooked(cfg, RescueOrg(MOSAIC_KEY, "roost"), eng, seed, NC.mosaic_spec("contact"))
    res = m.run()
    if not same(res, rec["result"]) or eng.calls != rec["llm"]["calls"]:
        raise RuntimeError(f"the replay of the {kind} episode (seed {seed}) differs from the stored episode")
    cap["decisions"] = [d for d in eng.decisions if d["tick"] == tick]
    cap["calls"] = [c for c in rec["calls"] if c[1] == tick]          # [batch, tick, agent, in, out, ...]
    cap["result"] = res
    cap["stored"] = rec
    cap["geo"] = RS.geometry(cfg.districts)
    cap["cfg"] = cfg
    cap["mission"] = m
    return cap


def classify(row) -> str:
    """span assign row [t, drone, call, kind, site, already, need, ...] -> useful / duplicate / stale"""
    if row[3] == "site" and row[5] >= row[6] > 0:
        return "duplicate"
    if row[3] == "site" and row[6] == 0:
        return "stale"
    return "useful"


def target(cap, aid, choice):
    """the cell an assignment sends the drone to (site, centre of the search area, its district's base, or where it is)"""
    G = cap["geo"]
    kind, payload, _ = choice
    pos = next(d["pos"] for d in cap["snap"]["drones"] if d["aid"] == aid)
    if kind == "site":
        return tuple(payload[1])
    if kind == "search":
        mask = G.AREA_MASK[payload]
        return float(G.X[mask].mean()), float(G.Y[mask].mean())
    if kind in ("return",):
        return G.home(pos)
    return pos


def episode_waste(rec: dict, own: bool) -> dict:
    A = rec["result"]["span"]["assign"]
    A = [a for a in A if (a[2] < 0) == own]
    s = [a for a in A if a[3] == "site"]
    return {"assignments": len(A), "site": len(s), "duplicate": sum(1 for a in s if a[5] >= a[6] > 0),
            "stale": sum(1 for a in s if a[6] == 0)}


def dump(seed, tick, C, M):
    for name, cap in (("coordinator", C), ("Mosaic", M)):
        print(f"===== {name}, seed {seed}, tick {tick}")
        for aid, ch, row in cap["assign"]:
            print(aid, ch[0], ch[2][:80], row, classify(row))
        for c in cap["calls"]:
            print("call", c)
    d = C["decisions"][0]
    print(d["prompt"])
    print("----- reply")
    print(d["reply"])
    for d in M["decisions"]:
        print("=====", d["agent"])
        print(d["prompt"])
        print("----- reply")
        print(d["reply"])


# ============================================================================= RESULTS_NC.md
def section(res: str, head: str) -> str:
    i = res.index(head)
    j = res.find("\n## ", i + 5)
    return res[i:j if j > 0 else None]


def sub(text: str, head: str, until: str = "\n### ") -> str:
    i = text.index(head)
    j = text.find(until, i + len(head))
    return text[i:j if j > 0 else None]


def table_after(text: str, head: str) -> list:
    """the rows of the first table after `head` (header row first)"""
    i = text.index(head)
    i = text.rfind("\n", 0, i) + 1                 # from the start of the line that holds `head`
    out = []
    lines = text[i:].splitlines()
    for line in (lines if lines[0].startswith("|") else lines[1:]):
        if line.startswith("|"):
            if not line.startswith("|---"):
                out.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif out:
            break
    return out


def num(s: str):
    m = re.match(r"[+-]?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(m.group()) if m else None


def parse_results(res: str) -> dict:
    D = {}
    # T2 levels: the raw-report coordinator's read load L (prompt tokens per call) and bookkeeping load B (orders per
    # call), mean of the three inexpensive models over worlds and seeds
    t2 = sub(section(res, "## A quantitative theory of span of control"), "### T2. Reading and bookkeeping")
    rows = table_after(t2, "Levels (mean of the three cheap models")
    assert rows[0][3].startswith("L (prompt tokens") and rows[0][4].startswith("B (orders"), rows[0]
    raw = {int(r[1]): (num(r[3]), num(r[4])) for r in rows[1:] if r[0] == "raw-report coordinator"}
    D["sizes"] = sorted(raw)
    D["coord_L"] = [raw[n][0] for n in D["sizes"]]
    D["coord_B"] = [raw[n][1] for n in D["sizes"]]
    # Study D: prompt tokens per drone call of Mosaic with contact relay (mean over worlds, models and seeds)
    sd = sub(section(res, "## Information load and a capable centre under stress"),
             "### Study D: information load and mechanism")
    rows = table_after(sd, "| design | measure |")
    head = [int(x) for x in rows[0][2:7]]
    assert head == D["sizes"], head
    get = {(r[0], r[1]): [num(x) for x in r[2:7]] for r in rows[1:]}
    D["mosaic_L"] = get[("Mosaic, contact relay", "prompt tokens per call")]
    D["mosaic_dup"] = get[("Mosaic, contact relay", "duplicate share")]
    D["mosaic_stale"] = get[("Mosaic, contact relay", "stale share")]
    D["coord_dup"] = get[("coordinator", "duplicate share")]
    D["coord_stale"] = get[("coordinator", "stale share")]
    assert get[("coordinator", "prompt tokens per call")] == D["coord_L"]          # the two tables agree
    # the frontier-span study: Gemini 4 Argon's raw-report coordinator (secondary S3), mean of the two worlds' rows
    fs = section(res, "## Where a frontier centre's span ends (pre-registered)")
    s3 = sub(fs, "### What the coordinator reads and writes (secondary S3)")
    rows = table_after(s3, "| world | measure |")
    fsz = [int(x.replace(",", "")) for x in rows[0][2:]]
    get = {(r[0], r[1]): [num(x) for x in r[2:]] for r in rows[1:]}
    D["argon_sizes"] = fsz
    D["argon_L_w"] = {w: get[(w, "prompt tokens per call")] for w in ("simple", "complex")}
    D["argon_B_w"] = {w: get[(w, "idle drones ordered per call")] for w in ("simple", "complex")}
    D["argon_L"] = [(a + b) / 2 for a, b in zip(*D["argon_L_w"].values())]
    D["argon_B"] = [(a + b) / 2 for a, b in zip(*D["argon_B_w"].values())]
    rows = table_after(s3, "Order quality per call by prompt length:")
    assert rows[0][1].startswith("calls, check A") and rows[0][3].startswith("calls, this study"), rows[0]
    D["argon_q_rows"] = rows[1:]
    # the frontier-span study's span meter: Mosaic (contact, fade 10) drones with Gemini 2.5 Flash-Lite
    sm = sub(fs, "### Span: direct reports read and orders written per agent (amendment A1)")
    rows = table_after(sm, "| world | design | model |")
    fade = {}
    for r in rows[1:]:
        if r[1] == "Mosaic (contact, fade 10)" and r[2] == "gemini-2.5-flash-lite":
            m = re.search(r"drone: reads \d+, orders (\d+), \d+ calls, (\d+) prompt tokens per call", r[7])
            assert m and m.group(1) == "0", r
            fade.setdefault(int(r[3]), {})[r[0]] = float(m.group(2))
    D["fade_sizes"] = sorted(n for n in fade if len(fade[n]) == 2)
    D["fade_L_w"] = {n: fade[n] for n in D["fade_sizes"]}
    D["fade_L"] = [(fade[n]["simple"] + fade[n]["complex"]) / 2 for n in D["fade_sizes"]]
    # the span study: the inexpensive coordinators' order quality by prompt length
    sp = section(res, "## Span of control: team size and environment complexity")
    rows = table_after(sp, "Order quality of the coordinator's calls by prompt length")
    assert rows[0][:3] == ["prompt tokens", "calls", "order quality"], rows[0]
    D["cheap_q_rows"] = rows[1:]
    # the same calls binned per model (scripts/nature_quality_by_model.py; v34: the pooled curve mixed models whose
    # calls reach different prompt lengths, so its last bin held only two of the three models)
    qm = section(res, "## Fig. 3e: the coordinator's order quality by prompt length, per model")
    rows = table_after(qm, "| model | prompt tokens | calls |")
    assert rows[0][:5] == ["model", "prompt tokens", "calls", "team sizes", "order quality"], rows[0]
    D["model_q_rows"] = rows[1:]
    return D


def quality_bins(D: dict) -> dict:
    """order quality per bin of prompt tokens: {series: [(lo, hi, calls, quality)]}; Argon's bin shared by check A and
    the frontier-span study is pooled, weighted by calls; 'per_model': the three smaller models' bins, each model
    separately ('cheap', the pooled bins, is kept for the provenance printout only)"""
    def edges(s):
        a, b = s.split("-")
        return int(a), (None if b == "more" else int(b))
    cheap = [(*edges(r[0]), int(r[1]), float(r[2])) for r in D["cheap_q_rows"]]
    argon = []
    for r in D["argon_q_rows"]:
        lo, hi = edges(r[0])
        n1, n2 = int(r[1]), int(r[3])
        if n1 + n2 == 0:
            continue
        q = ((n1 * float(r[2]) if n1 else 0.0) + (n2 * float(r[4]) if n2 else 0.0)) / (n1 + n2)
        argon.append((lo, hi, n1 + n2, q, n1 and n2))
    per_model = {}
    for r in D["model_q_rows"]:
        lo, hi = edges(r[1])
        per_model.setdefault(r[0], []).append((lo, hi, int(r[2]), float(r[4])))
    return {"cheap": cheap, "argon": argon, "per_model": per_model}


# ============================================================================= drawing helpers
USEFUL, DUP, STALE = "#009E73", "#E69F00", "#B23A1E"           # Okabe-Ito green and orange; Fig. 2d's red
CLS_COL = {"useful": USEFUL, "duplicate": DUP, "stale": STALE}
CLS_LS = {"useful": "-", "duplicate": (0, (2.4, 1.2)), "stale": (0, (0.9, 0.9))}
HL = {"duplicate": "#FBE7C4", "useful": "#DDEFE2", "stale": "#FBD9CF"}     # light tints behind excerpt lines
DRONE_INK = "#34495E"
ORD = {2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def vb(src: str, s: str) -> str:
    """a verbatim piece: it must occur in the source text"""
    assert s in src, s
    return s


def cut(line: str, maxc: int) -> str:
    """a line shortened at a word boundary to fit maxc characters, the cut marked with ' [...]'"""
    if len(line) <= maxc:
        return line
    words, out = line.split(" "), ""
    for w in words:
        if len((out + " " + w).strip()) + 6 > maxc:
            break
        out = (out + " " + w).strip()
    return out + " [...]"


def wrap(line: str, maxc: int) -> list:
    import textwrap
    return textwrap.wrap(line, maxc, break_long_words=False, break_on_hyphens=False)


def bg_lines(text_lines: list, colour: str) -> list:
    return [[(s, "bg:" + colour, False)] for s in text_lines]


def draw_map(ax, cap: dict, kind: str, k: float = 1.0):
    """one tick of the world: districts, fire, bases, sites with victims waiting, drones, assignments, radio links.
    k scales the marker sizes (points) with the map (v30: maps 68 mm wide instead of 56, k = 68 / 56); orders that
    went wrong (duplicate, stale) are drawn heavier than useful ones"""
    from matplotlib.patches import FancyArrowPatch, Rectangle
    import nature_style as ns
    G, snap = cap["geo"], cap["snap"]
    R = 17
    lo, hix, hiy = -R - 0.5, G.W - R - 0.5, G.H - R - 0.5
    ax.add_patch(Rectangle((lo, lo), hix - lo, hiy - lo, fc="#F7F7F5", ec="#A8A8A8", lw=0.5, zorder=0))
    for xy in snap["burn"]:
        ax.add_patch(Rectangle((xy[0] - 0.5, xy[1] - 0.5), 1, 1, fc="#F6C9A8", ec="none", zorder=1))
    for xy in snap["burnt"]:
        ax.add_patch(Rectangle((xy[0] - 0.5, xy[1] - 0.5), 1, 1, fc="#D9D4CE", ec="none", zorder=1))
    for c in range(1, G.cols):
        ax.plot([35 * c - R - 0.5] * 2, [lo, hiy], color="#BDBDBD", lw=0.5, zorder=1)
    for r in range(1, G.rows):
        ax.plot([lo, hix], [35 * r - R - 0.5] * 2, color="#BDBDBD", lw=0.5, zorder=1)
    for (bx, by), name in zip(G.bases, G.names):
        ax.plot([bx], [by], marker="s", ms=3.2 * k, color=ns.INK, mec="white", mew=0.4, zorder=4, lw=0)
        ax.text(bx + 1.6, by - 1.4, name, fontsize=5.6, color=ns.INK2, ha="left", va="top", zorder=4)
    tgt_sites = {row[4] for _, _, row in cap["assign"] if row[3] == "site"}
    for s in snap["sites"]:
        w = s["normal"] + s["trapped"]
        if w == 0:
            if s["sid"] in tgt_sites:                   # a target with nobody waiting (a stale assignment)
                ax.plot(*s["pos"], marker="o", ms=2.6 * k, mfc="white", mec=STALE, mew=0.6, zorder=5, lw=0)
            continue
        ms = (1.7 + 0.85 * w) * k
        ax.plot(*s["pos"], marker="o", ms=ms, mfc=ns.INK if s["detected"] else "white", mec=ns.INK, mew=0.5,
                zorder=5, lw=0)
    acting = {aid for aid, _, _ in cap["assign"]}
    pos = {d["aid"]: d["pos"] for d in snap["drones"] if d["alive"]}
    if kind == "Mosaic":
        for a, b in cap["links"]:
            ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color="#9A9A9A", lw=0.4,
                    ls=(0, (1.6, 1.2)), zorder=2)
    for aid, p in pos.items():
        if aid in acting:
            continue
        ax.plot(*p, marker="o", ms=2.0 * k, mfc="white", mec="#8A8A8A", mew=0.5, zorder=6, lw=0)
    seen = {}
    for aid, choice, row in cap["assign"]:
        cls = classify(row)
        a, b = pos[aid], target(cap, aid, choice)
        key = (tuple(a), tuple(np.round(b, 3)), cls)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            continue
        if max(abs(a[0] - b[0]), abs(a[1] - b[1])) < 3:          # too short for an arrow: ring the target
            from matplotlib.patches import Circle
            ax.add_patch(Circle(b, 2.3, fill=False, ec=CLS_COL[cls], lw=1.0, ls=CLS_LS[cls], zorder=7))
            continue
        wrong = cls != "useful"
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7.5 if wrong else 6.0,
                                     lw=1.35 if wrong else 0.95, color=CLS_COL[cls], ls=CLS_LS[cls], shrinkA=1.6,
                                     shrinkB=2.4, zorder=8 if wrong else 7, joinstyle="miter", capstyle="butt"))
    for key, k in seen.items():
        if k > 1:
            (ax_, ay_), (bx_, _), _ = key
            if ay_ + 4.0 > hiy:          # check round 2: near the map's top edge the count stays inside the frame,
                if bx_ > ax_:            # away from the order arrow: below-left of the drone if the arrow runs
                    ax.text(ax_ - 1.3, ay_ - 0.9, f"{k}", fontsize=5.6, color=ns.INK, ha="right", va="top",
                            zorder=9)    # right, else beside it on the right
                else:
                    ax.text(ax_ + 1.6, ay_, f"{k}", fontsize=5.6, color=ns.INK, ha="left", va="center", zorder=9)
            else:
                ax.text(ax_ - 1.3, ay_ + 0.9, f"{k}", fontsize=5.6, color=ns.INK, ha="right", va="bottom", zorder=9)
    for aid in acting:
        ax.plot(*pos[aid], marker="o", ms=2.9 * k, color=DRONE_INK, mec="white", mew=0.45, zorder=9, lw=0)
    ax.set_xlim(lo - 0.3, hix + 0.3)
    ax.set_ylim(lo - 0.3, hiy + 0.3)
    ax.set_aspect("equal")
    ax.axis("off")
    return seen


# ============================================================================= excerpts (verbatim, shortened only with [...])
def coord_excerpt(C: dict, maxc: int, maxr: int) -> dict:
    """the coordinator's prompt and reply of the tick, with the duplicate order and the facts it ignored"""
    d = C["decisions"]
    assert len(d) == 1 and d[0]["agent"] == -1, d
    prompt, reply = d[0]["prompt"], d[0]["reply"]
    G = C["geo"]
    dups = [(aid, ch, row) for aid, ch, row in C["assign"] if classify(row) == "duplicate"]
    stale = [(aid, ch, row) for aid, ch, row in C["assign"] if classify(row) == "stale"]
    aid, ch, row = (dups or stale)[0]
    where = G.place(ch[1][1])
    site_line = re.search(rf"^- the site {re.escape(where)}: .*$", prompt, re.M).group(0)
    opt = re.search(rf"^(\d+)\. Go to the site {re.escape(where)} and rescue the victims there$", prompt, re.M)
    opt_no, opt_line = int(opt.group(1)), opt.group(0)
    vb(reply, f"DRONE {aid}: {opt_no}")       # the order is in the reply
    drone_lines = re.findall(r"^- drone \d+: .*$", prompt, re.M)
    site_lines = re.findall(r"^- the site .*$", prompt, re.M)
    areas = re.search(r"^Area coverage known to base: (.*)\.$", prompt, re.M).group(1).split(", ")
    options = re.findall(r"^\d+\. .*$", prompt, re.M)
    idle = re.search(r"^Idle drones awaiting orders: (.*)\.$", prompt, re.M).group(1).split(", ")
    orders = re.findall(r"^DRONE (\d+): (\d+)$", reply, re.M)
    assert len(orders) == len(idle) == len(C["assign"]), (len(orders), len(idle))
    lines = prompt.splitlines()
    P = []
    P.append({"label": f"every drone's report ({len(drone_lines)} drones)"})
    P += [cut(vb(prompt, lines[0]), maxc), "Drones:", cut(drone_lines[0], maxc), "[...]", cut(drone_lines[-1], maxc)]
    P.append({"label": f"every reported site ({len(site_lines)}) and area ({len(areas)})"})
    P += ["Victim sites reported to base:"]
    if site_lines.index(site_line) > 0:
        P.append("[...]")
    P += bg_lines(wrap(site_line, maxc), HL["duplicate"])
    area_line = next(ln for ln in lines if ln.startswith("Area coverage known to base:"))
    P += ["[...]", cut(area_line, maxc)]
    P.append({"label": f"one menu of {len(options)} options for the {len(idle)} idle drones"})
    P += [cut(options[0], maxc), "[...]"]
    P += bg_lines(wrap(opt_line, maxc), HL["duplicate"])
    P += ["[...]", cut(options[-1], maxc)]
    # the reply: its reasoning about busy sites (the sentence that names them), the first orders and the duplicate
    sents = re.split(r"(?<=\.)\s+", reply.split("\n\n")[0].strip())
    busy = [s for s in sents if "already" in s]
    Rp = []
    if busy:
        Rp += wrap("[...] " + vb(reply, busy[0]) + " [...]", maxr)
    k = [o[0] for o in orders].index(str(aid))
    show = sorted(set(range(min(2, len(orders)))) | {k})
    last = -1
    for i in show:
        if i > last + 1:
            Rp.append("[...]")
        ln = vb(reply, f"DRONE {orders[i][0]}: {orders[i][1]}")
        Rp.append([(ln, "bg:" + HL["duplicate"], True)] if i == k else ln)
        last = i
    if last < len(orders) - 1:
        Rp.append("[...]")
    m = re.search(r"(\d+) waiting.*; (\d+) drones? heading there or working there", site_line)
    return {"page": P, "reply": Rp, "aid": aid, "opt": opt_no, "site_line": site_line, "row": row,
            "cls": classify(row), "n_drones": len(drone_lines), "n_sites": len(site_lines), "n_areas": len(areas),
            "n_options": len(options), "n_idle": len(idle), "waiting": int(m.group(1)), "heading": int(m.group(2)),
            "where": where}


def pick_decider(M: dict) -> tuple:
    """panel d's Mosaic drone: the decider of the tick with the lower-median prompt (stored call rows); ties to the
    lower drone number"""
    rows = sorted(((c[3], c[2]) for c in M["calls"] if c[2] >= 0))
    assert len(rows) == len(M["decisions"]) == len(M["assign"]), (rows, len(M["decisions"]))
    tok = rows[(len(rows) - 1) // 2][0]
    aid = min(a for t, a in rows if t == tok)
    return aid, tok, [r[0] for r in rows]


def mosaic_excerpt(M: dict, aid: int, maxc: int, maxr: int) -> dict:
    d = next(x for x in M["decisions"] if x["agent"] == aid)
    prompt, reply = d["prompt"], d["reply"]
    G = M["geo"]
    _, ch, row = next(a for a in M["assign"] if a[0] == aid)
    dec = int(re.search(r"^DECISION: (\d+)\s*$", reply, re.M).group(1))
    options = re.findall(r"^\d+\. .*$", prompt, re.M)
    chosen = options[dec - 1]
    assert chosen.startswith(f"{dec}. ") and ch[2] in chosen, (chosen, ch)
    lines = prompt.splitlines()
    news = re.findall(r"^- drone \d+ \(tick \d+\): .*$", prompt, re.M)
    P = [{"label": "its own record"}]
    P += [cut(vb(prompt, lines[0]), maxc), cut(lines[1], maxc)]
    since = next(ln for ln in lines if ln.startswith("Since your last decision:"))
    P += wrap(since, maxc)
    P.append({"label": f"records relayed by radio neighbours (news of {len(news)} drones)"})
    P += wrap(vb(prompt, "What the other drones are doing, from your record:"), maxc)
    where = G.place(ch[1][1]) if ch[0] == "site" else None
    rel = [i for i, ln in enumerate(news) if where and where in ln] or [0]
    show = [rel[0]]
    last = -1
    for i in show:
        if i > last + 1:
            P.append("[...]")
        P += wrap(news[i], maxc)
        last = i
    if last < len(news) - 1:
        P.append("[...]")
    P.append({"label": f"its option menu ({len(options)} options)"})
    P += ["Options:", cut(options[0], maxc), "[...]"]
    parts = chosen.split("; ")
    short = chosen if len(parts) <= 2 else parts[0] + "; [...]; " + parts[-1]
    P += bg_lines(wrap(short, maxc), HL[classify(row)])
    if dec < len(options):
        P += (["[...]"] if dec < len(options) - 1 else []) + [cut(options[-1], maxc)]
    body = reply.strip().split("\n\n")
    sents = re.split(r"(?<=\.)\s+", body[0].strip())
    Rp = wrap("[...] " + vb(reply, sents[-1]), maxr)
    Rp.append([(vb(reply, f"DECISION: {dec}"), "bg:" + HL[classify(row)], True)])
    return {"page": P, "reply": Rp, "dec": dec, "cls": classify(row), "row": row, "n_news": len(news),
            "n_options": len(options), "where": where, "chosen": chosen}


# ----------------------------------------------------------------------------- v30: short excerpts
# (nature_typeset.flow wraps the verbatim pieces; nature_typeset.excerpt_card draws them.)
# Co-author feedback (v30, item 5): the two excerpts are cut to the lines that carry the error (the site line and the
# option the order used, the reply's reasoning and the order itself), set larger, without header strips; the counts of
# drones, sites, areas and options that the longer excerpts showed are in the legend.
def coord_short(C: dict, X: dict, maxc: int) -> list:
    """panel c: the site line and the option the duplicate order used, the reply's sentence about busy sites and the
    order, every piece verbatim (vb) and every cut marked [...]"""
    d = C["decisions"][0]
    prompt, reply = d["prompt"], d["reply"]
    hl = HL[X["cls"]]
    opt_line = vb(prompt, next(ln for ln in prompt.splitlines() if ln.startswith(f"{X['opt']}. ")))
    sents = re.split(r"(?<=\.)\s+", reply.split("\n\n")[0].strip())
    busy = vb(reply, next(x for x in sents if "already" in x))
    order = vb(reply, f"DRONE {X['aid']}: {X['opt']}")
    out = [{"label": f"Prompt ({X['tok']:,} tokens)"}]
    out += nt.flow([("[...]", None, False), (vb(prompt, X["site_line"]), hl, False)], maxc)
    out += nt.flow([("[...]", None, False), (opt_line, hl, False), ("[...]", None, False)], maxc)
    out.append({"label": f"Reply ({X['n_idle']} orders)"})
    out += nt.flow([("[...]", None, False), (busy, None, False), ("[...]", None, False)], maxc)
    out += nt.flow([(order, hl, True), ("[...]", None, False)], maxc)
    return out


def mosaic_short(M: dict, aid: int, Y: dict, tok: int, maxc: int) -> list:
    """panel d: the option the drone chose, with the relayed record's out-of-date count, and its decision"""
    d = next(x for x in M["decisions"] if x["agent"] == aid)
    prompt, reply = d["prompt"], d["reply"]
    hl = HL[Y["cls"]]
    parts = Y["chosen"].split("; ")
    sents = re.split(r"(?<=\.)\s+", reply.strip().split("\n\n")[0].strip())
    out = [{"label": f"Prompt of drone {aid} ({tok:,} tokens)"}]
    segs = [("[...]", None, False), (vb(prompt, parts[0] + ";"), hl, False)]
    if len(parts) > 2:
        segs.append(("[...];", None, False))
    out += nt.flow(segs + [(vb(prompt, parts[-1]), hl, False), ("[...]", None, False)], maxc)
    out.append({"label": "Reply (one choice)"})
    out += nt.flow([("[...]", None, False), (vb(reply, sents[-1]), None, False)], maxc)
    out += nt.flow([(vb(reply, f"DECISION: {Y['dec']}"), hl, True)], maxc)
    return out


# ============================================================================= panels
def side_counts(L, x, y, w, items, size=5.3):
    """the side column of a map: lines of text, some led by a coloured arrow glyph"""
    import nature_picto as P
    cv = L.canvas(x, y, w, 60)
    yy = 0.0
    for it in items:
        if it is None:
            yy += 1.6
            continue
        text, cls, bold = it
        tx = 0.0
        if cls:
            wrong = cls != "useful"
            P.arrow(cv, [(0.2, yy + 1.2), (4.2, yy + 1.2)], CLS_COL[cls], 1.35 if wrong else 0.95,
                    head=5.0 if wrong else 4.2, ls=CLS_LS[cls])
            tx = 5.2
        P.text(cv, tx, yy, text, size, P.INK, va="top", bold=bold, ls=1.15)
        nl = text.count("\n") + 1
        yy += nl * size / P.MM_PT * 1.18 + 0.9
    return cv


def bars(L, x, y, w, sizes, vals, extra, colour, top, label):
    """horizontal bars of prompt tokens per call on a fixed scale (top = the value of the full bar length)"""
    import nature_picto as P
    cv = L.canvas(x, y, w, 15)
    P.text(cv, 0, 0.0, label, 5.2, P.INK, va="top", bold=True)
    full = w - 9.0 - 17.5
    for k, (n, v, e) in enumerate(zip(sizes, vals, extra)):
        yy = 4.6 + 3.2 * k
        P.text(cv, 7.6, yy, f"{n}", 5.0, P.MUTED, ha="right", va="center")
        ln = max(full * v / top, 0.35)
        P.rect(cv, 8.4, yy - 1.05, ln, 2.1, fill=P.tint(colour, 0.15 + 0.25 * (2 - k)), z=3)
        P.text(cv, 8.4 + ln + 0.8, yy, f"{v:,.0f}  ({e})", 5.0, P.INK, va="center")
    P.text(cv, 7.6, 4.6 + 3.2 * len(sizes) - 0.4, "drones", 5.0, P.MUTED, ha="right", va="center")
    return cv


def panel_e(L, D, x0, y0, h, legend_y=None, w=41.0, gap=15.5, w3=None, ncol=4, qlabel=None):
    """e: the load as the team grows. v30 ('lighten'): one key line above the three plots instead of ten direct
    labels. v38: subplot widths, the key's columns and the right x-axis title can be set"""
    import matplotlib.pyplot as plt
    import nature_style as ns
    cc, ca = ns.MODEL_RAMP["Gemini 2.5 Flash-Lite"], ns.MODEL_RAMP["Gemini 4 Argon"]
    cm = ns.COL["Mosaic, neighbour-only"]
    ticks = [8, 32, 128, 512]
    # e1, e2: prompt tokens and orders per call against team size
    axes = []
    for k, (key_c, key_a, key_m, ylab, ylim, yt) in enumerate((
            ("coord_L", "argon_L", "mosaic_L", "Prompt tokens per call", (260, 2.5e5), [1e3, 1e4, 1e5]),
            ("coord_B", "argon_B", None, "Orders written per call", (0.6, 600), [1, 10, 100]))):
        ax = L.ax(x0 + k * (w + gap), y0, w, h)
        axes.append(ax)
        S, SA = D["sizes"], D["argon_sizes"]
        ax.plot(SA, D[key_a], color=ca, lw=1.0, ls=(0, (3, 1.4)), zorder=3)
        ax.plot(SA, D[key_a], lw=0, marker="*", ms=4.2, color=ca, mec="white", mew=0.3, zorder=4)
        ax.plot(S, D[key_c], color=cc, lw=1.3, zorder=5)
        ax.plot(S, D[key_c], lw=0, marker="o", ms=3.0, color=cc, mec="white", mew=0.4, zorder=6)
        if key_m:
            ax.plot(D["fade_sizes"], D["fade_L"], color=cm, lw=0.9, ls=(0, (3, 1.4)), zorder=3)
            ax.plot(D["fade_sizes"], D["fade_L"], lw=0, marker="D", ms=2.4, mfc="white", mec=cm, mew=0.6, zorder=4)
            ax.plot(S, D[key_m], color=cm, lw=1.3, zorder=5)
            ax.plot(S, D[key_m], lw=0, marker="D", ms=2.6, color=cm, mec="white", mew=0.4, zorder=6)
        else:
            one = [1.0] * len(SA)
            ax.plot(SA, one, color=cm, lw=1.3, zorder=5)
            ax.plot(S, [1.0] * len(S), lw=0, marker="D", ms=2.6, color=cm, mec="white", mew=0.4, zorder=6)
            # v36 model check: the markerless stretch to 1,024 drones is named (a Mosaic drone writes its own one
            # order at any team size; the fading-report drones lie on the same line)
            ax.text(300, 1.35, "a Mosaic drone: one order\nper call at every size", fontsize=5.2, ha="center",
                    va="bottom", color=cm, linespacing=1.1)
        ns.log2_axis(ax, ticks, labels=["8", "32", "128", "512"], lim=(6.2, 1400))
        ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.set_yticks(yt)
        ax.set_yticklabels([ns.kfmt(v) if v >= 1000 else f"{v:.0f}" for v in yt])
        ax.minorticks_off()
        ax.set_xlabel("Team size (drones)", labelpad=1.0)
        ax.set_ylabel(ylab, labelpad=1.5)
    a1, a2 = axes
    if legend_y is not None:                      # the key: one line for the three plots
        hs = [plt.Line2D([], [], color=cc, lw=1.3, marker="o", ms=3.0, mec="white", mew=0.4),
              plt.Line2D([], [], color=ca, lw=1.0, ls=(0, (3, 1.4)), marker="*", ms=4.2, mec="white", mew=0.3),
              plt.Line2D([], [], color=cm, lw=1.3, marker="D", ms=2.6, mec="white", mew=0.4),
              plt.Line2D([], [], color=cm, lw=0.9, ls=(0, (3, 1.4)), marker="D", ms=2.4, mfc="white", mec=cm,
                         mew=0.6)]
        L.fig.legend(hs, ["Coordinator, smaller models' mean", "Coordinator, Gemini 4 Argon",
                          "Mosaic drone, smaller models' mean", "Mosaic drone, fading reports, Gemini 2.5 Flash-Lite"],
                     loc="upper left", bbox_to_anchor=(L.rect(x0 - 1.0, legend_y, 1, 1)[0], 1 - legend_y / L.H),
                     ncol=ncol, fontsize=5.6, handlelength=2.0, columnspacing=0.9, frameon=False, borderaxespad=0)
    # e3: order quality against prompt length (bins of prompt tokens)
    # v34: one thin line per smaller model instead of the pooled curve, whose up-tick in the 16-32k bin came from which
    # models reached that bin (only 128-drone calls of Gemini 2.5 Flash-Lite and gpt-oss 20B), not from any one model;
    # a model's bin is drawn only with at least MIN_CALLS calls of that model
    Q = quality_bins(D)
    ax = L.ax(x0 + 2 * (w + gap) + 1.0, y0, w + 8.5 if w3 is None else w3, h)    # check round 1: wider (44.5 to 49.5 mm), tick labels apart

    def xpos(hi):
        return math.log2(hi / 1000.0)                 # bins 0-2k, 2-4k, ... at 1, 2, 3, ...
    rows = Q["argon"]
    xs, ys = [xpos(r[1]) for r in rows], [r[3] for r in rows]
    ax.plot(xs, ys, color=ca, lw=1.0, ls=(0, (3, 1.4)), zorder=3)
    ax.plot(xs, ys, lw=0, marker="*", ms=4.4, color=ca, mec="white", mew=0.3, zorder=4)
    assert all(r[2] >= MIN_CALLS for r in rows), rows
    dropped = []
    from matplotlib.colors import to_rgb

    def ink(c, f=0.3):                                # label text a little darker than its line, for contrast
        return tuple(v * (1 - f) for v in to_rgb(c))
    # label offsets in points: gpt-oss 20B's label below its last marker, clear of Argon's dashed line
    for name, lab, off in (("Gemini 2.5 Flash-Lite", "2.5 Flash-Lite", (3.5, 0)), ("gpt-oss 20B", "gpt-oss 20B", (2.5, -6.5)),
                           ("Gemini 3.1 Flash-Lite", "3.1 Flash-Lite", (3.5, 0))):
        col, mk = ns.MODEL_RAMP[name], ns.MODEL_MARK[name]
        rows = [r for r in Q["per_model"][name] if r[2] >= MIN_CALLS]
        dropped += [(name, r) for r in Q["per_model"][name] if r[2] < MIN_CALLS]
        xs, ys = [xpos(r[1]) for r in rows], [r[3] for r in rows]
        ax.plot(xs, ys, color=col, lw=0.9, zorder=5)
        ax.plot(xs, ys, lw=0, marker=mk, ms=2.6, color=col, mec="white", mew=0.35, zorder=6)
        ax.annotate(lab, (xs[-1], ys[-1]), xytext=off, textcoords="offset points", fontsize=5.0,
                    ha="left", va="center", color=ink(col, 0.35 if name == "gpt-oss 20B" else 0.15))
    Q["dropped"] = dropped
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7])
    ax.set_xticklabels(["<2", "2–4", "4–8", "8–16", "16–32", "32–64", "64–128"], fontsize=5.0, rotation=0)
    ax.set_xlim(0.55, 7.45)
    ax.set_ylim(0.4, 1.02)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(qlabel or "Coordinator's prompt tokens per call (thousands)", labelpad=1.0)
    ax.set_ylabel("Order quality (share useful)", labelpad=1.5)
    # v36: the right plot shows coordinators only, one thin line per smaller model (not their mean)
    ax.text(0.0, 1.03, "coordinators only; thin lines, each smaller model", transform=ax.transAxes, fontsize=5.4,
            ha="left", va="bottom", color=ns.INK2)
    return axes + [ax], Q


def prepare(do_dump=False):
    """the stored and replayed data of a to e (selection rule above); v38: split from main so that other figures can
    draw the same panels"""
    D = parse_results(RESULTS.read_text())
    seed, scores, means, dev = pick_seed()
    best, med, nmed, calls = pick_tick(stored(COORD_DIR, seed))
    tick = best[1]
    C = replay("coordinator", seed, tick)
    M = replay("mosaic", seed, tick)
    if do_dump:
        dump(seed, tick, C, M)
    cls_c = [classify(r) for _, _, r in C["assign"]]
    cls_m = [classify(r) for _, _, r in M["assign"]]
    assert len(cls_c) == best[2] and cls_c.count("duplicate") == best[5] and cls_c.count("stale") == best[6]
    tok_c = next(c[3] for c in C["calls"] if c[2] == -1)
    wc, wm = episode_waste(C["stored"], own=False), episode_waste(M["stored"], own=True)
    aid, tok_d, toks = pick_decider(M)
    return dict(D=D, seed=seed, scores=scores, means=means, dev=dev, best=best, med=med, nmed=nmed, calls=calls,
                tick=tick, C=C, M=M, cls_c=cls_c, cls_m=cls_m, tok_c=tok_c, wc=wc, wm=wm, aid=aid, tok_d=tok_d,
                toks=toks)


ACCENT_TEXT = ("bar at the left: the coordinator's panels (a, c)", "neighbour-only Mosaic's panels (b, d)")


def draw_episode(fig, L, R, MAP=68.0, MY=6.2, XR=92.0, heads=None, accent_text=ACCENT_TEXT):
    """a to d: the two maps of one tick, their key and the two calls; heads: four (letter, title) pairs or None for
    the v37 heads. Returns the y (mm) of the bottom of the cards and the excerpt facts."""
    import matplotlib.pyplot as plt
    import nature_style as ns
    import nature_picto as P
    import nature_typeset as nt
    W, H = L.W, L.H
    tick, C, M, cls_c, cls_m, tok_c = R["tick"], R["C"], R["M"], R["cls_c"], R["cls_m"], R["tok_c"]
    aid, tok_d, toks = R["aid"], R["tok_d"], R["toks"]
    cc, cm = ns.COL["coordinator"], ns.COL["Mosaic, neighbour-only"]
    if heads is None:
        heads = [("a", f"**Coordinator.** Tick {tick}: one call reads every report and orders every idle drone"),
                 ("b", f"**Neighbour-only Mosaic.** Tick {tick}: each idle drone chooses for itself"),
                 ("c", "**Coordinator's call.** Every report in, an order for every idle drone out"),
                 ("d", "**Mosaic drone's call.** Its own and its neighbours' records in, one choice out")]
    # ---------------------------------------------------------------- a, b: the maps
    # v30 (co-author item 5 and 'lighten'): maps 68 mm instead of 56; beside each map only this tick's counts; the
    # whole-episode counts moved to the legend
    KM = MAP / 56.0
    L.head(1.0, MY - 5.6, *heads[0])
    L.head(XR, MY - 5.6, *heads[1])

    def accent(x, y0, y1, col):
        L.fig.add_artist(plt.Line2D([x / W, x / W], [1 - y0 / H, 1 - y1 / H], color=col, lw=2.0,
                                    solid_capstyle="butt", transform=fig.transFigure))
    accent(1.0, MY, MY + MAP, cc)
    accent(XR, MY, MY + MAP, cm)
    axa = L.ax(2.6, MY, MAP, MAP)
    draw_map(axa, C, "coordinator", KM)
    axb = L.ax(XR + 1.6, MY, MAP, MAP)
    draw_map(axb, M, "Mosaic", KM)
    nd, nu, ns_ = cls_c.count("duplicate"), cls_c.count("useful"), cls_c.count("stale")
    side_counts(L, 2.6 + MAP + 2.0, MY + 1.0, min(17.0, XR - MAP - 5.0), [
        ("One call", None, True),
        (f"{tok_c:,} tokens in", None, False),
        (f"{len(cls_c)} orders out", None, False),
        None,
        (f"{nu} useful", "useful", False),
        (f"{nd} duplicate", "duplicate", False),
        (f"{ns_} stale", "stale", False)], size=5.6)
    md, mu, ms_ = cls_m.count("duplicate"), cls_m.count("useful"), cls_m.count("stale")
    side_counts(L, XR + 1.6 + MAP + 2.0, MY + 1.0, 16.4, [
        (f"{WORDS[len(cls_m)].capitalize()} calls", None, True),
        (f"{min(toks):,} to {max(toks):,}\ntokens in each", None, False),
        ("one choice each", None, False),
        None,
        (f"{mu} useful", "useful", False),
        (f"{md} duplicate", "duplicate", False),
        (f"{ms_} stale", "stale", False),
        None,
        (f"{len(M['links'])} radio links", None, False)], size=5.6)
    # key (glyph sizes as in the maps: marker sizes in points are diameters)
    kv = L.canvas(1.0, MY + MAP + 0.9, 178.0, 7.8)      # v36: two rows (the second names the accent bars)
    rend = fig.canvas.get_renderer()
    pt = KM / P.MM_PT                                             # mm per point, scaled as the maps' markers
    xk = [1.6]

    def item(draw, w, text):
        draw(xk[0])
        t = P.text(kv, xk[0] + w + 0.9, 2.0, text, 5.6)
        xk[0] += w + 0.9 + t.get_window_extent(rend).width / fig.dpi * 25.4 + 3.6
    item(lambda x: P.circle(kv, x + 1.45 * pt, 2.0, 1.45 * pt, fill=DRONE_INK, z=5), 2.9 * pt,
         "drone ordered or choosing")
    item(lambda x: P.circle(kv, x + 1.0 * pt, 2.0, 1.0 * pt, fill="white", edge="#8A8A8A", lw=0.5, z=5), 2.0 * pt,
         "other drone")
    item(lambda x: P.rect(kv, x, 2.0 - 1.6 * pt, 3.2 * pt, 3.2 * pt, fill=P.INK, z=5), 3.2 * pt, "base")

    def victims(x):
        for k, w_ in enumerate((1, 4)):
            r_ = (1.7 + 0.85 * w_) / 2 * pt
            P.circle(kv, x + [0.6, 3.0][k], 2.0, r_, fill=P.INK, z=5)
        P.circle(kv, x + 5.6, 2.0, (1.7 + 0.85 * 2) / 2 * pt, fill="white", edge=P.INK, lw=0.5, z=5)
    wmax = max(x["normal"] + x["trapped"] for cap in (C, M) for x in cap["snap"]["sites"])
    item(victims, 6.4, f"victims waiting (1 to {wmax}), site found / not yet found")
    item(lambda x: P.circle(kv, x + 1.0, 2.0, 1.0, fill=None, edge=USEFUL, lw=0.9, z=5), 2.0,
         RING_TEXT)
    item(lambda x: P.text(kv, x + 0.6, 2.0, "2", 5.6, ha="center"), 1.2, "two drones")
    item(lambda x: P.rect(kv, x, 1.1, 1.8, 1.8, fill="#F6C9A8", z=5), 1.8, "fire")
    item(lambda x: P.line(kv, [(x, 2.0), (x + 4.0, 2.0)], "#9A9A9A", 0.4, ls=(0, (1.6, 1.2))), 4.0, "radio link")
    assert xk[0] < 179.5, xk
    # v36: the coloured bars at the left of a to d, named once
    P.rect(kv, 1.6, 4.8, 0.7, 2.6, fill=cc, z=5)
    t = P.text(kv, 3.2, 6.1, accent_text[0], 5.6)
    x2 = 3.2 + t.get_window_extent(rend).width / fig.dpi * 25.4 + 3.6
    P.rect(kv, x2, 4.8, 0.7, 2.6, fill=cm, z=5)
    t2 = P.text(kv, x2 + 1.6, 6.1, accent_text[1], 5.6)
    if OVERLAY_TEXT:                 # v38: name the overlay of an other drone on a found site, in the second key row
        x3 = x2 + 1.6 + t2.get_window_extent(rend).width / fig.dpi * 25.4 + 3.6
        r3 = (1.7 + 0.85 * 2) / 2 * pt
        P.circle(kv, x3 + r3, 6.1, r3, fill=P.INK, z=5)
        P.circle(kv, x3 + r3, 6.1, 1.0 * pt, fill="white", edge="#8A8A8A", lw=0.5, z=6)
        P.text(kv, x3 + 2 * r3 + 0.9, 6.1, OVERLAY_TEXT, 5.6)
    # ---------------------------------------------------------------- c, d: the calls, shortened
    RY = MY + MAP + 10.0
    L.head(1.0, RY, *heads[2])
    L.head(XR, RY, *heads[3])
    CW, CY = 86.0, RY + 5.6
    pc = L.canvas(2.6, CY, CW, 40)
    maxc = int((CW - 2 * 1.3) / (5.6 / pc.mm2pt * P.CHAR_W))
    X = coord_excerpt(C, maxc, maxc)                 # the facts of the call (counts, the duplicate order)
    X["tok"] = tok_c
    hc = nt.excerpt_card(pc, 0.0, 0.0, CW, coord_short(C, X, maxc),
                      foot=f"Option {X['opt']}: {X['heading']} drones there for {X['waiting']} victims")
    assert X["aid"] is not None and ORD[X["row"][5] + 1]
    pd_ = L.canvas(XR + 1.6, CY, CW, 40)
    Y = mosaic_excerpt(M, aid, maxc, maxc)
    rec_m = re.search(r"\((\d+) waiting.*?at tick (\d+);", Y["chosen"])
    foot = None
    if Y["cls"] != "useful" and rec_m:
        sm = next(x for x in M["snap"]["sites"] if x["sid"] == Y["row"][4])
        foot = f"Its record: {rec_m.group(1)} waiting, in truth {sm['normal'] + sm['trapped']}"
    hd = nt.excerpt_card(pd_, 0.0, 0.0, CW, mosaic_short(M, aid, Y, tok_d, maxc), foot=foot)
    accent(1.0, CY, CY + hc, cc)
    accent(XR, CY, CY + hd, cm)
    return max(CY + hc, CY + hd), X, Y


def main():
    import matplotlib.pyplot as plt
    import nature_style as ns
    import nature_picto as P
    import nature_typeset as nt
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="nat_fig9_readwrite")
    ap.add_argument("--outdir", default="")
    ap.add_argument("--dump", action="store_true", help="print the tick's prompts, replies and assignments")
    a = ap.parse_args()
    R = prepare(a.dump)
    D, tick, C, M, cls_c, cls_m, tok_c = R["D"], R["tick"], R["C"], R["M"], R["cls_c"], R["cls_m"], R["tok_c"]
    seed, scores, means, dev, best, med, nmed, calls = (R[k] for k in ("seed", "scores", "means", "dev", "best", "med",
                                                                     "nmed", "calls"))
    wc, wm, aid, tok_d, toks = R["wc"], R["wm"], R["aid"], R["tok_d"], R["toks"]
    ns.apply()
    W, H = 180.0, 170.0
    fig = plt.figure(figsize=(W * ns.MM, H * ns.MM))
    L = P.Layout(fig, W, H)
    bottom, X, Y = draw_episode(fig, L, R)
    # ---------------------------------------------------------------- e: the load as the team grows
    EY = bottom + 3.2
    L.head(1.0, EY, "e", "**Load per call.** A coordinator's call grew with the team, and a Mosaic drone's barely grew")
    axes, Q = panel_e(L, D, 13.0, EY + 12.0, H - (EY + 12.0) - 7.5, legend_y=EY + 5.2)   # v36: 2 mm lower
    nt.harmonize(fig)
    ns.lint(fig)
    ns.save(fig, a.out, outdir=a.outdir or None, tight=False)
    # provenance printout (copied into paper_nature/notes/fig9_draft.md)
    print(f"seed rule: scores {scores}; means {means}; summed deviations {dev}; seed {seed}")
    print(f"tick rule: {len(calls)} calls from tick {FIRST_TICK}; wasted shares {sorted(c[7] for c in calls)}; "
          f"lower median {med:.3f}; median drones ordered {nmed}; chosen call {best}")
    print(f"coordinator tick {tick}: {len(cls_c)} orders {dict((k, cls_c.count(k)) for k in CLS_COL)}; prompt tokens "
          f"{tok_c}; excerpt facts {dict((k, X[k]) for k in ('aid', 'opt', 'n_drones', 'n_sites', 'n_areas', 'n_options', 'n_idle', 'waiting', 'heading', 'where'))}")
    print(f"Mosaic tick {tick}: {len(cls_m)} choices {dict((k, cls_m.count(k)) for k in CLS_COL)}; prompt tokens {toks};"
          f" links {len(M['links'])}; decider {aid} ({tok_d} tokens) chose {Y['dec']} ({Y['cls']}, row {Y['row']});"
          f" news of {Y['n_news']} drones; {Y['n_options']} options")
    print(f"episodes: coordinator {wc}, {len(calls) + 1} calls with orders, score {C['result']['score']:.4f}, "
          f"victims {C['result']['victims']}; Mosaic {wm}, {M['stored']['llm']['calls']} calls, "
          f"score {M['result']['score']:.4f}")
    print(f"bars: coordinator L {D['coord_L']} B {D['coord_B']}; Mosaic L {D['mosaic_L']}")
    print(f"e: Argon L {D['argon_L_w']} -> {D['argon_L']}; Argon B {D['argon_B_w']} -> {D['argon_B']}; fade "
          f"{D['fade_L_w']} -> {D['fade_L']}; quality bins {Q}")


if __name__ == "__main__":
    main()
