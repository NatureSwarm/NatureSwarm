#!/usr/bin/env python3
"""Run the pre-registered clean replication of the text-based team task (registrations/prereg_text_task_clean.md).

A thin wrapper around the registered runner scripts/nc_text_run.py (unchanged): the same episodes, calls, client, cache,
retries, ledger rows, reserves and live guard, with
  - teams from the clean generator (textenv.cases.make_team(..., clean=True)): the two cues removed, all else equal;
  - its own directory experiments/nc/text_task_clean (episodes, spend.jsonl, held/, dry_run.json, cue_check.json);
  - a hard cap of US$40 for the whole study (no episode starts above US$38 with reserves; live guard at US$39.50);
  - the per-case coordinator design ("percase", one call per case) as stage SP;
  - stages S1 (three cheap models x five designs), SP (three cheap models x per-case coordinator), S2 (Gemini 4 Argon
    coordinator, 64 agents), S4 (Argon neighbour exchange, 64 agents), S3 (Argon coordinator, 4 agents), in that
    priority order.

  python3 scripts/nc_text_clean_run.py dry                  # rule-based dry run (no call): prompts, calls, ceilings
  python3 scripts/nc_text_clean_run.py cues                 # template-aware cue rules on the old and clean generators
  python3 scripts/nc_text_clean_run.py project              # cost projections and the budget rule
  python3 scripts/nc_text_clean_run.py plan --stage S1
  python3 scripts/nc_text_clean_run.py run --stage S1 --models gemini-2.5-flash-lite --parallel 8 --concurrency 8
  python3 scripts/nc_text_clean_run.py status
The runner prints no accuracy.
"""
from __future__ import annotations

import sys as _sys, os as _os; _sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from _root import enter, fig_out, package_root, paper_root; enter()  # noqa  [paper/_root.py]
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = paper_root()
sys.path.insert(0, str(package_root()))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import nc_text_run as R  # noqa: E402  (the registered runner; its module globals are re-pointed below)
from natureswarm.natureenv.common import stable_seed  # noqa: E402
from natureswarm.textenv import cases as TC  # noqa: E402
from natureswarm.textenv import cues as CU  # noqa: E402
from natureswarm.textenv import team as TT  # noqa: E402

OUT = ROOT / "experiments/nc/text_task_clean"
CUES = OUT / "cue_check.json"
HARD_CAP, CEILING, GUARD_MARGIN = 40.0, 38.0, 0.5
DESIGNS5 = list(TT.DESIGNS)                       # the five registered designs (S1)
DESIGNS = DESIGNS5 + ["percase"]                  # with the per-case coordinator (SP)
PRIORITY = ["S1", "SP", "S2", "S4", "S3"]
ARGON_STAGES = ("S2", "S4", "S3")


class _CleanTC:
    """textenv.cases with make_team fixed to the clean variant (everything else delegated)."""

    def __getattr__(self, k):
        return getattr(TC, k)

    @staticmethod
    def make_team(n, inst, team):
        return TC.make_team(n, inst, team, clean=True)


def configure():
    """Point the registered runner at this study (idempotent)."""
    R.OUT = OUT
    R.EP = OUT / "episodes"
    R.LEDGER = OUT / "spend.jsonl"
    R.HELD = OUT / "held"
    R.DRY = OUT / "dry_run.json"
    R.HARD_CAP, R.CEILING, R.GUARD_MARGIN = HARD_CAP, CEILING, GUARD_MARGIN
    R.DESIGNS = list(DESIGNS)
    R.TC = _CleanTC()
    R.stage_jobs = stage_jobs
    R.project = project
    R.status = status
    R._LEDGER_CACHE.update(t=0.0, usd=0.0)


def stage_jobs(stage: str) -> list:
    if stage == "S1":
        return R.jobs(DESIGNS5, R.CHEAP)
    if stage == "SP":
        return R.jobs(["percase"], R.CHEAP)
    if stage == "S2":
        return R.jobs(["coordinator"], [R.ARGON], [64])
    if stage == "S3":
        return R.jobs(["coordinator"], [R.ARGON], [4])
    if stage == "S4":
        return R.jobs(["neighbour"], [R.ARGON], [64])
    raise ValueError(stage)


def s2_ratio(dry=None):
    """Measured list price of S2 over its dry-run 'mean' projection, once S2 has finished (else None)."""
    js = stage_jobs("S2")
    if not all(R.done(j) for j in js):
        return None
    dry = dry or R._dry()
    proj = sum(R.project_job(j, dry)[0] for j in js)
    meas = sum(json.loads(R.path(j).read_text()).get("list_usd", 0.0) for j in js)
    return meas / proj if proj > 0 else None


def project():
    """The budget rule: in the priority order S1, SP, S2, S4, S3, a stage may start if the ledger total, plus the 'high'
    projection of what the stages before it in that order still have to run, plus 1.25 x its own 'mean' projection is at
    most US$38. Once S2 has finished, the Argon projections of S4 and S3 are scaled by S2's measured / projected ratio."""
    dry = R._dry()
    led = R.ledger_total()
    ratio = s2_ratio(dry)
    out = {"ledger": round(led, 4), "s2_ratio": None if ratio is None else round(ratio, 4)}
    prior_high = 0.0
    for st in PRIORITY:
        p = R.projection(st, dry)
        if ratio is not None and st in ("S4", "S3"):
            p = dict(p, mean=p["mean"] * ratio, high=p["high"] * ratio)
        rule = led + prior_high + 1.25 * p["mean"]
        allowed = rule <= CEILING
        out[st] = {**{k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items()}, "rule": round(rule, 3),
                   "allowed": allowed}
        if allowed:
            prior_high += p["high"]
    print(json.dumps(out, indent=1))
    return out


def status():
    rows = R.ledger_rows()
    print(f"ledger ${R.ledger_total():.3f} (episodes {sum(1 for r in rows if r.get('row') == 'episode')}, failed attempts "
          f"{sum(1 for r in rows if r.get('row') == 'failed_attempt')}); held ${R.held_total():.3f}; "
          f"disk {R.free_gb():.1f} GB free")
    for st in PRIORITY:
        js = stage_jobs(st)
        c = Counter((j[1], j[0]) for j in js if R.done(j))
        tot = Counter((j[1], j[0]) for j in js)
        print(st, f"{sum(c.values())}/{len(js)}",
              {f"{m.split('/')[-1]}|{d}": f"{c[(m, d)]}/{v}" for (m, d), v in tot.items()})


# ----------------------------------------------------------------------------- cue checks (no model call)
def cue_check(out: Path = CUES) -> dict:
    """Template-aware cue rules (textenv/cues.py) on every case of the study, default ('old') and clean generators:
    the cue rule with all six documents of a case; the cue rule, the shared-item rule and the cue-aware reader on far
    cases with the documents within two steps of home (what neighbour exchange reads); generator counts; and the
    information ceilings (oracle policy) and cue-aware ceilings (cue policy) of every design. No model is called."""
    res = {}
    for gen in ("old", "clean"):
        cl = gen == "clean"
        g = defaultdict(Counter)
        for n in R.SIZES:
            for i in R.INSTANCES:
                for t in TC.teams_for(n, i):
                    tm = TC.make_team(n, i, t, clean=cl)
                    for c in tm.cases:
                        k = c.idx
                        r = random.Random(stable_seed("cue-check", gen, n, i, t, k))
                        a = g[str(n)]
                        a["cases"] += 1
                        a["subject_is_culprit"] += int(c.subject == c.culprit)
                        if c.mislead == "accusation":
                            a["accusations"] += 1
                            a["accused_is_culprit"] += int(c.accused == c.culprit)
                        sh = Counter(c.items.values())
                        a["clue_item_unique_shared"] += int([it for it, v in sh.items() if v == 2] == [c.item])
                        a["cue_rule_all"] += int(CU.cue_rule(tm, k, tm.case_docs(k), r) == c.culprit)
                        a["least_mentioned_case"] += int(CU.mention_rule(tm, k, tm.case_docs(k), r) == c.culprit)
                        if c.far:
                            home = TC.visible(tm, k, TT.RADIUS)
                            a["far"] += 1
                            a["far_consistent2"] += int(len(TC.consistent(c, home)) == 2)
                            a["cue_rule_far_home"] += int(CU.cue_rule(tm, k, home, r) == c.culprit)
                            a["cue_reader_far_home"] += int(CU.cue_reader(tm, k, home, r) == c.culprit)
                            a["least_mentioned_far_home"] += int(CU.mention_rule(tm, k, home, r) == c.culprit)
                            s = CU.shared_rule(tm, k, home, r)
                            if s is not None:
                                a["far_inventory_home"] += 1
                                a["shared_rule_far_home"] += int(s == c.culprit)
        ceil = {}
        for n in R.SIZES:
            for d in DESIGNS:
                cnt = Counter()
                for i in R.INSTANCES:
                    for t in TC.teams_for(n, i):
                        tm = TC.make_team(n, i, t, clean=cl)
                        for pn, pol in (("oracle", TT.oracle_policy(0)), ("cue", CU.cue_policy(0))):
                            rec = TT.run_episode(tm, d, "dry", TT.Caller(None, "dry", policy=pol))
                            cnt[pn] += sum(x["correct"] for x in rec["cases"])
                            cnt[pn + "_far"] += sum(x["correct"] for x in rec["cases"] if x["far"])
                        cnt["cases"] += n
                        cnt["far"] += sum(c.far for c in tm.cases)
                ceil[f"{d}|{n}"] = {"oracle": cnt["oracle"] / cnt["cases"], "cue": cnt["cue"] / cnt["cases"],
                                    "oracle_far": cnt["oracle_far"] / cnt["far"] if cnt["far"] else None,
                                    "cue_far": cnt["cue_far"] / cnt["far"] if cnt["far"] else None}
            print(gen, n, {d: (round(ceil[f'{d}|{n}']['oracle'], 3), round(ceil[f'{d}|{n}']['cue'], 3))
                           for d in DESIGNS}, flush=True)
        res[gen] = {"counts": {n: dict(v) for n, v in g.items()}, "ceilings": ceil}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    return res


DENOM = {"subject_is_culprit": "cases", "accused_is_culprit": "accusations", "clue_item_unique_shared": "cases",
         "cue_rule_all": "cases", "least_mentioned_case": "cases", "far_consistent2": "far",
         "cue_rule_far_home": "far", "cue_reader_far_home": "far", "least_mentioned_far_home": "far",
         "shared_rule_far_home": "far_inventory_home"}


def summary(counts: dict) -> dict:
    """shares over every size: key -> (share, numerator, denominator)"""
    tot = Counter()
    for c in counts.values():
        tot.update(c)
    return {k: (round(tot[k] / tot[d], 3) if tot[d] else None, tot[k], tot[d]) for k, d in DENOM.items()}


def main():
    configure()
    if len(sys.argv) > 1 and sys.argv[1] == "cues":
        r = cue_check()
        for gen, v in r.items():
            print(gen, summary(v["counts"]))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "dry":
        R.dry(R.DRY)          # explicit path: nc_text_run.dry's default argument is the original study's file
        return
    R.main()


if __name__ == "__main__":
    main()
