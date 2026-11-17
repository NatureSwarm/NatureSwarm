"""Episodes whose results are pinned (tests/test_golden.py).

The environments in this package were copied from the code that produced the paper's results, with only their import
lines changed. To show that nothing else changed, 660 episodes that cover every mission family, every design and
every study module were run with model-free policies in the original code, and a digest of each full result (the
mission's result dictionary and the engine's call statistics) was stored in tests/golden/episodes.json. The test
replays the same episodes in this package and compares the digests.

cases(ns) returns (name, thunk) pairs; each thunk runs one episode and returns its result. load() gathers the modules
the cases use.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import re
from types import SimpleNamespace


def load(prefix: str = "natureswarm.") -> SimpleNamespace:
    def imp(name):
        return importlib.import_module(prefix + name)
    ns = SimpleNamespace(prefix=prefix)
    ns.common = imp("natureenv.common")
    ns.nmissions = imp("natureenv.missions")
    ns.nclassic = imp("natureenv.classic")
    ns.nroost = imp("natureenv.roost")
    ns.nfixes = imp("natureenv.fixes")
    ns.nrouter = imp("natureenv.router")
    ns.nscaling = imp("natureenv.scaling")
    ns.nspan = imp("natureenv.span")
    ns.nrt = imp("natureenv.realtime")
    ns.nrun = imp("natureenv.run")
    ns.rmissions = imp("rescueenv.missions")
    ns.rclassic = imp("rescueenv.classic")
    ns.ct = imp("rescueenv.code_threshold")
    ns.hd = imp("rescueenv.heuristic_drone")
    ns.orgs = imp("rescueenv.orgs")
    ns.roost = imp("rescueenv.roost")
    ns.fixes = imp("rescueenv.fixes")
    ns.router = imp("rescueenv.router")
    ns.router_obs = imp("rescueenv.router_obs")
    ns.span = imp("rescueenv.span")
    ns.E = imp("rescueenv.evo_regimes")
    ns.MA = imp("rescueenv.mosaic_adapt")
    ns.CP = imp("rescueenv.centre_plus")
    ns.CW = imp("rescueenv.coupled")
    ns.RT = imp("rescueenv.realtime")
    ns.RC = imp("rescueenv.realtime_crossing")
    ns.FS = imp("rescueenv.frontier_span")
    ns.PS = imp("rescueenv.planner_std")
    ns.CC = imp("rescueenv.centre_cadence")
    ns.CB = imp("rescueenv.centre_batched")
    ns.RP = imp("rescueenv.read_padding")
    ns.team = imp("textenv.team")
    ns.tcases = imp("textenv.cases")
    ns.cues = imp("textenv.cues")
    return ns


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()[:16]


def orders_policy(ns):
    """Random decisions and a valid random order for every agent a coordinator prompt asks about (the dry-run policy
    of the studies)."""
    rp = ns.nrun.random_policy

    def pol(d, rng):
        out = rp(d, rng)
        for lab in ("DRONE", "SCOUT", "AGENT", "GROUP", "CLUSTER"):
            for i in re.findall(rf"^{lab} (\d+): <option number", d.prompt, flags=re.M):
                out[f"{lab.lower()}{i}"] = rng.randint(0 if lab in ("GROUP", "CLUSTER") else 1, d.n_options)
        if "RECOMMEND:" in d.prompt:
            out["recommend"] = rng.randint(0, d.n_options)
        if "FOCUS:" in d.prompt:
            out["focus"] = rng.randint(1, d.n_options)
        return out
    return pol


def accept_policy(ns):
    def pol(d, rng):
        out = {}
        if ns.CP.PROPOSAL_HEAD in d.prompt:
            out.update({f"drone{a}": o for a, o in ns.CP.parse_proposal(d.prompt).items()})
        return out
    return pol


def cases(ns, level: str = "full"):
    DE, TE = ns.common.DecisionEngine, ns.nrt.TimedEngine
    rnd = orders_policy(ns)

    def eng(policy, seed, **kw):
        return DE(None, "classic", policy=policy, base_seed=seed, **kw)

    def stats(e, res):
        return {"result": res, "llm": e.stats()}

    out = []

    def add(name, fn):
        out.append((name, fn))

    # ------------------------------------------------------------------ NatureEnv: the 24 missions, six designs
    def nature(mission, org, seed, policy=None):
        def fn():
            e = eng(policy or ns.nclassic.classic_policy, seed)
            fam, _ = ns.nmissions.spec(mission)
            opp = eng(policy or ns.nclassic.classic_policy, seed + 7919) if fam == "compete" else None
            return stats(e, ns.nmissions.make(mission, ns.common.ORGS[org], e, seed, opp_engine=opp).run())
        return fn
    for mission in ns.nmissions.MISSIONS:
        for org in ns.common.MAIN_ORGS:
            add(f"nature/{mission}/{org}/s0", nature(mission, org, 0))
    for mission in ("nest-k7-static", "forage-patchy", "migrate-f30-hawks"):
        for org in ns.common.KNOCKOUTS + ns.common.VARIANTS + ns.common.ITERATED + ns.common.REVIEW + ns.common.SPLIT:
            add(f"nature/{mission}/{org}/s1", nature(mission, org, 1))
    for mission in ns.nmissions.TARGETED:
        for org in ("hierarchy", "bee", "board"):
            add(f"nature/{mission}/{org}/s2", nature(mission, org, 2))

    def nroost(mission, version, seed):
        def fn():
            e = eng(rnd, seed)
            fam, _ = ns.nmissions.spec(mission)
            opp = eng(rnd, seed + 7919) if fam == "compete" else None
            return stats(e, ns.nroost.make(mission, version, e, seed, opp_engine=opp).run())
        return fn
    for mission in ("nest-k7-static", "nest-k7-liars", "forage-renew", "trail-block", "compete-patchy-vs-hierarchy",
                    "migrate-f10-hawks"):
        for version in ("roost-v1", "roost-v3", "roost-v4"):
            add(f"nature-roost/{mission}/{version}/s0", nroost(mission, version, 0))

    def nfix(mission, version, seed):
        def fn():
            e = eng(rnd, seed)
            return stats(e, ns.nfixes.make(mission, version, e, seed).run())
        return fn
    for version in ns.nfixes.VERSIONS:
        for mission in ("nest-k7-static", "forage-patchy", "migrate-f30-hawks"):
            add(f"nature-fix/{mission}/{version}/s0", nfix(mission, version, 0))

    def nrouter(mission, version, seed):
        def fn():
            e = eng(rnd, seed)
            return stats(e, ns.nrouter.make(mission, version, e, seed).run())
        return fn
    for version in list(ns.nrouter.VERSIONS)[:2]:
        for mission in ("nest-k7-liars", "trail-block", "migrate-f30-hawks"):
            add(f"nature-router/{mission}/{version}/s0", nrouter(mission, version, 0))

    def nspan(mission, design, n, seed):
        def fn():
            e = eng(rnd, seed)
            return stats(e, ns.nspan.make(mission, design, e, seed, n).run())
        return fn
    for mission in ("nest-k7", "nest-k28", "forage-wide"):
        for design in ns.nspan.DESIGNS:
            add(f"nature-span/{mission}/{design}/n30/s0", nspan(mission, design, 30, 0))

    # ------------------------------------------------------------------ RescueEnv: single-base missions
    def rescue(mission, org, seed):
        def fn():
            e = eng(ns.rclassic.classic_policy, seed, max_output_tokens=700)
            return stats(e, ns.rmissions.make(mission, ns.orgs.ORGS[org], e, seed).run())
        return fn
    for mission in ns.rmissions.MISSIONS:
        for org in ns.orgs.MAIN_ORGS:
            add(f"rescue/{mission}/{org}/s0", rescue(mission, org, 0))
    for mission in ns.rmissions.ROBUST_MISSIONS:
        for org in ns.orgs.MAIN_ORGS + ns.orgs.VARIANTS:
            add(f"rescue/{mission}/{org}/s1", rescue(mission, org, 1))
    for org in ns.orgs.KNOCKOUTS:
        add(f"rescue/rescue-clustered/{org}/s2", rescue("rescue-clustered", org, 2))

    def rroost(mission, seed, version="roost-v1"):
        def fn():
            e = eng(ns.hd.heuristic_policy, seed)
            return stats(e, ns.roost.make(mission, version, e, seed).run())
        return fn

    def rfix(mission, seed, version="threshold2-v2"):
        def fn():
            e = eng(ns.ct.code_threshold_policy if version.startswith("threshold2") else rnd, seed)
            return stats(e, ns.fixes.make(mission, version, e, seed).run())
        return fn

    def radapt(mission, seed):
        def fn():
            e = eng(rnd, seed)
            return stats(e, ns.MA.make(mission, ns.MA.NAME, e, seed).run())
        return fn

    def rrouter(mission, seed, version):
        def fn():
            e = eng(rnd, seed)
            return stats(e, ns.router.make(mission, version, e, seed).run())
        return fn

    def rplanner(mission, seed, constraints=None):
        def fn():
            e = (TE(None, "gemini-2.5-flash-lite", policy=ns.PS.no_call, base_seed=seed, constraints=constraints)
                 if constraints is not None else eng(ns.PS.no_call, seed))
            return stats(e, ns.PS.make(mission, e, seed, constraints).run())
        return fn
    for mission in ("rescue-clustered", "rescue-wildfire", "rescue-misinfo", "rescue-blackout", "rescue-basefail"):
        add(f"rescue-roost/{mission}/roost-v1/s3", rroost(mission, 3))
        add(f"rescue-roost/{mission}/roost-v2/s3", rroost(mission, 3, "roost-v2"))
        for version in ns.fixes.VERSIONS:
            add(f"rescue-fix/{mission}/{version}/s3", rfix(mission, 3, version))
        add(f"rescue-adapt/{mission}/s3", radapt(mission, 3))
        add(f"rescue-planner/{mission}/s3", rplanner(mission, 3))
        for version in list(ns.router.VERSIONS)[:2]:
            add(f"rescue-router/{mission}/{version}/s3", rrouter(mission, 3, version))

    def robs(mission, seed):
        def fn():
            e = eng(rnd, seed)
            return stats(e, ns.router_obs.make(mission, ns.router_obs.NAME, e, seed).run())
        return fn
    if hasattr(ns.router_obs, "make") and hasattr(ns.router_obs, "NAME"):
        for mission in ("rescue-clustered", "rescue-basefail"):
            add(f"rescue-router-obs/{mission}/s3", robs(mission, 3))

    # ------------------------------------------------------------------ RescueEnv: district worlds
    def span(world, n, design, seed):
        def fn():
            pol = {"threshold2-v2": ns.ct.code_threshold_policy, "roost-v1": ns.hd.heuristic_policy}.get(design, rnd)
            e = eng(pol, seed, max_output_tokens=700)
            return stats(e, ns.span.make(world, n, design, e, seed).run())
        return fn
    sizes = (8, 16, 32) if level == "full" else (8, 16)
    for world in ("simple", "complex"):
        for n in sizes:
            for design in ns.span.DESIGNS:
                add(f"span/{world}-{n}/{design}/s0", span(world, n, design, 0))
    if level == "full":
        for design in ("hierarchy", "threshold2-v2", "roost-v1"):
            add(f"span/simple-64/{design}/s1", span("simple", 64, design, 1))

    def genome_case(regime, g, seed, tag):
        def fn():
            e = eng(rnd, seed, max_output_tokens=700)
            return stats(e, ns.E.make(regime, g, e, seed).run())
        return fn
    import random as _random
    rng = _random.Random(20261116)
    for i in range(8):
        g = ns.E.random_genome(rng)
        for regime in ("R0", "R2"):
            add(f"evo/{regime}/{ns.E.key(g)}/g{i}/s200", genome_case(regime, g, 200, i))
    for name, g in ns.E.NAMED.items():
        add(f"evo/R0/named-{name}/s201", genome_case("R0", g, 201, name))
    if level == "full":
        for name in ("coordinator", "mosaic", "threshold2", "wolf"):
            add(f"evo/R1/named-{name}/s200", genome_case("R1", ns.E.NAMED[name], 200, name))
        add("evo/R1/con-f10/s200", genome_case("R1", ns.MA.con_f10_genome(), 200, "conf10"))

    def adapt_span(world, n, seed):
        def fn():
            e = eng(rnd, seed, max_output_tokens=700)
            return stats(e, ns.MA.make_span(world, n, ns.MA.NAME, e, seed).run())
        return fn

    def conf10(world, n, seed):
        def fn():
            e = eng(ns.hd.heuristic_policy, seed, max_output_tokens=700)
            return stats(e, ns.MA.make_con_f10(ns.span.span_config(world, n), e, seed).run())
        return fn
    for world, n in (("simple", 8), ("simple", 16), ("complex", 32)):
        add(f"adapt-span/{world}-{n}/s600", adapt_span(world, n, 600))
        add(f"con-f10/{world}-{n}/s600", conf10(world, n, 600))

    def centre(world, n, design, seed, policy=None):
        def fn():
            e = eng(policy or rnd, seed, max_output_tokens=700)
            return stats(e, ns.CP.make(world, n, design, e, seed).run())
        return fn

    def tool(world, n, seed, accept):
        def fn():
            e = eng(accept_policy(ns) if accept else rnd, seed, max_output_tokens=700)
            return stats(e, ns.CP.make_tool(world, n, e, seed).run())
        return fn
    for world, n in (("simple", 8), ("complex", 16), ("simple", 32)):
        for design in ns.CP.DESIGNS:
            add(f"centre/{world}-{n}/{design}/s0", centre(world, n, design, 0))
        add(f"centre/{world}-{n}/centre-tool-random/s0", tool(world, n, 0, False))
        add(f"centre/{world}-{n}/centre-tool-accept/s0", tool(world, n, 0, True))

    def cadence(world, n, seed):
        def fn():
            e = eng(rnd, seed, max_output_tokens=700)
            return stats(e, ns.CC.make(world, n, e, seed).run())
        return fn

    def batched(world, n, seed):
        def fn():
            e = eng(rnd, seed, max_output_tokens=700)
            return stats(e, ns.CB.make(world, n, e, seed).run())
        return fn
    for world, n in (("simple", 8), ("complex", 16)):
        add(f"cadence/{world}-{n}/s0", cadence(world, n, 0))
        add(f"batched/{world}-{n}/s0", batched(world, n, 0))

    def coupled(world, n, design, c, seed):
        def fn():
            pol = ns.ct.code_threshold_policy if design == ns.CW.THR else (
                ns.hd.heuristic_policy if design.startswith("mosaic") or design.startswith("roost") else rnd)
            e = eng(pol, seed, max_output_tokens=700)
            return stats(e, ns.CW.make(world, n, design, e, seed, c=c).run())
        return fn
    designs = list(ns.CW.DESIGNS_LLM) + [ns.CP.DESIGNS[2]]
    for c in (0.25, 0.75):
        for design in designs:
            add(f"coupled/simple-32-c{c}/{design}/s0", coupled("simple", 32, design, c, 0))
    if level == "full":
        add("coupled/complex-64-c0.5/threshold/s1", coupled("complex", 64, ns.CW.THR, 0.5, 1))

    # ------------------------------------------------------------------ simulated time and the mesh radio
    def realistic(mission, org, seed, cond):
        def fn():
            pol = ns.hd.heuristic_policy if org.startswith("roost") else ns.RT.classic_adapter(ns.rclassic.classic_policy)
            e = TE(None, "gemini-2.5-flash-lite", policy=pol, base_seed=seed, constraints=ns.nrt.CONDITIONS[cond],
                   max_output_tokens=700)
            return stats(e, ns.RT.make(mission, org, e, seed, ns.nrt.CONDITIONS[cond]).run())
        return fn
    for cond in ("ideal", "realistic", "latency"):
        for org in ("hierarchy", "hierarchy2", "bee", "roost-v1", "solitary"):
            add(f"realistic/{cond}/rescue-clustered/{org}/s0", realistic("rescue-clustered", org, 0, cond))
    rt_missions = [m for m in ns.RT.MISSIONS][:2]
    for mission in rt_missions:
        for org in ("hierarchy", "roost-v1"):
            add(f"realistic/realistic/{mission}/{org}/s1", realistic(mission, org, 1, "realistic"))
    add("realistic-planner/rescue-clustered/s0", rplanner("rescue-clustered", 0, ns.nrt.REALISTIC))

    def crossing(mission, design, seed, cond):
        def fn():
            pol = {ns.RC.MOSAIC_CF: ns.hd.heuristic_policy, ns.RC.THRESHOLD2: ns.ct.code_threshold_policy}.get(design, rnd)
            c = ns.nrt.CONDITIONS[cond]
            e = TE(None, "gemini-2.5-flash-lite", policy=pol, base_seed=seed, constraints=c, max_output_tokens=700)
            return stats(e, ns.RC.make(mission, design, e, seed, c).run())
        return fn
    for design in ns.RC.DESIGNS:
        add(f"crossing/rt-clustered-16/{design}/realistic/s0", crossing("rt-clustered-16", design, 0, "realistic"))
        add(f"crossing/rt-wildfire-32/{design}/ideal/s0", crossing("rt-wildfire-32", design, 0, "ideal"))

    # ------------------------------------------------------------------ text task
    def text(n, inst, team_i, design, clean, pol):
        def fn():
            team = ns.tcases.make_team(n, inst, team_i, clean=clean)
            caller = ns.team.Caller(None, "oracle", policy=pol)
            r = ns.team.run_episode(team, design, "oracle", caller)
            r.pop("wall_s", None)
            return r
        return fn
    for n in (4, 8, 16):
        for design in ns.team.DESIGNS + ns.team.EXTRA_DESIGNS:
            add(f"text/n{n}/i0/{design}/oracle", text(n, 0, 0, design, False, ns.team.oracle_policy(0)))
            add(f"text/n{n}/i1/{design}/random-clean", text(n, 1, 0, design, True, ns.team.random_policy(1)))
    return out
