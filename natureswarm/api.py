"""Run one episode and get one record back.

    from natureswarm import run_rescue, run_natureenv, run_text

    rec = run_rescue("natureswarm", mission="rescue-basefail", seed=3)          # no key needed
    rec = run_rescue("coordinator", world="simple", n_drones=32, model="gemini-2.5-flash-lite", seed=0)
    rec = run_natureenv("nest-k7-static", "bee", seed=0)
    rec = run_text("neighbour-exchange", n_agents=8)

Every record holds the test bed, the cell, the design under its paper name, the model, the seed, ``score`` (0 to 1),
the full ``result`` of the mission, the engine's call statistics (``llm``: calls, tokens, list-price cost) and, for
model-free runs, which rule answered how many prompts (``policy``).
"""
from __future__ import annotations

import time

from . import designs
from .engine import CLASSIC, is_offline, make_engine

COMPETE_SEED_OFFSET = 7919        # the rival colony's engine seed in the competition missions


def _record(env, cell, design, model, seed, result, engine, t0, extra=None) -> dict:
    rec = {"env": env, **cell, "design": designs.resolve(design), "label": designs.label(design), "model": model,
           "seed": seed, "score": result.get("score"), "result": result, "llm": engine.stats(),
           "wall_s": round(time.time() - t0, 2)}
    pol = getattr(engine, "offline", None)
    if pol is not None and hasattr(pol, "used"):
        rec["policy"] = {"used": dict(pol.used), "random_fallbacks": pol.fallbacks}
    if extra:
        rec.update(extra)
    return rec


def run_natureenv(mission: str, design: str, model: str = CLASSIC, seed: int = 0, n_agents: int = 0, client=None,
                  **engine_kw) -> dict:
    """One NatureEnv episode. ``score`` is the mission's own score: the quality ratio of the chosen cavity (nest-site
    selection), the fraction of birds that arrive (migration), the colony's share of the food (competition) or the
    food collected (foraging and trails; the paper divides it by the most any main design collected on the habitat)."""
    t0 = time.time()
    eng = make_engine(model, seed, "natureenv", client=client, **engine_kw)
    fam = designs.natureenv_family(mission)
    opp = None
    if fam == "compete":
        opp = make_engine(model, seed + COMPETE_SEED_OFFSET, "natureenv", client=client, **engine_kw)
    res = designs.make_natureenv(mission, design, eng, seed, n_agents=n_agents, opp_engine=opp).run()
    score = {"compete": res.get("share"), "forage": res.get("food")}.get(fam, res.get("score"))
    rec = _record("natureenv", {"mission": mission, "family": fam, "n_agents": n_agents or None}, design, model, seed,
                  res, eng, t0)
    rec["score"] = score
    return rec


def run_rescue(design: str, model: str = CLASSIC, seed: int = 0, mission: str = "", world: str = "",
               n_drones: int = 0, coupling: float = 0.0, client=None, keep_trace: bool = False, **engine_kw) -> dict:
    """One RescueEnv episode; ``score`` is the fraction of victims rescued by the last time step."""
    t0 = time.time()
    eng = make_engine(model, seed, "rescueenv", client=client, **engine_kw)
    m = designs.make_rescue(design, eng, seed, mission=mission, world=world, n_drones=n_drones, coupling=coupling)
    res = m.run()
    if not keep_trace:
        res.pop("trace", None)
    cell = ({"mission": mission, "n_drones": m.cfg.n_drones} if mission
            else {"world": world, "n_drones": m.cfg.n_drones, "coupling": coupling})
    return _record("rescueenv", cell, design, model, seed, res, eng, t0)


def run_rescue_realtime(design: str, model: str = CLASSIC, seed: int = 0, world: str = "clustered",
                        n_drones: int = 16, condition: str = "realistic", client=None, **engine_kw) -> dict:
    """One episode of the real-time study (call time and the mesh radio under ``realistic``; ``ideal`` is the
    turn-based control). The record adds the share of drone time steps spent waiting, where the mission reports it."""
    from .engine import realtime_constraints
    t0 = time.time()
    c = realtime_constraints(model, condition)
    eng = make_engine(model, seed, "rescueenv", client=client, constraints=c, **engine_kw)
    res = designs.make_rescue_realtime(design, eng, seed, world, n_drones, c).run()
    res.pop("trace", None)
    return _record("rescueenv", {"world": f"rt-{world}", "n_drones": n_drones, "condition": condition}, design, model,
                   seed, res, eng, t0)


def run_text(design: str, n_agents: int = 8, instance: int = 0, team: int = 0, model: str = CLASSIC, client=None,
             clean: bool = False, policy=None) -> dict:
    """One team episode of the text task; ``score`` is the share of cases answered correctly. The model-free policy
    is the task's own solver applied to the documents each call reads (``textenv.team.oracle_policy``)."""
    from .textenv import team as T
    t0 = time.time()
    if is_offline(model):
        caller = T.Caller(None, model, policy=policy or T.oracle_policy(0))
    else:
        if client is None:
            from .engine import make_client
            client = make_client([model])
        caller = T.Caller(client, model)
    res = designs.run_text(design, n_agents, instance, team, model, caller, clean=clean)
    return {"env": "textenv", "n_agents": n_agents, "instance": instance, "team": team, "clean": clean,
            "design": designs.resolve(design), "label": designs.label(design), "model": model, "score": res["accuracy"],
            "result": res, "llm": {"calls": len(res["calls"]), "cost_usd": res["api"]["cost_usd"]},
            "wall_s": round(time.time() - t0, 2)}
