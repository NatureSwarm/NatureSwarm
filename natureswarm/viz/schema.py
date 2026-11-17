"""The trace schema ``natureswarm.trace/1`` and a check of a trace against it.

A trace is one JSON object::

    {"schema": "natureswarm.trace/1",
     "meta": {"env": "rescueenv" | "natureenv" | "textenv", "mission": str, "design": str,
              "policy": "classic" | "rule" | "llm:<model>", "seed": int, "n_agents": int, "ticks": int,
              "world": {"xmin": num, "xmax": num, "ymin": num, "ymax": num},
              "static": {"bases": [{"id": str, "x": num, "y": num, "label": str}],
                         "districts": [{"x0": num, "y0": num, "x1": num, "y1": num, "label": str}]}},
     "frames": [{"t": num,
                 "agents": [{"id": int, "x": num, "y": num, "state": str, "target": [x, y] | site id | null}],
                 "sites": [{"id": str | int, "x": num, "y": num, "kind": str, "waiting": int, "trapped": int,
                            "found": bool, "value": num | null}],
                 "fire": [[x, y], ...],
                 "marks": [{"x": num, "y": num, "level": num, "kind": str}],
                 "links": [[id, id], ...],
                 "orders": [{"agent": int, "to": [x, y] | null, "class": "useful" | "duplicate" | "stale" | null}],
                 "score": {"done": num | null, "total": num | null, "label": str},
                 "events": [str]}]}

``policy`` says who played the agents: ``classic`` (the model-free policy of the design), ``rule`` (another fixed
rule, named in the recorder's documentation) or ``llm:<model>`` (a language model).

Recorders may add fields (the bundled ones add ``meta.scene``, which selects the player's drawing, ``meta.outcome``
and a few per-item fields such as a bird's heading); a reader must ignore fields it does not know. ``docs/trace_schema.md``
describes every field.

Large rescue traces may be stored in a compact form (``"packed": 1``; ``natureswarm.viz.pack``). ``pack.unpack`` gives
the full trace, which is what this module checks.
"""
from __future__ import annotations

SCHEMA = "natureswarm.trace/1"
ENVS = ("rescueenv", "natureenv", "textenv")
ORDER_CLASSES = ("useful", "duplicate", "stale", None)
POLICIES = ("classic", "rule")     # classic: the design's model-free policy; rule: another fixed rule named by the recorder
_NUM = (int, float)


def _num(v) -> bool:
    return isinstance(v, _NUM) and not isinstance(v, bool)


def _xy(v) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 2 and all(_num(x) for x in v)


def validate(trace: dict, max_problems: int = 20) -> list:
    """Problems of a trace against the schema (an empty list means the trace is valid)."""
    out = []

    def bad(msg):
        if len(out) < max_problems:
            out.append(msg)

    if not isinstance(trace, dict):
        return ["the trace is not an object"]
    if trace.get("schema") != SCHEMA:
        bad(f"schema is {trace.get('schema')!r}, expected {SCHEMA!r}")
    meta, frames = trace.get("meta"), trace.get("frames")
    if not isinstance(meta, dict):
        bad("meta is missing")
        meta = {}
    if meta.get("env") not in ENVS:
        bad(f"meta.env is {meta.get('env')!r}")
    for k in ("mission", "design", "policy"):
        if not isinstance(meta.get(k), str):
            bad(f"meta.{k} is not a string")
    if isinstance(meta.get("policy"), str) and not (meta["policy"] in POLICIES or meta["policy"].startswith("llm:")):
        bad(f"meta.policy is {meta['policy']!r}, expected 'classic', 'rule' or 'llm:<model>'")
    for k in ("seed", "n_agents", "ticks"):
        if not isinstance(meta.get(k), int) or isinstance(meta.get(k), bool):
            bad(f"meta.{k} is not an integer")
    world = meta.get("world") or {}
    if not all(_num(world.get(k)) for k in ("xmin", "xmax", "ymin", "ymax")):
        bad("meta.world needs xmin, xmax, ymin and ymax")
    static = meta.get("static")
    if not isinstance(static, dict) or not isinstance(static.get("bases"), list) or not isinstance(static.get("districts"), list):
        bad("meta.static needs the lists bases and districts")
    else:
        for b in static["bases"]:
            if not (isinstance(b, dict) and _num(b.get("x")) and _num(b.get("y")) and isinstance(b.get("label"), str) and "id" in b):
                bad(f"base {b!r} needs id, x, y and label")
        for d in static["districts"]:
            if not (isinstance(d, dict) and all(_num(d.get(k)) for k in ("x0", "y0", "x1", "y1")) and isinstance(d.get("label"), str)):
                bad(f"district {d!r} needs x0, y0, x1, y1 and label")
    if not isinstance(frames, list) or not frames:
        bad("frames is missing or empty")
        return out
    last_t = None
    for i, f in enumerate(frames):
        if not isinstance(f, dict):
            bad(f"frame {i} is not an object")
            continue
        if not _num(f.get("t")):
            bad(f"frame {i}: t is not a number")
        elif last_t is not None and f["t"] < last_t:
            bad(f"frame {i}: t goes back in time")
        last_t = f.get("t") if _num(f.get("t")) else last_t
        for k in ("agents", "sites", "fire", "marks", "links", "orders", "events"):
            if not isinstance(f.get(k), list):
                bad(f"frame {i}: {k} is not a list")
        for a in f.get("agents") or []:
            if not (isinstance(a, dict) and isinstance(a.get("id"), int) and _num(a.get("x")) and _num(a.get("y"))
                    and isinstance(a.get("state"), str) and "target" in a
                    and (a["target"] is None or _xy(a["target"]) or (isinstance(a["target"], (int, str)) and not isinstance(a["target"], bool)))):
                bad(f"frame {i}: agent {a!r} needs id, x, y, state and target")
                break
        for s in f.get("sites") or []:
            if not (isinstance(s, dict) and "id" in s and _num(s.get("x")) and _num(s.get("y")) and isinstance(s.get("kind"), str)
                    and isinstance(s.get("waiting"), int) and isinstance(s.get("trapped"), int)
                    and isinstance(s.get("found"), bool) and "value" in s and (s["value"] is None or _num(s["value"]))):
                bad(f"frame {i}: site {s!r} needs id, x, y, kind, waiting, trapped, found and value")
                break
        if not all(_xy(c) for c in f.get("fire") or []):
            bad(f"frame {i}: fire is not a list of [x, y]")
        for m in f.get("marks") or []:
            if not (isinstance(m, dict) and _num(m.get("x")) and _num(m.get("y")) and _num(m.get("level")) and isinstance(m.get("kind"), str)):
                bad(f"frame {i}: mark {m!r} needs x, y, level and kind")
                break
        if not all(isinstance(l, (list, tuple)) and len(l) == 2 for l in f.get("links") or []):
            bad(f"frame {i}: links is not a list of [id, id]")
        for o in f.get("orders") or []:
            if not (isinstance(o, dict) and isinstance(o.get("agent"), int) and "to" in o and (o["to"] is None or _xy(o["to"]))
                    and o.get("class") in ORDER_CLASSES):
                bad(f"frame {i}: order {o!r} needs agent, to and class")
                break
        sc = f.get("score")
        if not (isinstance(sc, dict) and isinstance(sc.get("label"), str) and "done" in sc and "total" in sc):
            bad(f"frame {i}: score needs done, total and label")
        if not all(isinstance(e, str) for e in f.get("events") or []):
            bad(f"frame {i}: events is not a list of strings")
    return out


def assert_valid(trace: dict) -> dict:
    problems = validate(trace)
    if problems:
        raise ValueError("invalid trace: " + "; ".join(problems))
    return trace
