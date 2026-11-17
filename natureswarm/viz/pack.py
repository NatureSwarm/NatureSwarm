"""Compact form of a rescue trace (schema ``natureswarm.trace/1``) for the episode viewer.

A rescue trace repeats, for every frame, one object per drone and per victim site; a 512-drone episode is over 3 MB.
``pack`` writes the same content as flat number lists (``viewer/js/trace-pack.js`` turns it back into the full trace
before the player sees it). Nothing is dropped or rounded: unpack(pack(trace)) == trace, and pack() checks that.

  meta.static.fire.ign  ->  ign_rle     [value, count, value, count, ...]
  meta.static.rubble    ->  rubble_rle  run lengths over the fire grid, alternating free cells and rubble cells
  meta.pack.sites       [id, x, y, value] of every victim site (they do not move)
  frame.a   [x, y, x, y, ...] of the drones in id order      frame.l   ids of the drones lost so far
  frame.s   one code per site: -1 not there yet, else waiting + 64 * trapped + 4096 * found + 8192 * state
  frame.k   radio links: -(a + 1), then b - a for every partner b > a of drone a
  frame.o   orders: agent, x, y, class
"""
from __future__ import annotations

STATES = ["waiting", "cleared", "dead"]
CLASSES = ["useful", "duplicate", "stale"]


def _rle(values):
    out, prev, n = [], None, 0
    for v in values:
        if v == prev:
            n += 1
        else:
            if n:
                out += [prev, n]
            prev, n = v, 1
    if n:
        out += [prev, n]
    return out


def pack(trace: dict) -> dict:
    meta = dict(trace["meta"])
    if meta.get("scene") != "rescue":
        raise ValueError("only rescue traces are packed")
    static = dict(meta["static"])
    fire = dict(static["fire"])
    w, h, x0, y0 = fire["w"], fire["h"], fire["x0"], fire["y0"]
    fire["ign_rle"] = _rle(fire.pop("ign"))
    grid = [0] * (w * h)
    for x, y in static.pop("rubble"):
        grid[(x - x0) * h + (y - y0)] = 1
    runs = _rle(grid)
    static["rubble_rle"] = ([0] if runs and runs[0] == 1 else []) + runs[1::2]     # lengths only, free cells first
    static["fire"] = fire
    meta["static"] = static
    sites = {}
    for f in trace["frames"]:
        for s in f["sites"]:
            row = [s["id"], s["x"], s["y"], s["value"]]
            if sites.setdefault(s["id"], row) != row or s["kind"] != "victims":
                raise ValueError("a site changed place")
    order = sorted(sites)
    meta["pack"] = {"sites": [sites[i] for i in order], "states": STATES, "classes": CLASSES}
    frames = []
    for f in trace["frames"]:
        if [a["id"] for a in f["agents"]] != list(range(len(f["agents"]))) or any(a["target"] is not None for a in f["agents"]):
            raise ValueError("agents are not numbered 0..n-1 or carry targets")
        if f["fire"] or f["marks"]:
            raise ValueError("frame carries fire cells or marks")
        here = {s["id"]: s for s in f["sites"]}
        if [s["id"] for s in f["sites"]] != [i for i in order if i in here]:
            raise ValueError("sites out of order")
        codes = []
        for i in order:
            s = here.get(i)
            if s is None:
                codes.append(-1)
                continue
            if not (0 <= s["waiting"] < 64 and 0 <= s["trapped"] < 64):
                raise ValueError("site counts out of range")
            codes.append(s["waiting"] + 64 * s["trapped"] + 4096 * int(bool(s["found"])) + 8192 * STATES.index(s["state"]))
        links, last = [], None
        for a, b in f["links"]:
            if a != last:
                if last is not None and a < last:
                    raise ValueError("links out of order")
                links.append(-(a + 1))
                last = a
            if b <= a:
                raise ValueError("links out of order")
            links.append(b - a)
        g = {"t": f["t"], "a": [v for a in f["agents"] for v in (a["x"], a["y"])],
             "l": [a["id"] for a in f["agents"] if a["state"] == "lost"], "s": codes, "k": links,
             "o": [v for o in f["orders"] for v in (o["agent"], o["to"][0], o["to"][1], CLASSES.index(o["class"]))],
             "score": f["score"]}
        if any(a["state"] not in ("ok", "lost") for a in f["agents"]):
            raise ValueError("unknown drone state")
        if f["events"]:
            g["events"] = f["events"]
        frames.append(g)
    out = {"schema": trace["schema"], "packed": 1, "meta": meta, "frames": frames}
    if unpack(out) != trace:
        raise ValueError("the packed trace does not unpack to the original")
    return out


def unpack(packed: dict) -> dict:
    """The full trace of a packed one (the reference for ``viewer/js/trace-pack.js``); other traces are returned as they are."""
    if not packed.get("packed"):
        return packed
    meta = dict(packed["meta"])
    pk = meta.pop("pack")
    static = dict(meta["static"])
    fire = dict(static["fire"])
    rle = fire.pop("ign_rle")
    fire["ign"] = [v for k in range(0, len(rle), 2) for v in [rle[k]] * rle[k + 1]]
    h, x0, y0 = fire["h"], fire["x0"], fire["y0"]
    rubble, q, on = [], 0, False
    for n in static.pop("rubble_rle"):
        if on:
            rubble += [[x0 + c // h, y0 + c % h] for c in range(q, q + n)]
        q += n
        on = not on
    # key order as the recorder writes it
    static = {**{k: v for k, v in static.items() if k != "fire"}, "rubble": rubble, "fire": fire}
    meta["static"] = static
    frames = []
    for g in packed["frames"]:
        lost = set(g["l"])
        agents = [{"id": i, "x": g["a"][2 * i], "y": g["a"][2 * i + 1], "state": "lost" if i in lost else "ok", "target": None}
                  for i in range(len(g["a"]) // 2)]
        sites = []
        for (sid, x, y, value), c in zip(pk["sites"], g["s"]):
            if c < 0:
                continue
            sites.append({"id": sid, "x": x, "y": y, "kind": "victims", "waiting": c % 64, "trapped": (c // 64) % 64,
                          "found": bool((c // 4096) % 2), "state": pk["states"][c // 8192], "value": value})
        links, a = [], None
        for v in g["k"]:
            if v < 0:
                a = -v - 1
            else:
                links.append([a, a + v])
        o = g["o"]
        orders = [{"agent": o[k], "to": [o[k + 1], o[k + 2]], "class": pk["classes"][o[k + 3]]} for k in range(0, len(o), 4)]
        frames.append({"t": g["t"], "agents": agents, "sites": sites, "fire": [], "marks": [], "links": links, "orders": orders,
                       "score": g["score"], "events": g.get("events", [])})
    return {"schema": packed["schema"], "meta": meta, "frames": frames}
