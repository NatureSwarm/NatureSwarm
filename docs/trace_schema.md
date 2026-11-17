# Trace format (`natureswarm.trace/1`)

A trace is one JSON file that holds one recorded episode. The viewer (`viewer/index.html`) plays it;
`natureswarm.viz.schema.validate(trace)` checks it and returns a list of problems (empty when the trace is valid).

```
{"schema": "natureswarm.trace/1",
 "meta": {"env": "rescueenv" | "natureenv" | "textenv", "mission": str, "design": str,
          "policy": "classic" | "rule" | "llm:<model>", "seed": int, "n_agents": int, "ticks": int,
          "world": {"xmin": num, "xmax": num, "ymin": num, "ymax": num},
          "static": {"bases": [{"id": str, "x": num, "y": num, "label": str}],
                     "districts": [{"x0": num, "y0": num, "x1": num, "y1": num, "label": str}]}},
 "frames": [{"t": num,
             "agents": [{"id": int, "x": num, "y": num, "state": str, "target": [x, y] | null}],
             "sites": [{"id": str | int, "x": num, "y": num, "kind": str, "waiting": int, "trapped": int,
                        "found": bool, "value": num | null}],
             "fire": [[x, y], ...],
             "marks": [{"x": num, "y": num, "level": num, "kind": str}],
             "links": [[id, id], ...],
             "orders": [{"agent": int, "to": [x, y] | null, "class": "useful" | "duplicate" | "stale" | null}],
             "score": {"done": num | null, "total": num | null, "label": str},
             "events": [str]}]}
```

## Fields

| Field | Meaning |
|---|---|
| `meta.env`, `mission`, `design`, `seed`, `n_agents` | the test bed, the mission, the design (code name), the episode seed and the team size |
| `meta.policy` | `classic` when the design's model-free policy played the agents; `rule` for another fixed rule named by the recorder; `llm:<model>` for a language model |
| `meta.ticks` | the number of frames |
| `meta.world` | the bounds of the positions, in world units, with y pointing north |
| `meta.static.bases` | fixed places: a nest, a swarm cluster, a start, base stations |
| `meta.static.districts` | rectangles of the districts of a district world |
| `frames[].t` | the time of a key frame, in time steps; a recorder may place several key frames within one decision round (the bee scene uses fractions of a round). Times never decrease. The player interpolates agent positions between consecutive frames by agent `id` |
| `agents[].state` | what the agent is doing, in the recorder's words (`scout`, `recruit`, `dance`, `out`, `back`, `informed`, `naive`, `arrived`, `lost`, ...) |
| `agents[].target` | where the agent is heading: a position `[x, y]`, the `id` of a site, or `null` |
| `sites[]` | cavities, food routes, the goal of a migration, hawk zones, victim sites. `waiting` and `trapped` count agents or victims there, `found` says whether the team knows the site, `value` is its quality, length or radius |
| `fire` | burning cells |
| `marks[]` | signals left in the world: dances (`level` = strength), pheromone on a route (`level` = amount) |
| `links` | pairs of agents that exchange information at this frame (flock neighbours, radio links) |
| `orders[]` | assignments made at this frame and, for a coordinator, their class: `useful`, `duplicate` (the site already had the drones it can use) or `stale` (no victim waiting there) |
| `score` | progress at this frame: `done` out of `total` (either may be `null`), with a `label` that says what is counted |
| `events` | sentences about what happens at this frame; the viewer lists them |

## Fields the bundled recorder adds

A reader must ignore fields it does not know. `natureswarm/viz/trace.py` adds:

- `meta.scene` (`bees`, `ants`, `birds`, `rescue`, and in traces made outside this package `forage` and `maze`): which
  drawing of the player shows the trace;
- `meta.outcome`: the episode's result (the chosen and the best cavity and how the choice was made; food and trips;
  birds arrived and lost);
- `meta.static.routes` in the ant scene: the paths with their names and lengths. There an agent's `x` is its place
  along its path (0 = nest, 1 = food) and `y` the path, repeated as `s` and `route`;
- per item: `rating` and `available` on cavities, `agent`, `site` and `to` on dances, `blocked`, `open` and `name` on
  routes, `heading` and `informed` on birds.

## Several traces side by side

The player takes one trace or a list of two or three traces of the same world and draws them as panels of one
picture (`NatureSwarmPlayer.mount(canvas, [a, b, c], options)`). An entry of `viewer/traces/index.json` names its
traces in `traces` and may give `opts` for the player: `titles` and `subs` (a line per panel), `headline`, `subline`
and `colors`.

## Packed rescue traces

A rescue trace repeats one object per drone and per victim site in every frame; an episode with 512 drones is over
3 MB. `natureswarm.viz.pack.pack(trace)` writes the same content as flat number lists (`"packed": 1`; a 512-drone
trace is then 0.35 to 0.5 MB), and `pack.unpack` and `viewer/js/trace-pack.js` restore the full trace before anything
reads it. Nothing is dropped or rounded: `unpack(pack(trace)) == trace`, and `pack` checks that.

## Recording

```bash
natureswarm record bees  --seed 0 --agents 24 -o bees.json      # nest-k7-static, bee design
natureswarm record ants  --seed 0 --agents 24 -o ants.json      # trail-static, ant design
natureswarm record birds --seed 0 --agents 24 -o birds.json     # migrate-f30-hawks, flock design
```

`--mission` selects another mission of the same family (`trail-block`, `nest-k4-late`, `migrate-f10`, ...). The
recorders run the mission's own code with the model-free policy of the design and read the state after every step;
they change nothing in the episode. `record_rescue` records a drone-rescue episode of a district world in this way;
`record_rescue_stored` builds a trace from a stored episode (positions after every second time step, assignments and the
rescue curve), reconstructing which site each rescue belongs to. Rescue traces add `meta.static.fire` (the ignition
time of every cell, `-1` for never, and the burning time), `meta.static.rubble`, a `state` of every site (`waiting`,
`cleared`, `dead`) and, for stored episodes, `meta.reconstruction`; `meta.note` marks an offline trace of a design
that has no model-free policy.

Two further recorders are functions of `natureswarm.viz.trace` without a scene on the command line. `record_flock`
plays the corrected flock design (seven neighbours) with the rule that design states to its agents. `record_flock_demo`
is an illustration and not a design of the paper: in the migration mission's world, every bird steers at every time
step by the textbook model of collective motion (separation, alignment, cohesion, an informed minority), with or
without neighbours; its trace says so in `meta.design`. Both write `"policy": "rule"`.
