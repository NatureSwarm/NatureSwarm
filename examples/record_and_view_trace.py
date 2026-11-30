"""Record two episodes as traces and open them in the viewer.

    python examples/record_and_view_trace.py [output folder]

A trace is one JSON file that holds what the viewer draws: positions, states, sites, fire, links, orders and scores
after every step (format: docs/trace_schema.md). This script records a swarm of honeybees choosing a nest site and
a team of 32 drones run by NatureSwarm with neighbour sharing, checks both files against the schema and says how to play
them. Agents are played by model-free policies (no key needed).
"""
import sys
from pathlib import Path

from natureswarm.viz import schema, trace

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/traces")
jobs = {
    "bees.json": lambda: trace.record_bees("nest-k7-static", seed=0, n_agents=24),
    "rescue_natureswarm_32.json": lambda: trace.record_rescue("natureswarm-neighbour-fade10", world="simple", drones=32, seed=600),
}
paths = []
for name, record in jobs.items():
    tr = schema.assert_valid(record())
    paths.append(trace.write(tr, out / name))
    m = tr["meta"]
    print(f"{name:28s} {m['env']:10s} {m['mission']:16s} design {m['design']:22s} {m['n_agents']:3d} agents, {len(tr['frames']):3d} frames")
print(f"\nPlay them:   natureswarm view {paths[0]}")
print(f"             natureswarm view {paths[1]}")
print("What to expect: two files that pass the schema check; the viewer opens in the browser and plays the episode "
      "with play, pause, a slider and three speeds.")
