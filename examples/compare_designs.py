"""Designs in a district world of 32 drones (four districts of eight), played by model-free policies.

    python examples/compare_designs.py [seed]

Prints the victims rescued, the number of decisions and the characters of prompt per decision of each design. The
coordinator of a district world has no rule-based stand-in, so the greedy planner (a fixed rule that makes no call)
stands for central control here. The scores are not results of the paper.
"""
import sys

from natureswarm import designs, make_engine

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
print(f"{'design':62s} {'rescued':>8s} {'decisions':>10s} {'prompt characters per decision':>32s}")
for name in ("greedy-planner", "response-threshold", "natureswarm", "natureswarm-neighbour", "natureswarm-neighbour-fade10",
             "natureswarm-adaptive"):
    engine = make_engine("classic", seed)
    sizes, run = [], engine.run

    def counting(decisions, run=run, sizes=sizes):
        sizes.extend(len(d.system) + len(d.prompt) for d in decisions)
        return run(decisions)
    engine.run = counting
    result = designs.make_rescue(name, engine, seed, world="simple", n_drones=32).run()
    per_call = f"{sum(sizes) / len(sizes):,.0f}" if sizes else "no call"
    print(f"{designs.label(name):62s} {100 * result['score']:7.1f}% {len(sizes):10d} {per_call:>32s}")
