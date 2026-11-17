"""One mission, two designs side by side: scouts that share nothing against scouts that advertise what they found.

    python examples/two_designs_one_mission.py

Mission ``nest-k12-rival`` (one of the eight harder held-out missions of the paper): ten scouts choose among twelve
cavities; the best one has a twin of equal quality in the opposite direction, every round of waiting costs 5%, and
a swarm that has not agreed by the last round splits, so that only the scouts behind the chosen cavity count.
Solitary scouts share nothing. In the bee design a scout inspects a cavity, advertises it at the nest with a
strength that follows its rating, and the swarm commits when a quorum of scouts stands at one cavity.

Agents are played by model-free policies (no key needed); these scores are not results of the paper. The last
lines print the paper's own numbers for the two designs, from the stored summary of its language-model run.
"""
from natureswarm import run_natureenv
from natureswarm.experiments.natureenv_hard import paper_summary

MISSION, SEEDS = "nest-k12-rival", (0, 1, 2)
print(f"{'design':18s} {'seed':>4s} {'score':>7s}  {'decided by':12s} {'in round':>8s} {'scouts behind the choice':>25s}")
for design in ("solitary", "bee"):
    for seed in SEEDS:
        rec = run_natureenv(MISSION, design, seed=seed)
        r = rec["result"]
        print(f"{rec['label']:18s} {seed:4d} {100 * rec['score']:7.1f}  {r['how']:12s} {r['decision_round']:8d} {100 * r['support']:24.0f}%")
paper = paper_summary()["score_by_mission"][MISSION]
print(f"\nIn the paper's run with language models (four models, three seeds): solitary agents {100 * paper['solitary']:.1f}, "
      f"bee design {100 * paper['bee']:.1f} (score, 0 to 100).")
print("What to expect: solitary scouts reach no agreement (decided by plurality in the last round) and score low; the bee "
      "design reaches a quorum within a few rounds.")
