"""Quick start: one rescue episode with three designs, offline (no key, about one second).

    python examples/quickstart.py

Eight drones search a burning area for victims; the base station relays, stores and posts nothing from time step 15
to 44. The same world and seed are played by the coordinator, by response-threshold drones and by team-wide
NatureSwarm.

Agents are played here by model-free policies: programs that read the prompt a language-model agent would read and
return the same fields. The scores are not results of the paper. Give ``model="gemini-2.5-flash-lite"`` (and a key,
see the README) to ``run_rescue`` to play the same episodes with a language model.
"""
from natureswarm import run_rescue

print("Rescue with a silent base (mission rescue-basefail, seed 3), model-free policies")
for design in ("coordinator", "response-threshold", "natureswarm"):
    rec = run_rescue(design, mission="rescue-basefail", seed=3)
    print(f"{rec['label']:28s} {100 * rec['score']:5.1f}% of victims rescued in {rec['llm']['calls']:3d} decisions")
print("What to expect: three lines with a percentage each; the coordinator makes few decisions (one call orders every "
      "drone), the decentralized designs one per drone and step.")
