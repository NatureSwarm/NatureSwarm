# Examples

Short scripts that run offline in seconds (model-free policies, no key). Each prints a line that says what to
expect; `expected/` holds the full output of each, and `tests/test_examples.py` compares them.

| Script | What it shows | Time |
|---|---|---|
| `python examples/quickstart.py` | three designs in the mission with a silent base | 2 s |
| `python examples/two_designs_one_mission.py` | solitary agents and the bee design on a harder mission, three seeds, next to the paper's numbers | under 1 s |
| `python examples/compare_designs.py` | every drone design that has a model-free policy, in a district world of 32 drones | 6 s |
| `python examples/record_and_view_trace.py` | records two episodes as traces and prints the commands that open them in the viewer | 2 s |
| `python examples/fit_span_law.py` | the span-of-control law fitted to the paper's points and to numbers of your own | under 1 s |

The evaluation modes of the command line are in [`../docs/evaluation.md`](../docs/evaluation.md); recorded episodes
for the viewer are in `../viewer/traces/`.
