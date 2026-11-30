# Reading the scores

What every number of a run means, where the result files go, and how to turn a results directory into a table and a
comparison between two designs.

## One episode

```
$ natureswarm run rescue --design natureswarm-neighbour --world simple --drones 8 --model gemini-2.5-flash-lite
NatureSwarm, neighbour sharing | simple world, 8 drones | model gemini-2.5-flash-lite | seed 0
victims rescued: 77.8%   (81 decisions, 26.08 s)
list price of the calls: US$0.0119
```

| Printed | Meaning |
|---|---|
| first line | the design under its paper name, the mission or world and team size, the model (`classic`: model-free policies) and the seed. World, prompts and scoring are fixed by mission and seed. |
| `victims rescued` (RescueEnv) | victims rescued by the last time step, as a percentage of all victims of the world |
| `score` (NatureEnv) | nest-site selection: the quality of the chosen cavity relative to the best one; migration: the fraction of birds that arrive; competition: the colony's share of the food; foraging and trails: the food collected, printed in units of food (see normalized score below) |
| `cases answered correctly` (text task) | the share of the team's cases with the right answer |
| `decisions` | calls to the decision engine: one per agent decision. With a language model, one call each. |
| seconds | wall time of the episode on this machine |
| `model-free policies used` | for model-free runs: which policy answered how many prompts; `random` counts prompts that no policy reads |
| `list price of the calls` | prompt and output tokens of all calls at the list prices of `natureswarm/llm.py` (`PRICES_PER_M`), cached calls included. An experiment also reports its API spend: the cost of the calls that were not served from the cache. |

`--json FILE` writes the full record:

| Field | Content |
|---|---|
| `env`, `mission` or `world`, `n_drones` or `n_agents`, `coupling`, `condition` | the test bed and the cell |
| `design`, `label` | the design's name on the command line and in the paper |
| `model`, `seed` | as given |
| `score` | the number printed, on a scale of 0 to 1 (food units for foraging and trails) |
| `result` | everything the mission measured. RescueEnv: `rescued`, `victims`, `dead`, `first_rescue`, `curve` (fraction rescued after every time step), `coverage`, `lost` (drones lost to the fire), `trapped_rescued`, `counts`; district worlds add `span`, with every call (`calls`), every order (`assign`), `idle_ticks` and `alive_ticks`. NatureEnv: `score`, `food`, `share`, `chosen`, `arrived` and the family's own measures. |
| `llm` | `calls`, `prompt_tokens`, `output_tokens`, `cost_usd` (list price), `parse_failures`, `fallback_parses`, `order_failures` |
| `policy` | model-free runs: `used` (prompts per policy) and `random_fallbacks` |
| `wall_s` | seconds |

## An experiment

`natureswarm experiment <name>` writes, under `results/<name>/` (`results/<name>-smoke/` for a smoke run, or `--out`):

| File | Content |
|---|---|
| `<model>/<cell>/<design>/s<seed>.json` | one record per episode, as above. An existing file is loaded and never rerun, so an interrupted run resumes. |
| `episodes.csv` | one line per episode: `model, cell, design, seed, score, calls, prompt_tokens, output_tokens, cost_usd` |
| `summary.csv` | the table the experiment prints: one line per row, design and number of episodes |

The cell is the mission, or the world and team size (`simple-128`), with the coupling (`simple-32-c50`) or the
condition (`rt-clustered-16-realistic`) where they apply. The grid of every experiment is in
`configs/<name>.json`.

## From a results directory to a table and a comparison

```
$ natureswarm experiment rescue-scaling --smoke --seeds 0-2
$ natureswarm report results/rescue-scaling-smoke --compare natureswarm-neighbour coordinator --compare natureswarm-neighbour response-threshold
results/rescue-scaling-smoke: 30 episodes, 5 designs, 2 cells, seeds 0, 1, 2; test bed rescueenv; model model-free policies
Agents were played by model-free policies: these scores check the code and are not results of the paper.

Score (0 to 100), mean over seeds; last column: coordinator minus the best other design, in points
model / cell                     coordinator*  greedy-planner  natureswarm  natureswarm-neighbour  response-threshold  coordinator advantage
model-free policies / simple-8           81.5            98.1         79.6                   81.5               100.0                  -18.5
model-free policies / simple-16          46.3            98.1         73.1                   85.2                88.9                  -51.9
* no model-free policy reads some or all prompts of this design; they were answered with a valid option drawn at random

By design (all cells and seeds)
design                 episodes  score  calls/episode  prompt tokens/call  output tokens/call  US$/episode  orders/call  idle %
coordinator                   6   63.9             26                   -                   -       0.0000         4.16     8.3
greedy-planner                6   98.1              0                   -                   -       0.0000         4.24     7.2
natureswarm                   6   76.4            104                   -                   -       0.0000            -     0.0
natureswarm-neighbour         6   83.3            106                   -                   -       0.0000            -     0.0
response-threshold            6   94.4            101                   -                   -       0.0000            -     0.0

NatureSwarm, neighbour sharing minus coordinator: +19.4 points [+4.2, +43.1] (95% interval, 10,000 resamples of the 3 seeds)
  6 episode pair(s) with the same model, cell and seed, in 2 cell(s): NatureSwarm, neighbour sharing higher in 4, lower in 2, equal in 0

NatureSwarm, neighbour sharing minus response-threshold drones: -11.1 points [-13.9, -5.6] (95% interval, 10,000 resamples of the 3 seeds)
  6 episode pair(s) with the same model, cell and seed, in 2 cell(s): NatureSwarm, neighbour sharing higher in 1, lower in 5, equal in 0
```

This output is from the release as shipped (30 model-free episodes; about 15 seconds). `--json FILE` writes the same
numbers to a file.

| Number | Meaning |
|---|---|
| **score (0 to 100)** | the mean over seeds of the episode scores of a model, cell and design, times 100. For foraging and trail missions the food collected is first divided by the most that any design of the directory collected on the same mission and seed (the paper divides by the best of its six first designs), so every family is on a scale of 0 to 100. |
| **coordinator advantage** | the coordinator's score minus that of the best other design in the same row, in points. When the other designs are decentralized this is the D(N) of the span-of-control law: positive while the coordinator leads, negative once it has fallen behind. `natureswarm experiment span-law --runs DIR` fits the law to these values. |
| **calls/episode** | decisions per episode. A coordinator makes few calls that each give many orders; a decentralized design makes one call per drone decision. |
| **prompt tokens/call**, **output tokens/call** | the length of what a call reads and writes. The paper's Fig. 3d shows the coordinator's prompt growing with the team while a drone's stays flat. |
| **US$/episode** | list price of an episode's calls (zero for model-free runs) |
| **orders/call** | district worlds only: orders given per call of a central design, the coordinator's span of control in the episode |
| **idle %** | district worlds only: the share of drone time steps spent without a task under a central design |
| **A minus B** | the mean difference in points over pairs of episodes with the same model, cell and seed, with a 95% interval from 10,000 bootstrap resamples of the seeds (seeds are resampled as whole clusters). The line below gives the number of pairs and in how many of them A scored higher, lower or the same. With one seed no interval is given. |
| `*` | a design whose prompts no model-free policy reads; its answers were drawn at random among the valid options |

### The same with a language model

The small run of [`REPRODUCE.md`](../REPRODUCE.md), as it ran for this release (12 episodes, one seed, about a
minute, US$0.16 at list prices). It shows the output with real token counts and prices; one seed is an illustration
and not a result of the paper.

```
$ natureswarm experiment rescue-scaling --models gemini-2.5-flash-lite --sizes 8,16 --seeds 0 --designs coordinator,response-threshold,natureswarm-neighbour --max-spend 1
$ natureswarm report results/rescue-scaling --compare natureswarm-neighbour coordinator
results/rescue-scaling: 12 episodes, 3 designs, 4 cells, seeds 0; test bed rescueenv; model Gemini 2.5 Flash-Lite

Score (0 to 100), mean over seeds; last column: coordinator minus the best other design, in points
model / cell                        coordinator  natureswarm-neighbour  response-threshold  coordinator advantage
Gemini 2.5 Flash-Lite / complex-8          66.7                   58.3                50.0                   +8.3
Gemini 2.5 Flash-Lite / complex-16         47.9                   68.8                72.9                  -25.0
Gemini 2.5 Flash-Lite / simple-8           94.4                   77.8                94.4                   +0.0
Gemini 2.5 Flash-Lite / simple-16          69.4                   86.1                86.1                  -16.7

By design (all cells and seeds)
design                 episodes  score  calls/episode  prompt tokens/call  output tokens/call  US$/episode  orders/call  idle %
coordinator                   4   69.6             24                1472                 150       0.0050         3.71     6.3
natureswarm-neighbour         4   72.7            118                1380                  82       0.0202            -     0.0
response-threshold            4   75.9            104                1146                  91       0.0157            -     0.0

NatureSwarm, neighbour sharing minus coordinator: +3.1 points (one seed: no interval)
  4 episode pair(s) with the same model, cell and seed, in 4 cell(s): NatureSwarm, neighbour sharing higher in 2, lower in 2, equal in 0
```

The registered tests of the paper (cluster bootstrap within world type, mixed models, Holm correction) are described
in the paper's Methods; `natureswarm report` gives the paired difference and a seed bootstrap for your own runs.
