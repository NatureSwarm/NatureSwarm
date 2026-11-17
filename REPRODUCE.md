# Reproducing the paper

This guide maps every figure and table of "Nature-inspired coordination helps multi-agent language-model systems
where central control reaches its limits" to a command of this repository, with the models, seeds, number of episodes
and cost of the original study. It has three levels.

| Level | What you do | Needs | Time |
|---|---|---|---|
| 0 | Watch recorded episodes in the viewer | a browser | a minute |
| 1 | Run every experiment in its smoke mode and the test suite | Python, no key | minutes |
| 2 | Run the experiments with language models | API keys, a budget | hours to days |

Numbers in this guide (episodes, calls, costs) are copied from the records of the original studies; where a number was
not recorded separately, the guide says so.

## What to expect from a rerun

- **The code path is the paper's.** The environments in `natureswarm/natureenv`, `natureswarm/rescueenv` and
  `natureswarm/textenv` are the code that produced the paper's results, with only import lines changed
  (`tests/test_golden.py` checks 660 episodes against that code). Worlds, prompts, options, parsers and scoring are
  fixed by the mission and the seed.
- **Use Python 3.12 or later for exact episodes.** The studies ran on Python 3.13; before Python 3.12 the built-in
  `sum` of floats rounds differently, which changes some scores in their last digits and some decisions at
  thresholds.
- **A language model samples.** Agents sample at temperature 0.7 with a seed per call. Providers do not guarantee the
  same reply for the same request, and they retire and update models. A rerun of a paper cell is a new sample from
  the same design, world and seed: expect its mean over seeds to agree with the paper within the reported intervals,
  not episode by episode. The stored episodes of the paper replay exactly only from the original call cache, which is
  part of the data deposit (see Data availability in the README).
- **Model names and prices are those of November 2026** (`docs/models_and_settings.md`). Check that a model is still
  served, and its current price, before budgeting.
- **The smoke runs are not results.** They use model-free policies. For some designs no such policy exists (a
  coordinator in a district world, NatureSwarm in NatureEnv); their prompts are then answered with a valid option
  drawn at random, and the output marks those designs with an asterisk.

## Level 0: recorded episodes

```bash
natureswarm view            # or: cd viewer && python -m http.server, then open http://localhost:8000
```

The page lists 17 recorded episodes: wildfire rescues with 8 to 512 drones, the bee, ant and bird missions of
NatureEnv, and the harder held-out missions, among them stored episodes of the paper run by language models. It also
opens any other trace file. `viewer/README.md` says how each episode was recorded and by which rule its seed was
chosen.

## Level 1: offline, no key

```bash
pip install -e ".[test]"
python -m pytest -q                                          # default suite
python examples/quickstart.py                      # three designs under a silent base
for e in a b c d e f g h i j k; do natureswarm experiment $e --smoke; done
natureswarm report results/rescue-scaling-smoke              # tables from any results directory
```

Each smoke run writes its episodes under `results/<experiment>-smoke/`, prints a table and takes between one and about
twenty seconds. `natureswarm experiment span-law` (without `--smoke`) fits the span-of-control law to the paper's
own D(N) points and prints the fitted D_8, beta and N* of the seven models of Fig. 4a; this is the one main result
that needs no model call.

## Level 2: with language models

Set the keys (`GEMINI_API_KEY`, `OPENROUTER_API_KEY`; see the README and `.env.example`), then run the command of the
figure. The grid of every experiment (designs, models, team sizes, worlds, seeds) is written down in one file,
`configs/<experiment>.json`, which the experiment reads; `natureswarm experiment <name> --plan` prints the episodes it
gives. Useful
options of every experiment: `--plan` (print the episodes and stop), `--models`, `--seeds`, `--max-spend` (US$ cap on
uncached calls), `--parallel` (episodes at the same time) and `--out`. A run can be interrupted and repeated: stored
episodes are loaded, and every call is cached.

Start small. This command runs 12 episodes in about a minute, cost US$0.16 at list prices when it was run for this
release, and shows the whole path with a model:

```bash
natureswarm experiment rescue-scaling --models gemini-2.5-flash-lite --sizes 8,16 --seeds 0 \
    --designs coordinator,response-threshold,natureswarm-neighbour --max-spend 1
```

### Figure by figure

Models: "three smaller models" are Gemini 2.5 Flash-Lite (`gemini-2.5-flash-lite`), Gemini 3.1 Flash-Lite
(`gemini-3.1-flash-lite`) and gpt-oss 20B (`or/openai/gpt-oss-20b`); Argon is Gemini 4 Argon (`gemini-4-argon` on the
Gemini API, `or/google/gemini-4-argon` on OpenRouter). `natureswarm experiment <name> --help` repeats the grid of
each experiment.

| Paper item | Experiment and command | Models | Seeds | Original study: episodes, API spend |
|---|---|---|---|---|
| Fig. 1 | schematic; no experiment | | | |
| Table 1 | gains of single mechanisms, collected from the studies below | | | |
| Fig. 2a, 2c: six designs on NatureEnv's 24 missions | (a) `natureenv-grid --set main` | eight (Supplementary Table 3; identifiers in `docs/models_and_settings.md`) | 0-2 | 3,456 episodes in this grid; US$73.03 for the main study together with a ninth model's replication and a further study; self-hosted models priced at zero |
| Fig. 2b: team-wide NatureSwarm, shared board, bee, solitary | (a) `natureenv-grid --set confirmation` | Gemini 2.5 and 3.1 Flash-Lite; gpt-oss 20B and Gemma 3 12B (not used in development) | 3-5; 0-2 for the two new models | US$16.79 for NatureSwarm's development and confirmation in both environments |
| Fig. 2d: victims rescued, 8 to 128 drones | (b) `rescue-scaling` | three smaller models; Argon's coordinator with `--assign coordinator=or/google/gemini-4-argon` | 0-2 | 960 episodes, US$48.84 (span study); matched control 90 episodes, US$3.27; the information-load study, which added neighbour-only NatureSwarm, 184 episodes, US$20.98; Argon's coordinator 110 episodes, US$32.15 (with a second evolution model); Argon's own NatureSwarm 17 episodes, US$63.90 |
| Fig. 2e: adaptive NatureSwarm by team size | (e) `adaptive --part districts` | Gemini 2.5 Flash-Lite; Gemini 3.1 Flash-Lite (replication) | 600-602 | 498 episodes, US$14.82 (both parts, first model); replication 186 episodes, list price US$17.22 |
| Fig. 2f: prompt tokens per call | (b) `rescue-scaling`; `episodes.csv` lists calls and prompt tokens per episode | three smaller models | 0-2 | the episodes of Fig. 2d |
| Fig. 2g: 128 to 1,024 drones and price | (b) `rescue-scaling --range large --frontier-budget` | Argon (coordinator); Gemini 2.5 Flash-Lite (drones) | 0-2, cut by the budget rule at 1,024 drones | 110 episodes, US$246.06 in the ledger's table; the study's record gives US$249.33 of its US$270 cap. List price of one 1,024-drone episode, mean of both worlds: coordinator US$7.04, NatureSwarm US$1.94 |
| Fig. 3a, 3b: five missions where a hub can fail | (c) `hub-failures` | four (as Fig. 2b) | 3-5; NatureEnv 0-2 for the two new models | within US$16.79 (above); the first robustness grids: RescueEnv US$20.99, NatureEnv US$13.08 |
| Fig. 3c: each design under each disruption | (c) `hub-failures --designs ...` and (d) `realtime --study links` | three smaller models; Argon's coordinator | as the studies | not recorded as one study |
| Fig. 3d: slow, lossy links | (d) `realtime --study links` | Gemini 2.5 and 3.1 Flash-Lite; gpt-oss 20B as a replication | 0-2 | US$37.94 (realistic-constraint study) |
| Fig. 3e: simulated real time, 16 to 256 drones | (d) `realtime` | Argon (coordinator, two-level coordinator); Gemini 2.5 Flash-Lite (drones) | 0-3 | 342 episodes, US$174.86 (list price US$206.13, cap US$230) |
| Fig. 3f: adaptive NatureSwarm in four 8-drone missions | (e) `adaptive --part missions` | as Fig. 2e | 600-605 | see Fig. 2e |
| Fig. 4a-c: span-of-control law | (f) `span-law` on the paper's points; `span-law --runs DIR` on your own `rescue-scaling` episodes | seven | 0-2 | fits: no call. First out-of-sample test 36 episodes, US$9.00; second 96 episodes, US$3.66 |
| Fig. 4d: padded prompts | (g) `padding-planner --part padding` | three smaller models; Argon at the 128-drone length | 0-2 | 120 episodes, US$9.35 |
| Fig. 4e: stronger central designs | (g) `padding-planner --part planner` | three smaller models | 0-2 | state table, per-district, planner: 188 episodes, US$29.79; planner tool: 90 episodes, US$1.11 |
| Fig. 4f: coupled districts | (h) `coupled-districts` | three smaller models; adaptive NatureSwarm with the two Gemini models on seeds 5010-5014 | 0-2 | 546 episodes, US$40.13; planner tool 54 episodes, US$0.74; NatureSwarm on new seeds US$72.26 (ledger total, cap US$90) |
| Fig. 5a-d: how a coordinator loses rescues | one 32-drone episode of (b): `natureswarm run rescue --design coordinator --world simple --drones 32 --seed 2 --model gemini-2.5-flash-lite --json ep.json`; the record's `result.span` lists every call and every assignment | Gemini 2.5 Flash-Lite | 2 | the episodes of Fig. 2d |
| Fig. 5e: text task | (i) `text-task`; `--clean` for the replication | three smaller models; Argon's coordinator with 4 and 64 agents | task instances 0-5 | 3,082 episodes, US$14.90; replication 3,456 episodes, US$13.25 |
| Extended Data Fig. 1a, 1b, 1e: whole-team evolution | (j) `team-evolution --heldout` | Gemini 2.5 Flash-Lite; one 64-drone line with Gemini 3.1 Flash-Lite | lines 0-1; held-out seeds 200-209 (200-204 with 64 drones) | 1,398 episodes, US$28.07 |
| Extended Data Fig. 1c, 1d, 1f | modules only, no script: see below | | | 16-drone lines 250 episodes, US$43.85; more lines and random search 3,255 episodes, US$52.74; levels of selection 4,054 and 4,071 episodes, US$32.58 and US$27.08 |
| Supplementary Note 18: eight harder held-out missions of NatureEnv | (k) `natureenv-hard`; `--paper` prints the stored summary of the paper's run without running anything | Gemini 2.5 and 3.1 Flash-Lite, gpt-oss 20B, Gemma 3 12B | 20-22 | 672 episodes (seven designs), US$3.76 at list prices |
| Supplementary Note 8: NatureSwarm's modules removed one at a time | no grid script; one episode: `natureswarm run rescue --design natureswarm-neighbour-fade10 --world simple --drones 128 --seed 4500 --without searched-cells --model gemini-2.5-flash-lite` (`natureswarm designs --modules` lists the modules) | Gemini 2.5 Flash-Lite, gpt-oss 20B | 4500-4503 with 128 drones; 4500-4509 in the eight-drone missions | 312 episodes, US$19.23 |

A script's default grid is the full cross of the designs, models, team sizes and seeds named in its help text. Some
original studies ran fewer cells: budget rules removed seeds or sizes before they ran, and some designs ran with one
model or on other seeds (the last column gives what each study ran). `--plan` prints the size of a grid before
anything runs; `--models`, `--designs`, `--sizes` and `--seeds` cut it to the cells of a figure.

Costs are API spend on calls that were not served from the call cache, as recorded in each study's ledger; a study
that shared cells with an earlier one paid less than its list price. The 28 later studies listed in the ledger add
up to 63,531 episodes, 8,677,256 calls and US$1,716.58.

### Settings of each experiment

Each line is the default grid of the paper's run, as held in `configs/<experiment>.json`. "Three smaller models" are
Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite and gpt-oss 20B.

| | Experiment | Paper item | Designs | Models | Team sizes and worlds | Seeds | Episodes of the default grid |
|---|---|---|---|---|---|---|---|
| a | `natureenv-grid` | Fig. 2a, Fig. 2b, Fig. 2c | main set: coordinator, solitary, bee, ant, flock, broadcast; confirmation set: coordinator, natureswarm, shared-board, bee, solitary | main set: Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, Gemma 3 12B, gpt-oss 20B, Qwen3 8B, Llama 3.1 8B Instruct, OLMo 2 7B Instruct, Mistral 7B Instruct v0.3; confirmation set: Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B, Gemma 3 12B | the 24 missions of NatureEnv; the confirmation set adds nest-k7-liars, trail-block-early | 0-2; confirmation set: 3-5, and 0-2 for gpt-oss 20B and Gemma 3 12B | 3,456 (--set main); 1,560 (--set confirmation) |
| b | `rescue-scaling` | Fig. 2d, Fig. 2f, Fig. 2g | 8 to 128 drones: coordinator, matched-coordinator, response-threshold, natureswarm, natureswarm-neighbour, bee, solitary, two-level-coordinator; 128 to 1,024 drones (--range large): coordinator, response-threshold, natureswarm-neighbour-fade10 | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B; with --range large: Gemini 2.5 Flash-Lite for the drones and Gemini 4 Argon for the coordinator | 8, 16, 32, 64, 128 drones, and 128, 256, 512, 1,024 drones with --range large; simple and complex world | 0-2 | 720; 72 with --range large |
| c | `hub-failures` | Fig. 3a, Fig. 3b, Fig. 3c | coordinator, natureswarm | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B, Gemma 3 12B | RescueEnv, 8 drones: rescue-basefail (silent base), rescue-blackout (radio loss), rescue-misinfo (false reports), rescue-clustered (reference (drones)); NatureEnv: nest-k7-liars (lying scouts), nest-k7-static (reference (scouts)), trail-block-early (blocked trail), trail-block (reference (trail)) | RescueEnv 3-5; NatureEnv 3-5, and 0-2 for gpt-oss 20B and Gemma 3 12B | 192 |
| d | `realtime` | Fig. 3d, Fig. 3e | simulated time: coordinator, two-level-coordinator, response-threshold, natureswarm-neighbour-fade10; slow, lossy links (--study links): coordinator, two-level-coordinator, solitary, bee, ant, flock, broadcast, shared-board, natureswarm | simulated time: Gemini 2.5 Flash-Lite for the drones, Gemini 4 Argon for the coordinator and the two-level coordinator; links: Gemini 2.5 and 3.1 Flash-Lite | simulated time: 16, 32, 64, 128, 256 drones, clustered and wildfire world, conditions realistic and ideal; links: rt-clustered-32, rt-clustered-64, rt-wildfire-32, rt-wildfire-64 | simulated time 0-3; links 0-2 | 320; 432 with --study links |
| e | `adaptive` | Fig. 2e, Fig. 3f | coordinator, natureswarm-adaptive, natureswarm, natureswarm-neighbour-fade10, response-threshold | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite | districts: 8, 16, 32, 64, 128 drones, simple and complex world; missions with 8 drones: rescue-clustered, rescue-misinfo, rescue-basefail, rescue-blackout | districts 600-602; missions 600-605 | 540 (300 in districts, 240 in missions) |
| f | `span-law` | Fig. 4a, Fig. 4b, Fig. 4c | the coordinator against the best decentralized design per cell (bee, natureswarm, response-threshold) | the stored D(N) points of the seven models of Fig. 4a; with --runs DIR, the models of your own rescue-scaling run | fitted on 8, 16 and 32 drones; predicts 64 drones and more | none: no episode is run | none |
| g | `padding-planner` | Fig. 4d, Fig. 4e | padding: the coordinator with prompts padded to their length at 32, 64 and 128 drones (neutral and foreign text); stronger central designs: coordinator, state-table-coordinator, per-district-coordinator, planner-tool-coordinator, two-level-coordinator, greedy-planner, response-threshold | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B | padding: 8 drones; stronger central designs: 8, 16, 32, 64, 128 drones; simple and complex world | 0-2 | 696 (126 padding, 570 stronger central designs) |
| h | `coupled-districts` | Fig. 4f | coordinator, state-table-coordinator, planner-tool-coordinator, response-threshold, natureswarm-neighbour, natureswarm, natureswarm-adaptive, greedy-planner, district-planner | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B; the two planners use no model | 32 and 64 drones; simple and complex world; coupling 0, 0.25, 0.5, 0.75 | 0-2 | 1,104 |
| i | `text-task` | Fig. 5e | coordinator, shared-board, neighbour-exchange, evidence-threshold, solitary; --clean adds per-case-coordinator | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B | 4, 8, 16, 32, 64 agents on a ring | task instances 0-5, every team of an instance | 2,790; 3,348 with --clean |
| j | `team-evolution` | Extended Data Fig. 1a, Extended Data Fig. 1b, Extended Data Fig. 1e | whole-team genomes: central or self-organized control, levels, channel and the switches of each mechanism | Gemini 2.5 Flash-Lite | three regimes: 8 drones, 64 drones, 8 drones with a silent base; 2 lines of 10 genomes for 5 generations | training seeds drawn per generation (5; 1 with 64 drones); held-out seeds 200-209 (200-204 with 64 drones) | at most 500, 100 and 500 per regime (identical designs share episodes) |
| k | `natureenv-hard` | Supplementary Note 18 | coordinator, natureswarm, solitary, bee, ant, flock, broadcast | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B, Gemma 3 12B | the eight harder missions: nest-k12-rival, nest-k12-glimpse, trail-maze, forage-risk, compete-flux-vs-hierarchy, compete-flux-vs-broadcast, migrate-f30-barrier, migrate-f30-crosswind | 20-22 | 672 |

The last column counts the full cross that `--plan` prints; the figure-by-figure table above gives what each original
study ran. `natureswarm report <results directory>` turns the episodes of any of these runs into tables and paired
comparisons (`docs/reading_scores.md`).

### What this release does not rerun

The package holds the modules of every study, but only the eleven experiments above have a script. Without a script:

- the analysis of the registered tests (cluster bootstrap, mixed models, Holm correction) and the figure scripts:
  the experiments print means per cell and write `summary.csv` and `episodes.csv` for your own analysis;
- random search and the further lines of evolution, the 16-drone lines with Argon, the search-method rounds and the
  levels-of-selection studies (`rescueenv/evo_span.py`, `evo_methods*.py`, `levels.py`, `levels_costly.py`,
  `natureenv/economy.py`, `evo_economy.py`);
- the earlier switching design (`router`), the batched coordinator, the three-level coordinator and the cap on calls
  in flight (`rescueenv/router.py`, `centre_batched.py`, `frontier_span.py`, `natureenv/realtime_queue.py`); each is
  reachable through `natureswarm.designs` or its module;
- the spend ledgers, registration gates and cache-only replays of the original runners. The experiment scripts here
  build every episode with the same constructor and engine settings and keep only resume, cache and `--max-spend`.

`docs/name_mapping.md` lists the module of every study, and `docs/registrations.md` the registration document of each.

### Settings that differ by model

- Reasoning models' drones received 2,000 output tokens per call (`--max-output-tokens 2000`); Argon's coordinator
  32,768 in the studies with 128 drones or more and in simulated time (`--frontier-budget`, applied automatically by
  `realtime`).
- gpt-oss 20B ran at low reasoning effort; Gemini 2.5 Flash-Lite was asked for no thinking in RescueEnv and the text
  task. `natureswarm/engine.py` applies both rules.
- Call speeds in simulated time are the registered ones (`natureswarm/engine.py`, `CALL_SPEEDS`); a model without a
  registered speed is timed as Gemini 2.5 Flash-Lite.
