# Reproducing the paper

This guide maps every figure, Results claim and Supplementary Note of "Nature-inspired coordination helps multi-agent
language-model systems where central control reaches its limits" (version 90 of the manuscript) to a command of this
repository, with the models and the cost of the original study. It has four levels.

Supplementary Notes follow the version 90 numbering (16 notes). Comments in scripts written earlier may name the old
numbers (34 notes, versions 84 to 89); they map as follows: 1 to 1; 2 and 17 to 2; 3, 4, 5, 29 and the coupled
districts and shared area of 6 to 3; 11 to 4; 8 and 21 to 5; 16, 19 and 25 to 6; 7, 14 and 18 to 7; 15 to 8; 27 and
31 to 9; 23 to 10; 24 and 26 to 11; 9, 10 and the drift check of 22 to 12; 20 and 32 to 13; 34 to 14; the text task
of 6 and the hospital transfers of 30 to 15; 12 and 13 to 16. Old Note 28 (the long reports behind the Results) is
gone; old Notes 30 and 33 went to Notes 7, 9, 10, 11 and 12 by topic.

| Level | What you do | Needs | Time |
|---|---|---|---|
| 0 | Watch recorded episodes in the viewer | a browser | a minute |
| 1 | Run every experiment in its smoke mode and the test suite | Python, no key | minutes |
| 2 | Run the experiments with language models | API keys, a budget | hours to days |
| 3 | Redraw every figure from the stored results | the data deposit | minutes |

Numbers in this guide (episodes, calls, costs) are copied from the records of the original studies; where a number was
not recorded separately, the guide says so.

## What to expect from a rerun

- **The code path is the paper's.** The environments in `natureswarm/natureenv`, `natureswarm/rescueenv`,
  `natureswarm/pandemicenv` and `natureswarm/textenv` are the code that produced the paper's results, with only import
  lines and data paths changed (`tests/test_golden.py` checks 660 episodes against that code, and
  `tests/test_pandemic.py` replays stored PandemicEnv episodes exactly). The scripts in `paper/` are the studies' own
  runners, analyses and figure scripts, with the same changes. Worlds, prompts, options, parsers and scoring are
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
own D(N) points and prints the fitted D_8, beta and N* of the seven models of Supplementary Note 4; this is the one main result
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

### Figure by figure (version 90 of the manuscript)

Models: "smaller models" are Gemini 2.5 Flash-Lite (`gemini-2.5-flash-lite`), Gemini 3.1 Flash-Lite
(`gemini-3.1-flash-lite`) and gpt-oss 20B (`or/openai/gpt-oss-20b`); Argon is Gemini 4 Argon (`gemini-4-argon` on the
Gemini API, `or/google/gemini-4-argon` on OpenRouter). Two kinds of command appear below. `natureswarm experiment`
runs one of the eleven packaged experiments; `python paper/runners/<script>.py` runs the study's own script as it ran
for the paper (see [paper/README.md](paper/README.md); each script's docstring gives its options). Every figure is
redrawn from stored results with `python paper/figures/<script>.py` (Level 3 below).

| Paper item | Command | Models | Original study: episodes, API spend |
|---|---|---|---|
| Fig. 1 | schematic; no experiment | | |
| Fig. 2a-c: how NatureSwarm works in RescueEnv | schematic of the settings in Methods M2 | | |
| Fig. 2d: victims rescued, 8 to 128 drones: central coordinator, response-threshold drones, NatureSwarm, NatureSwarm with a coordinator | `python paper/runners/r14_x2_run.py` (study X-2, ten new seeds, two worlds) | Gemini 2.5 and 3.1 Flash-Lite | X-2: 2,068 episodes, US$113.04 |
| Fig. 2e: NatureSwarm with a coordinator in four 8-drone missions | `python paper/runners/r14_x2_run.py` (missions part) | Gemini 2.5 Flash-Lite (and 3.1 Flash-Lite means) | within X-2 |
| Fig. 2f: 128 to 1,024 drones, rescues and price; message board | `natureswarm experiment rescue-scaling --range large --frontier-budget`; board: `python paper/runners/r39_board_run.py run --part scale` and `--part large` | Argon (coordinator); Gemini 2.5 Flash-Lite (drones) | 110 episodes, US$246.06; message-board study US$694.15 in all parts |
| Fig. 2g,h: PandemicEnv, 16 to 1,024 counties: NatureSwarm, state coordinator, detection program, message board | `python paper/runners/pandemic_p6_run.py rules` and `run`; one episode: `natureswarm run pandemic --design natureswarm --counties 256 --seed 400 --model gemini-3.1-flash-lite`; board: `python paper/runners/r39_board_run.py run --part pandemic` | Gemini 2.5 and 3.1 Flash-Lite; programs without a model | P6: 90 model episodes, about US$160; board about US$486 |
| Fig. 3a, 3c: six designs on NatureEnv's 24 missions | `natureswarm experiment natureenv-grid --set main` | eight (Supplementary Table 3) | 3,456 episodes; US$73.03 with a ninth model's replication |
| Fig. 3b: NatureSwarm, message board, bee design, solitary agents, new seeds | `natureswarm experiment natureenv-grid --set confirmation` | Gemini 2.5 and 3.1 Flash-Lite, gpt-oss 20B, Gemma 3 12B | US$16.79 (development and confirmation) |
| Fig. 3d: prompt tokens of one call | `natureswarm experiment rescue-scaling`; `episodes.csv` lists calls and prompt tokens | smaller models | the episodes of Fig. 3e |
| Fig. 3e: 41% against 79% with 128 drones | `natureswarm experiment rescue-scaling` | smaller models | 960 episodes, US$48.84 |
| Fig. 3f: each model's central coordinator, matched control, district and two-level coordinators, NatureSwarm's default setting | `natureswarm experiment rescue-scaling --designs coordinator,matched-coordinator,two-level-coordinator,response-threshold,natureswarm-neighbour-fade10`; district coordinators `python paper/runners/r28_district_coord_run.py`; default NatureSwarm `python paper/runners/r34_conf10_run.py` | smaller models; Argon's coordinator with `--assign coordinator=or/google/gemini-4-argon` | span study as Fig. 3e; Argon's coordinator 110 episodes, US$32.15 |
| Fig. 4a: options and cadence of the coordinator | `python paper/runners/nc_v45_options_cadence_run.py` | smaller models | 600 episodes, US$24.98 |
| Fig. 4b: padded prompts | `natureswarm experiment padding-planner --part padding` | smaller models; Argon at the 128-drone length | 120 episodes, US$9.35 |
| Fig. 4c: stronger central designs (state table, planner tool, greedy planner) | `natureswarm experiment padding-planner --part planner` | smaller models; the planner uses no model | US$29.79 and US$1.11 |
| Fig. 4d: coordinator matched to the drones' prompt tokens or calls | `python paper/runners/nc_v45_budget_matched_run.py`, `python paper/runners/nc_batched_centre_run.py` | smaller models | US$57.02 and US$4.89 |
| Fig. 4e-g: the span-of-control law, its test on four new models, misplaced orders | stored results: `python paper/analysis/b1_law_reanalysis.py`; the fifth test: `python paper/runners/law_r18_l7_run.py`; the earlier form of the law: `natureswarm experiment span-law` | seven models; Gemini 3.5 Flash-Lite, 3.8 Flash, 4 Carbon and 4 Hydrogen | fifth test 294 episodes, US$329.22; fits: no call |
| Fig. 5a,b: a replayed 32-drone episode | `natureswarm run rescue --design coordinator --world simple --drones 32 --seed 2 --model gemini-2.5-flash-lite --json ep.json` gives a new sample; the replay of the stored call needs the call cache of the data deposit | Gemini 2.5 Flash-Lite | the episodes of Fig. 3e |
| Fig. 5c,d: evolution of organizations | `natureswarm experiment team-evolution --heldout`; wider genome `python paper/runners/r34_evo2_run.py` | Gemini 2.5 Flash-Lite (and 3.1 Flash-Lite) | 1,398 episodes, US$28.07; wider genome 857 episodes, US$11.62 |
| Fig. 6a: five missions where a hub can fail | `natureswarm experiment hub-failures`; NatureSwarm's default setting on new seeds `python paper/runners/nc_e1_onehop_run.py` | four models; two Gemini models | US$16.79 (above); default setting 297 episodes, US$12.65 |
| Fig. 6b: each design under each disruption | `natureswarm experiment hub-failures --designs ...`, `natureswarm experiment realtime --study links`; board `python paper/runners/r39_board_run.py run --part disrupt` | smaller models; Argon's coordinator | as the studies |
| Fig. 6c: slow, lossy links | `natureswarm experiment realtime --study links` | Gemini 2.5 and 3.1 Flash-Lite | US$37.94 |
| Fig. 6d: simulated real time, 16 to 256 drones; cap of four calls in flight | `natureswarm experiment realtime`; cap `python paper/runners/nc_v45_concurrency_argon_run.py` | Argon (coordinator, two-level coordinator, NatureSwarm); Gemini 2.5 Flash-Lite (drones) | 342 episodes, US$174.86; cap 48 episodes, US$61.07 |
| Fig. 6e: rescues by time step under a silent base | `natureswarm experiment team-evolution --heldout` | Gemini 2.5 and 3.1 Flash-Lite | within the evolution study |

### Results and Supplementary Notes without a figure of their own

| Paper item | Command | Original study |
|---|---|---|
| Radio loss and a silent base in 64-drone worlds: NatureSwarm 9.9 to 46.9 points ahead of each of the strongest central designs (Supplementary Note 10) | `python paper/runners/r14_x1_run.py` | X-1: 1,252 episodes, US$121.99 |
| Main comparisons on 14 new worlds and further seeds (Supplementary Note 11) | `python paper/runners/r14_x4_run.py` | X-4: 392 episodes, US$93.87 |
| A reversible switch (Supplementary Note 6) | `python paper/runners/r14_x3_run.py` | X-3: 800 episodes, US$71.02 |
| Real-time lead under other timing settings, pipelined coordinator (Supplementary Note 9) | `python paper/runners/r14_x5_run.py` | X-5: US$38.53 |
| Argon's message board, 32 to 128 drones (Supplementary Note 14) | `python paper/runners/r39_argon_board_run.py` | 18 episodes, US$186.86 |
| Message board in all three test beds (Supplementary Note 14) | `python paper/runners/r39_board_run.py run --part ...`, analysis `python paper/analysis/r39_board_analyze.py` | US$694.15 |
| Real time in one area whose victims grow (Supplementary Note 9) | `python paper/runners/r29_rt_shared_run.py` | 112 episodes, US$72.54 |
| PandemicEnv: automated search over 104 combinations of mechanisms (Supplementary Note 13) | `python paper/runners/pandemic_search_r32.py run` (programs only, no model) | no API spend |
| PandemicEnv: state coordinators given the same general alerts, more seeds (Supplementary Note 13) | `python paper/runners/pandemic_r34_run.py` | about US$35 |
| PandemicEnv: every earlier study (Supplementary Note 13) | `python paper/runners/pandemic_run.py run --stage p1` (and `p2-*`, `p3`, `p4`, `p5`) | as recorded in the note |
| Hospital transfers (Supplementary Note 15) | `python paper/runners/surge_run.py` (needs the HHS file, see docs/environments.md) | about US$34 |
| Shared area, 8 to 64 drones (Supplementary Notes 3, 4) | `python paper/runners/nc_shared_area_run.py` | about US$16.5 |
| Harder held-out missions of NatureEnv (Supplementary Note 2) | `natureswarm experiment natureenv-hard`; `--paper` prints the stored summary | 672 episodes, US$3.76 |
| Coupled districts and the text task (Supplementary Note 15) | `natureswarm experiment coupled-districts`; `natureswarm experiment text-task` | 546 episodes, US$40.13; 3,082 episodes, US$14.90 |
| NatureSwarm's modules removed one at a time (Supplementary Note 5) | `natureswarm run rescue --design natureswarm-neighbour-fade10 --world simple --drones 128 --seed 4500 --without searched-cells --model gemini-2.5-flash-lite` | 312 episodes, US$19.23 |
| Levels of selection (Supplementary Note 12) | `python paper/runners/nc_levels_run.py`, `nc_levels_costly_run.py` | US$32.58 and US$27.08 |

The runners of registered studies keep their checks: they start a run only when the data root holds the study's
registration in its git history, as the original runs did, so run them from a git checkout of the data deposit.
Their `--help` works anywhere. [paper/README.md](paper/README.md) lists every script, the
study it belongs to and the files it reads.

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
| a | `natureenv-grid` | Fig. 3a, Fig. 3b, Fig. 3c | main set: coordinator, solitary, bee, ant, flock, broadcast; confirmation set: coordinator, natureswarm, shared-board, bee, solitary | main set: Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, Gemma 3 12B, gpt-oss 20B, Qwen3 8B, Llama 3.1 8B Instruct, OLMo 2 7B Instruct, Mistral 7B Instruct v0.3; confirmation set: Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B, Gemma 3 12B | the 24 missions of NatureEnv; the confirmation set adds nest-k7-liars, trail-block-early | 0-2; confirmation set: 3-5, and 0-2 for gpt-oss 20B and Gemma 3 12B | 3,456 (--set main); 1,560 (--set confirmation) |
| b | `rescue-scaling` | Fig. 3e, Fig. 3d, Fig. 2f | 8 to 128 drones: coordinator, matched-coordinator, response-threshold, natureswarm, natureswarm-neighbour, bee, solitary, two-level-coordinator; 128 to 1,024 drones (--range large): coordinator, response-threshold, natureswarm-neighbour-fade10 | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B; with --range large: Gemini 2.5 Flash-Lite for the drones and Gemini 4 Argon for the coordinator | 8, 16, 32, 64, 128 drones, and 128, 256, 512, 1,024 drones with --range large; simple and complex world | 0-2 | 720; 72 with --range large |
| c | `hub-failures` | Fig. 6a, Fig. 6b | coordinator, natureswarm | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B, Gemma 3 12B | RescueEnv, 8 drones: rescue-basefail (silent base), rescue-blackout (radio loss), rescue-misinfo (false reports), rescue-clustered (reference (drones)); NatureEnv: nest-k7-liars (lying scouts), nest-k7-static (reference (scouts)), trail-block-early (blocked trail), trail-block (reference (trail)) | RescueEnv 3-5; NatureEnv 3-5, and 0-2 for gpt-oss 20B and Gemma 3 12B | 192 |
| d | `realtime` | Fig. 6c, Fig. 6d | simulated time: coordinator, two-level-coordinator, response-threshold, natureswarm-neighbour-fade10; slow, lossy links (--study links): coordinator, two-level-coordinator, solitary, bee, ant, flock, broadcast, shared-board, natureswarm | simulated time: Gemini 2.5 Flash-Lite for the drones, Gemini 4 Argon for the coordinator and the two-level coordinator; links: Gemini 2.5 and 3.1 Flash-Lite | simulated time: 16, 32, 64, 128, 256 drones, clustered and wildfire world, conditions realistic and ideal; links: rt-clustered-32, rt-clustered-64, rt-wildfire-32, rt-wildfire-64 | simulated time 0-3; links 0-2 | 320; 432 with --study links |
| e | `adaptive` | Supplementary Note 6 | coordinator, natureswarm-adaptive, natureswarm, natureswarm-neighbour-fade10, response-threshold | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite | districts: 8, 16, 32, 64, 128 drones, simple and complex world; missions with 8 drones: rescue-clustered, rescue-misinfo, rescue-basefail, rescue-blackout | districts 600-602; missions 600-605 | 540 (300 in districts, 240 in missions) |
| f | `span-law` | Supplementary Note 4 | the coordinator against the best decentralized design per cell (bee, natureswarm, response-threshold) | the stored D(N) points of the seven models of Supplementary Note 4; with --runs DIR, the models of your own rescue-scaling run | fitted on 8, 16 and 32 drones; predicts 64 drones and more | none: no episode is run | none |
| g | `padding-planner` | Fig. 4b, Fig. 4c | padding: the coordinator with prompts padded to their length at 32, 64 and 128 drones (neutral and foreign text); stronger central designs: coordinator, state-table-coordinator, per-district-coordinator, planner-tool-coordinator, two-level-coordinator, greedy-planner, response-threshold | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B | padding: 8 drones; stronger central designs: 8, 16, 32, 64, 128 drones; simple and complex world | 0-2 | 696 (126 padding, 570 stronger central designs) |
| h | `coupled-districts` | Supplementary Note 3 | coordinator, state-table-coordinator, planner-tool-coordinator, response-threshold, natureswarm-neighbour, natureswarm, natureswarm-adaptive, greedy-planner, district-planner | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B; the two planners use no model | 32 and 64 drones; simple and complex world; coupling 0, 0.25, 0.5, 0.75 | 0-2 | 1,104 |
| i | `text-task` | Supplementary Note 15 | coordinator, shared-board, neighbour-exchange, evidence-threshold, solitary; --clean adds per-case-coordinator | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B | 4, 8, 16, 32, 64 agents on a ring | task instances 0-5, every team of an instance | 2,790; 3,348 with --clean |
| j | `team-evolution` | Fig. 5c,d | whole-team genomes: central or self-organized control, levels, channel and the switches of each mechanism | Gemini 2.5 Flash-Lite | three regimes: 8 drones, 64 drones, 8 drones with a silent base; 2 lines of 10 genomes for 5 generations | training seeds drawn per generation (5; 1 with 64 drones); held-out seeds 200-209 (200-204 with 64 drones) | at most 500, 100 and 500 per regime (identical designs share episodes) |
| k | `natureenv-hard` | Supplementary Note 2 | coordinator, natureswarm, solitary, bee, ant, flock, broadcast | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B, Gemma 3 12B | the eight harder missions: nest-k12-rival, nest-k12-glimpse, trail-maze, forage-risk, compete-flux-vs-hierarchy, compete-flux-vs-broadcast, migrate-f30-barrier, migrate-f30-crosswind | 20-22 | 672 |

The last column counts the full cross that `--plan` prints; the figure-by-figure table above gives what each original
study ran. `natureswarm report <results directory>` turns the episodes of any of these runs into tables and paired
comparisons (`docs/reading_scores.md`).

### What the packaged experiments do not cover

The eleven packaged experiments rebuild every episode with the same constructor and engine settings as the original
runners and keep only resume, cache and `--max-spend`. Everything else ran from the studies' own scripts, which are in
`paper/runners` (spend ledgers, registration gates and cache-only replays included), with their analyses in
`paper/analysis`: the registered tests (cluster bootstrap, mixed models, Holm correction), the studies X-1 to X-5,
the message board, PandemicEnv, the law's fifth test, the wider evolution, random search, the search-method rounds
and the levels of selection. `docs/name_mapping.md` lists the module of every study, and `docs/registrations.md` the
registration document of each.

### Settings that differ by model

- Reasoning models' drones received 2,000 output tokens per call (`--max-output-tokens 2000`); Argon's coordinator
  32,768 in the studies with 128 drones or more and in simulated time (`--frontier-budget`, applied automatically by
  `realtime`).
- gpt-oss 20B ran at low reasoning effort; Gemini 2.5 Flash-Lite was asked for no thinking in RescueEnv and the text
  task. `natureswarm/engine.py` applies both rules.
- Call speeds in simulated time are the registered ones (`natureswarm/engine.py`, `CALL_SPEEDS`); a model without a
  registered speed is timed as Gemini 2.5 Flash-Lite.

## Level 3: redraw the figures from stored results

The episode records and analysis outputs of the original studies go to a public data deposit on publication (about
3 GB; a 12 GB call cache allows exact replays of stored episodes). Unpack it and point the scripts at it:

```bash
export NATURESWARM_PAPER_ROOT=/path/to/the/deposit
NATURE_FIG_STYLE=nmi python paper/figures/nature_v44_fig_scale.py          # Fig. 3, written to paper/out
```

[paper/README.md](paper/README.md) gives the script of every figure and [paper/data_manifest.tsv](paper/data_manifest.tsv)
the files each one reads (1,311 files, 122 MB for the six main figures).
