<!--
  Links. The badges of the header are the one place where outside links live: project page, demo video, hosted
  episode viewer and repository. The paper is not public yet, so its badge carries no address: add href="..." to
  its <a> below when it is.
-->

<p align="center">
  <a href="https://natureswarm.com">
    <img src="assets/logo.png" alt="NatureSwarm logo" height="63">
  </a>
</p>

<h1 align="center">
NatureSwarm: Nature-Inspired Coordination for Multi-Agent Systems of Language Models
</h1>

<p align="center">
A library that puts the coordination mechanisms of animal collectives into teams of language-model agents, on any task, and the three test beds, designs and experiments of the paper.
</p>

<div align="center">
  <a href="https://natureswarm.com"><img src="https://img.shields.io/badge/Website-50C878?style=for-the-badge&logo=google-chrome&logoColor=white" alt="Project website"></a>
  <a><img src="https://img.shields.io/badge/Paper-B31B1B?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Paper (link to be added)"></a>
  <a href="https://natureswarm.com/#video"><img src="https://img.shields.io/badge/Demo%20video-FF9500?style=for-the-badge&logo=youtube&logoColor=white" alt="Demo video"></a>
  <a href="https://natureswarm.com/viewer.html"><img src="https://img.shields.io/badge/Episode%20viewer-1F6F5C?style=for-the-badge&logo=airplayvideo&logoColor=white" alt="Episode viewer"></a>
  <a href="https://github.com/NatureSwarm/NatureSwarm"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub repository"></a>
</div>

<div align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT licence"></a>
  <a href="#system-requirements"><img src="https://img.shields.io/badge/python-3.10%20to%203.13-3776AB?logo=python&logoColor=white" alt="Python 3.10 to 3.13"></a>
  <a href="#tests"><img src="https://img.shields.io/badge/tests-pytest%2C%20offline-2EA44F" alt="Tests: pytest, offline"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/release-1.0.0-informational" alt="Release 1.0.0"></a>
</div>

<br>

<p align="center">
  <img src="assets/logos/illinois.svg" height="40" alt="University of Illinois Urbana-Champaign" align="middle">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/logos/together_mark.png" height="36" alt="Together AI" align="middle">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/logos/google.svg" height="30" alt="Google" align="middle">&nbsp;&nbsp;&nbsp;&nbsp;
  <b>MatrAIx</b>&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/logos/harvard.svg" height="36" alt="Harvard University" align="middle">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/logos/stanford.svg" height="28" alt="Stanford University" align="middle">
</p>

<table align="center">
  <tr>
    <td align="center" width="50%"><img src="assets/demo_rescue.gif" alt="Wildfire rescue with 128 drones: coordinator and NatureSwarm, neighbour sharing side by side" width="100%"></td>
    <td align="center" width="50%"><img src="assets/demo_ridge.gif" alt="Migration past a ridge: coordinator, NatureSwarm, network-wide sharing and flock design side by side" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><b>RescueEnv, 128 drones.</b> The coordinator and NatureSwarm, neighbour sharing on the same map, both run by Gemini 2.5 Flash-Lite (stored episodes of the paper, seed 1).</td>
    <td align="center"><b>NatureEnv, a ridge across the migration route.</b> Coordinator, NatureSwarm, network-wide sharing and the flock design, Gemini 2.5 Flash-Lite (harder held-out mission, seed 20).</td>
  </tr>
  <tr>
    <td align="center"><img src="assets/demo_bees.gif" alt="Honeybee scouts choosing among seven cavities" width="100%"></td>
    <td align="center"><img src="assets/demo_ants.gif" alt="Ants forming a trail on the shortest of three paths" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><b>NatureEnv, nest-site selection.</b> 24 scouts of the bee design choose among seven cavities (model-free policy, seed 0).</td>
    <td align="center"><b>NatureEnv, trails.</b> 24 foragers of the ant design and three paths to one food source (model-free policy, seed 0).</td>
  </tr>
</table>

<p align="center"><sub>Each animation is a recorded episode, rendered with <code>natureswarm render</code>; the commands are under <a href="#watching-a-run">Watching a run</a>, and <a href="viewer/README.md">viewer/README.md</a> says how each recording was chosen.</sub></p>

## Overview

Multi-agent systems of large language models are growing from a few agents to thousands, and many rely on a
**central coordinator**: one agent that reads every report and gives every order. Animal groups coordinate without
one. Birds in a flock attend to a few neighbours, honeybee scouts recruit only to nest sites they have inspected, and
ants mark finished work with trails that fade. This repository holds two things:

- **NatureSwarm as a library for any task.** Describe your environment in six methods, and NatureSwarm, a central
  coordinator, a message board and solitary agents run on it, with a language model or without one. A search chooses
  NatureSwarm's mechanisms for your task on development worlds and tests the choice on new ones.
- **Everything behind the paper** *"Nature-inspired coordination helps multi-agent language-model systems where
  central control reaches its limits"*: three test beds with up to 1,024 agents (collective decisions of animal
  groups, a drone rescue and an epidemic response), every design, every experiment and the scripts that draw the
  figures, and a viewer that replays recorded episodes.

**Contents:** [Ways to use this repository](#ways-to-use-this-repository) ·
[NatureSwarm on your own task](#natureswarm-on-your-own-task) · [Core design](#core-design) ·
[News](#news-and-updates) · [Setup](#setup) · [Quick start](#quick-start) ·
[Check before you run](#check-before-you-run) · [Evaluation modes](#evaluation-modes) ·
[Reading the scores](#reading-the-scores) · [Watching a run](#watching-a-run) ·
[Reproducing the paper](#reproducing-the-paper) · [Customization](#customization) ·
[Results at a glance](#results-at-a-glance) · [Repository layout](#repository-layout) · [Team](#team) ·
[Citation](#citation)

## Ways to use this repository

| You want to | Start here | Needs |
|---|---|---|
| put NatureSwarm on your own multi-agent task and let it choose its mechanisms | [docs/use_in_your_project.md](docs/use_in_your_project.md), `examples/custom_task.py` | Python; a model key for language-model agents |
| compare a central coordinator, a message board and NatureSwarm on a task | `natureswarm compare` | nothing for model-free agents |
| rerun an experiment of the paper or redraw a figure | [REPRODUCE.md](REPRODUCE.md), [paper/README.md](paper/README.md) | Python; keys and a budget for model runs; the data deposit for redrawing |
| extend the paper's test beds with a design or a mission | [docs/customization.md](docs/customization.md) | Python |
| read the exact prompts an agent receives in any test bed and design | `natureswarm prompts`, [docs/prompts.md](docs/prompts.md) | nothing (no model is called) |
| watch recorded episodes | `natureswarm view` | a browser |

## NatureSwarm on your own task

```python
from natureswarm.core import Task, Option, Fact, StepResult, SwarmConfig, compare, search

class MyTask(Task):                      # six methods: agents, describe, observe, options, step, score
    ...                                  # (complete examples: natureswarm/core/toy.py, examples/custom_task.py)

# 1. compare organizations on your task (model=None: model-free agents, no key)
compare(MyTask, {c.label(): (lambda c=c: c.build("gemini-2.5-flash-lite")) for c in
                 [SwarmConfig.natureswarm(), SwarmConfig.central(), SwarmConfig.board()]}, seeds=range(5))

# 2. let NatureSwarm choose its mechanisms on development seeds, then keep the choice
result = search(MyTask, dev_seeds=range(4), model="gemini-2.5-flash-lite", max_episodes=60)
result.best.save("my_task.natureswarm.json")
```

```bash
natureswarm compare grid-rescue --seeds 0-9                                      # a built-in task, no key
natureswarm adapt my_pkg.my_task:MyTask --model gemini-2.5-flash-lite \
    --propose-with gemini-2.5-flash --dev-seeds 0-3 --test-seeds 100-103 --out my_task.natureswarm.json
```

An agent under NatureSwarm decides only for itself, from what it sees and from a record that the task's mechanisms
build: finished work leaves its options (stigmergy), records pass between neighbours (flocks), second-hand reports
count once enough agents saw them first hand (honeybee scouts), tasks are taken up by response thresholds (social
insects), and a coordinator, if there is one, is followed only while it serves the agents promptly. The mechanisms
are chosen once for each task; while the team runs, every agent keeps deciding from what it currently knows. The
mechanisms of the paper's other designs (broadcast, bee recruitment, ant trails, the slime mould's network, flock
neighbours, wolf pairs, fish-school quorums, firefly flashes) run on any task too
(`SwarmConfig.paper_design("bee")`). See
[docs/use_in_your_project.md](docs/use_in_your_project.md) for the interface, the mechanisms, the search and its
cost, and [docs/architecture.md](docs/architecture.md) for how the library is organized.

On the small rescue task that ships with the library, with 32 drones run by Gemini 2.5 Flash-Lite (three seeds),
NatureSwarm rescued 91% to 100% of the people, the central coordinator 31% to 92%, solitary drones 47% to 74% and a
message board 24% to 31%, whose drones left most of the map unsearched
([docs/use_in_your_project.md](docs/use_in_your_project.md#a-run-with-a-language-model)).

## Core design

The paper compares a central coordinator with designs that each use one mechanism of an animal collective, with a
message board that every agent reads, and with NatureSwarm, which adopts such mechanisms by task and follows a
coordinator only while it serves the team promptly.

<p align="center">
  <img src="assets/overview.png" alt="Overview of the study: from natural collectives to coordination mechanisms, the three test beds, and NatureSwarm" width="88%">
</p>

**Three test beds** (`natureswarm missions`, [docs/environments.md](docs/environments.md))

| Test bed | Task | Size | Score |
|---|---|---|---|
| **NatureEnv** | 24 missions from field biology in four families: nest-site selection (bees), foraging and trails (ants), competition between colonies, migration (birds); plus eight harder held-out missions | teams of about ten agents | the mission's score, normalized to 0 to 100 |
| **RescueEnv** | drones search a burning area and rescue victims; one base with 8 drones, or districts of eight drones each; disruptions (false reports, radio loss, a silent base) and simulated time | 8 to 1,024 drones | victims rescued (%) |
| **PandemicEnv** | a variant 1.8 times as transmissible as the resident strain spreads along commuting links around Dallas; county health departments place testing teams and raise alerts for 90 days, built from public data | 16 to 1,024 counties | infections averted (%), of the variant and of all infections |

The text task of the Supplementary Information (agents on a ring answer who committed a theft) is also included.

**Designs** (`natureswarm designs`, [docs/designs.md](docs/designs.md))

| Design | Borrowed from | Whom an agent hears from, and who decides |
|---|---|---|
| central coordinator (`coordinator`) | central control | one agent reads every report and, in one reply, gives every idle agent its order |
| district and two-level coordinators | management | a coordinator per district, under a top coordinator or alone |
| consensus-based auction | multi-robot task allocation, no language model | each group of drones connected by radio pools its records and assigns its idle drones as such auctions converge, the nearest pair of drone and task first |
| message board (`board`) | shared message pools of LLM multi-agent systems | every agent posts what it is doing and what it sees, reads every post and decides for itself |
| bee, ant, flock, response threshold, and four more | honeybees, ants, birds, social insects, fish, wolves, slime moulds, fireflies | each design uses one mechanism of one collective |
| **NatureSwarm** (`natureswarm`) | several of the above, chosen by task | every agent decides for itself from a record the task's mechanisms build |

**NatureSwarm in each test bed**

| Test bed | Mechanisms, chosen on development worlds before testing |
|---|---|
| RescueEnv (default setting) | each drone keeps a record of the areas already searched (stigmergy) and of first-hand reports, and passes it only to neighbours in radio range (flocks); other drones' reports fade after 10 time steps; a drone waiting at a trapped victim calls a second drone (wolves). The network-wide setting passes records through the whole radio network |
| RescueEnv with a coordinator | the team follows a coordinator while it serves the drones promptly and decides alone once nine idle drones wait, half of a reply's orders cannot be used or the base is silent for six time steps (honeybee foragers that wait too long to unload) |
| PandemicEnv | counties call partners on first-hand findings, keep a map of where they have already tested, and raise general alerts by response thresholds paced by a shared budget |
| NatureEnv | first-hand evidence, quorum, rechecks, fading and pooled headings, per mission family |

## News and updates

- **[2026.11.30]** Release 2.1.0: every mechanism of the paper's designs in the general layer (`natureswarm.core`:
  broadcast, bee recruitment, ant trails, slime-mould network, flock neighbours, wolf partner calls, fish-school quorum
  moves, firefly messages) and `natureswarm prompts`, which prints the exact prompt each design sends
  ([docs/prompts.md](docs/prompts.md)).
- **[2026.11.30]** Release 2.0.0: NatureSwarm as a library for any task (`natureswarm.core`, `natureswarm compare`,
  `natureswarm adapt`), PandemicEnv and the hospital-transfer task, the message board, the district coordinators and
  the auction, the studies added since 1.0.0, the scripts that produced the paper's results and draw its figures
  (`paper/`), and a reproduction guide for the current version of the paper. See [CHANGELOG.md](CHANGELOG.md).
- **[2026.11.17]** Release 1.0.0, the submission release: NatureEnv, RescueEnv and the text task, all designs,
  experiments (a) to (k) with offline smoke runs, `natureswarm report`, GIF and MP4 export, and the episode viewer.
- Project page with the demo video and a hosted episode viewer: <https://natureswarm.com>. The link to the
  paper will be added to the badge above when the paper is public.

## Setup

### System requirements

| | Required | Tested with this release |
|---|---|---|
| Operating system | Linux, macOS or Windows | Ubuntu 24.04.5 LTS (x86-64) |
| Python | 3.10 or later; **3.12 or later for exact episodes** | 3.13.18, 3.12.3 (exact); 3.11.18, 3.10.20 (run) |
| NumPy | 1.26 or later | 2.5.5 |
| SciPy | 1.11 or later | 1.18.1 |
| requests | 2.31 or later | 2.34.2 |
| pytest (tests only) | 7.0 or later | 9.2.0 |
| Hardware | any desktop computer; no GPU | 4 cores, 15 GB of memory |
| Browser (viewer only) | a current browser; nothing is loaded from the network | Chromium |
| Optional, for GIF and MP4 export | Node.js with the `playwright` package, ffmpeg | Node.js 22, ffmpeg 6.1 |

Since Python 3.12 the built-in `sum` of floats is compensated. On Python 3.10 and 3.11 sums differ in their last
digits, and with them some scores and, through thresholds, some decisions: everything runs, but an episode is then
not bit for bit the paper's episode for the same seed, and the tests that compare with pinned episodes are skipped.

### Installation

```bash
git clone https://github.com/NatureSwarm/NatureSwarm.git
cd NatureSwarm
pip install -e ".[test]"
```

Typical install time: **about 10 seconds** in a fresh virtual environment with a warm package cache (measured for this
release); allow a minute on a first install. The editable install (`-e`) keeps the viewer folder next to the package,
which `natureswarm view` expects. A wheel (`python -m build`, then `pip install dist/natureswarm-1.0.0-py3-none-any.whl`)
installs in about 7 seconds and holds the package, its data and the settings of the experiments.

### API keys

No key is needed for the quick start, the smoke runs, the tests or the viewer. To run with a language model, copy
`.env.example` to `.env` and fill in the key of the back end you use, or export it:

| Model name | Back end | Key |
|---|---|---|
| `gemini-2.5-flash-lite` (no prefix) | Gemini API | `GEMINI_API_KEY` |
| `or/openai/gpt-oss-20b` (prefix `or/`) | OpenRouter | `OPENROUTER_API_KEY` |
| `vllm/qwen3-8b` (prefix `vllm/`) | any OpenAI-compatible server | `VLLM_BASE_URL`, `VLLM_API_KEY` if the server asks |

`.env` is ignored by git. Never put a key in a file of the repository.

## Quick start

One command, no key, about 2 seconds:

```bash
python examples/quickstart.py
```

Eight drones search a burning area while the base station is silent from time step 15 to 44. Expected output:

```
coordinator                   94.4% of victims rescued in  10 decisions
response-threshold drones     77.8% of victims rescued in  68 decisions
NatureSwarm, network-wide sharing         72.2% of victims rescued in  64 decisions
```

Agents are played here by **model-free policies**: programs that read the same prompt an agent of a language model
reads and return the same fields (`natureswarm/policies.py`). They exist so that the code can be tried and tested
without a model. Their scores are not results of the paper.

The same episode from the command line and from Python:

```bash
natureswarm run rescue --design natureswarm --mission rescue-basefail --seed 3
```

```python
from natureswarm import run_rescue
rec = run_rescue("natureswarm", mission="rescue-basefail", seed=3)
print(rec["label"], rec["score"], rec["llm"]["calls"])        # NatureSwarm, network-wide sharing 0.7222222222222222 64
```

With a language model (a key is needed; about US$0.01 and 30 seconds):

```bash
natureswarm run rescue --design natureswarm-neighbour --world simple --drones 8 --model gemini-2.5-flash-lite
```

An epidemic response in PandemicEnv, with the detection program of the paper's study P6 (no model, about 3 seconds):

```bash
natureswarm run pandemic --design detect --counties 16 --seed 400      # variant infections: 61,475, as stored
natureswarm run pandemic --design natureswarm --counties 64 --model gemini-2.5-flash-lite      # needs a key
```

The general layer on a built-in task (no key, a few seconds):

```bash
natureswarm compare grid-rescue --seeds 0-9
python examples/custom_task.py
```

More short scripts, each with its expected output, are in [`examples/`](examples/README.md).

## Check before you run

Each line checks one part of the installation. All of them run offline; times are for the machine above.

| Check | Command | Expected output | Time |
|---|---|---|---|
| the package | `natureswarm --version` | `natureswarm 2.1.0` | under 1 s |
| one episode | `python examples/quickstart.py` | the three lines above | 2 s |
| two designs, three seeds | `python examples/two_designs_one_mission.py` | bee design ahead of solitary agents on `nest-k12-rival` | under 1 s |
| an experiment end to end | `natureswarm experiment rescue-scaling --smoke` | `rescue-scaling: 10 episodes in results/rescue-scaling-smoke (0 failed)` and a table | 5 s |
| a result of the paper without a model | `natureswarm experiment span-law` | the law fitted for seven models; `12 of 14 larger teams inside the interval` | 1 s |
| the paper's stored summary | `natureswarm experiment natureenv-hard --paper` | `all eight` row: coordinator 73.4, NatureSwarm, network-wide sharing 70.0 | under 1 s |
| reading results | `natureswarm report results/rescue-scaling-smoke` | scores by design and the coordinator advantage | under 1 s |
| PandemicEnv against a stored episode | `natureswarm run pandemic --design detect --counties 16 --seed 400` | `variant infections: 61,475` | 3 s |
| the general layer | `natureswarm compare grid-rescue --seeds 0-9` | NatureSwarm, central coordinator, message board, solitary agents | 3 s |
| the viewer | `natureswarm view` | a browser page with 17 recorded episodes | 1 s |
| the test suite | `python -m pytest -q` | `2054 passed, 1273 deselected` | 9 min |

## Evaluation modes

`natureswarm run` runs one episode in any mode the paper evaluates. [docs/evaluation.md](docs/evaluation.md) has the
details; every command below was run for this release.

| Mode | Command |
|---|---|
| **Test bed:** RescueEnv | `natureswarm run rescue --design natureswarm --mission rescue-clustered` |
| NatureEnv | `natureswarm run natureenv --mission nest-k7-static --design bee` |
| text task | `natureswarm run text --design neighbour-exchange --agents 8` |
| **Design:** any design by its paper name | `natureswarm run rescue --design response-threshold --world simple --drones 16` |
| **NatureSwarm:** network-wide sharing | `natureswarm run rescue --design natureswarm --world simple --drones 32 --seed 600` |
| neighbour sharing, reports fade | `natureswarm run rescue --design natureswarm-neighbour-fade10 --world simple --drones 32 --seed 600` |
| adaptive | `natureswarm run rescue --design natureswarm-adaptive --world simple --drones 32 --seed 600` |
| one mechanism switched off | `natureswarm run rescue --design natureswarm-neighbour-fade10 --world simple --drones 32 --seed 600 --without searched-cells` |
| **Team size and world** | `natureswarm run rescue --design natureswarm --world complex --drones 64` |
| work that crosses districts | `natureswarm run rescue --design natureswarm-neighbour --world simple --drones 32 --coupling 0.5` |
| **Disruption:** silent base | `natureswarm run rescue --design natureswarm --mission rescue-basefail --seed 3` |
| radio loss, false reports | `--mission rescue-blackout`, `--mission rescue-misinfo` |
| lying scouts | `natureswarm run natureenv --mission nest-k7-liars --design bee` |
| hawks on the route | `natureswarm run natureenv --mission migrate-f30-hawks --design flock` |
| **Harder held-out mission** | `natureswarm run natureenv --mission migrate-f30-barrier --design coordinator --seed 20` |
| **Simulated real time** | `natureswarm run rescue --design natureswarm-neighbour-fade10 --realtime realistic --world clustered --drones 16` |
| **Language model** instead of the model-free policy | add `--model gemini-2.5-flash-lite` to any command |

The mechanisms that `--without` switches off (`natureswarm designs --modules`):

| `--without` | Mechanism | Borrowed from |
|---|---|---|
| `searched-cells` | the record of searched cells | part of the record every drone carries (communal roosts) |
| `status` | what other drones are doing | part of the record every drone carries |
| `empty-sites` | sites found empty | stop signals of honeybees; evaporating trails |
| `second-drone` | calls for a second drone | wolves need several hunters for large prey |
| `neighbour-relay` | relay between radio neighbours only | each starling tracks its six or seven nearest neighbours |
| `fading` | reports fade after 10 time steps | the trail pheromones of ants evaporate |

## Reading the scores

```
$ natureswarm run rescue --design natureswarm-neighbour --world simple --drones 8 --model gemini-2.5-flash-lite
NatureSwarm, neighbour sharing | simple world, 8 drones | model gemini-2.5-flash-lite | seed 0
victims rescued: 77.8%   (81 decisions, 26.08 s)
list price of the calls: US$0.0119
```

| Number | Meaning |
|---|---|
| victims rescued | RescueEnv: victims rescued by the last time step, as a percentage of all victims |
| normalized score, 0 to 100 | NatureEnv: the mission's score, the colony's share of the food, or the food collected divided by the best design's on the same habitat |
| coordinator advantage | the coordinator's score minus the best other design's, in points: the D(N) of the span-of-control law |
| decisions, orders per call | calls to the language model, and orders a central design gives per call (its span of control) |
| prompt tokens per call | how much one call reads; the coordinator's grows with the team |
| list-price cost | tokens of all calls at list prices |

An experiment writes one record per episode under `results/<experiment>/<model>/<cell>/<design>/s<seed>.json`, with
`episodes.csv` and `summary.csv`. One command turns a results directory into tables and a paired comparison of two
designs with an interval over seeds:

```
$ natureswarm experiment rescue-scaling --smoke --seeds 0-2
$ natureswarm report results/rescue-scaling-smoke --compare natureswarm-neighbour coordinator

Score (0 to 100), mean over seeds; last column: coordinator minus the best other design, in points
model / cell                     coordinator*  greedy-planner  natureswarm  natureswarm-neighbour  response-threshold  coordinator advantage
model-free policies / simple-8           81.5            98.1         79.6                   81.5               100.0                  -18.5
model-free policies / simple-16          46.3            98.1         73.1                   85.2                88.9                  -51.9

NatureSwarm, neighbour sharing minus coordinator: +19.4 points [+4.2, +43.1] (95% interval, 10,000 resamples of the 3 seeds)
```

(Model-free policies; `*` marks a design whose prompts were answered at random. These numbers check the code.)
[docs/reading_scores.md](docs/reading_scores.md) explains every printed number and every field of the result files.

## Watching a run

A run can write a **trace** (`--trace FILE`: the district worlds of RescueEnv with any design and model, and the
nest-site, trail and migration missions of NatureEnv), and the viewer plays it: play and pause, a slider, speeds,
the teams and their outcome, the events of the current frame, and two or three traces of the same world side by
side.

```bash
natureswarm view                                           # the 17 recorded episodes that ship with the repository
natureswarm run rescue --design coordinator           --world simple --drones 32 --seed 600 --trace coord.json
natureswarm run rescue --design natureswarm-neighbour --world simple --drones 32 --seed 600 --trace nsw.json
natureswarm view coord.json nsw.json                       # your two runs, side by side
natureswarm render coord.json nsw.json -o pair.gif --titles "coordinator|NatureSwarm, neighbour sharing"
```

<p align="center">
  <img src="assets/viewer_ui.png" alt="The episode viewer: the list of recorded episodes on the left, the player with two teams side by side, legend and controls" width="92%">
</p>
<p align="center"><sub>The viewer with the 128-drone comparison open: the list of recorded episodes, the player with its legend, and the text that says what the recording is.</sub></p>

<p align="center">
  <img src="assets/viewer_ui_ridge.png" alt="The episode viewer with three designs at a ridge, the outcome panel and the recording notes" width="70%">
</p>
<p align="center"><sub>A harder held-out mission with three designs side by side, the outcome of each team and how the episode was recorded.</sub></p>

The viewer is a static page (`viewer/`): no build step, nothing loaded from the network; the project page hosts a
copy at <https://natureswarm.com/viewer.html>. `natureswarm render`
exports a GIF, an MP4 or a PNG and is optional: it needs Node.js with the `playwright` package and ffmpeg, and says
what is missing. The pictures of this page were made with these commands:

```bash
natureswarm render viewer/traces/rescue_coordinator_128_llm.json viewer/traces/rescue_natureswarm_128_llm.json \
    -o assets/demo_rescue.gif --titles "coordinator|NatureSwarm, neighbour sharing" --width 640 --fps 8 --speed 2.5
natureswarm render viewer/traces/hard_migrate-f30-barrier_gemini-2.5-flash-lite_hierarchy_s20.json \
    viewer/traces/hard_migrate-f30-barrier_gemini-2.5-flash-lite_roost-v3_s20.json \
    viewer/traces/hard_migrate-f30-barrier_gemini-2.5-flash-lite_flock_s20.json \
    -o assets/demo_ridge.gif --titles "coordinator|NatureSwarm, network-wide sharing|flock design" --width 800 --fps 10 --speed 1.5
natureswarm record bees --seed 0 --agents 24 -o bees.json && natureswarm render bees.json -o assets/demo_bees.gif --width 640 --fps 10 --speed 1.5
natureswarm record ants --seed 0 --agents 24 -o ants.json && natureswarm render ants.json -o assets/demo_ants.gif --width 640 --fps 10 --speed 1.5
natureswarm view --no-browser --port 8770 &
node viewer/tools/capture_ui.js --url "http://127.0.0.1:8770/#rescue-128" --out assets/viewer_ui.png --at 0.75
node viewer/tools/capture_ui.js --url "http://127.0.0.1:8770/#hard-ridge" --out assets/viewer_ui_ridge.png --at 0.7 --size 1280x860 --scale 1 --clip full
```

[viewer/README.md](viewer/README.md) lists the recorded episodes and the rule by which each was chosen;
[docs/trace_schema.md](docs/trace_schema.md) describes the trace format.

## Reproducing the paper

[`REPRODUCE.md`](REPRODUCE.md) maps every figure, Results claim and Supplementary Note of version 84 of the paper to a
command, with the models and cost of the original study, and says how to redraw every figure from the stored results.
Two kinds of code serve it: eleven packaged experiments, each with a script in `scripts/`, a settings file in
`configs/` and a smoke mode that runs a small grid offline; and the studies' own runner, analysis and figure scripts
in [`paper/`](paper/README.md), for everything the packaged experiments do not cover (PandemicEnv, the message board,
the studies X-1 to X-5, the law's fifth test, the wider evolution).

```bash
natureswarm experiments                                   # the list
for e in a b c d e f g h i j k; do natureswarm experiment $e --smoke; done      # all eleven offline, about 80 s
natureswarm experiment rescue-scaling --plan              # the episodes of the paper's grid, without running them
```

| | Experiment | Paper item | Smoke run |
|---|---|---|---|
| a | `natureenv-grid` | Fig. 3a-c | 32 episodes, 2 s |
| b | `rescue-scaling` | Fig. 2f; Fig. 3d, 3e | 10 episodes, 5 s |
| c | `hub-failures` | Fig. 6a, 6b | 16 episodes, 4 s |
| d | `realtime` | Fig. 6c, 6d | 8 episodes, 6 s |
| e | `adaptive` | Supplementary Note 16 | 15 episodes, 7 s |
| f | `span-law` | Supplementary Note 11 | 16 s |
| g | `padding-planner` | Fig. 4b, 4c | 17 episodes, 13 s |
| h | `coupled-districts` | Supplementary Note 6 | 12 episodes, 10 s |
| i | `text-task` | Supplementary Note 6 | 20 episodes, 1 s |
| j | `team-evolution` | Fig. 5c,d | 12 s |
| k | `natureenv-hard` | Supplementary Note 17 | 28 episodes, 2 s |

<details>
<summary><b>(a) natureenv-grid</b>: NatureEnv: designs by mission family and model (Fig. 3a-c)</summary>

```bash
natureswarm experiment natureenv-grid --smoke      # offline: 32 episodes, 2 s
natureswarm experiment natureenv-grid --plan      # the default grid
natureswarm experiment natureenv-grid --set confirmation      # Fig. 3b
```

| | |
|---|---|
| Reproduces | Fig. 3a, Fig. 3b, Fig. 3c |
| Test bed | NatureEnv, the 24 missions |
| Designs | main set: coordinator, solitary, bee, ant, flock, broadcast; confirmation set: coordinator, natureswarm, shared-board, bee, solitary |
| Models | main set: Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, Gemma 3 12B, gpt-oss 20B, Qwen3 8B, Llama 3.1 8B Instruct, OLMo 2 7B Instruct, Mistral 7B Instruct v0.3; confirmation set: Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B, Gemma 3 12B |
| Team sizes and worlds | the 24 missions of NatureEnv; the confirmation set adds nest-k7-liars, trail-block-early |
| Seeds | 0-2; confirmation set: 3-5, and 0-2 for gpt-oss 20B and Gemma 3 12B |
| Episodes of the default grid | 3,456 (--set main); 1,560 (--set confirmation) |
| The paper's run | main set: 3,456 episodes (six designs, eight models, seeds 0 to 2); confirmation set: NatureSwarm with network-wide sharing, the message board, bee and solitary agents with four models |
| Settings, script | `configs/natureenv-grid.json`, `scripts/a_natureenv_grid.py` |

</details>

<details>
<summary><b>(b) rescue-scaling</b>: RescueEnv: teams of 8 to 128 and up to 1,024 drones (Fig. 2f; Fig. 3d, 3e)</summary>

```bash
natureswarm experiment rescue-scaling --smoke      # offline: 10 episodes, 5 s
natureswarm experiment rescue-scaling --plan      # the default grid
natureswarm experiment rescue-scaling --range large --frontier-budget      # Fig. 2f
```

| | |
|---|---|
| Reproduces | Fig. 3e, Fig. 3d, Fig. 2f |
| Test bed | RescueEnv, district worlds of 8 to 1,024 drones |
| Designs | 8 to 128 drones: coordinator, matched-coordinator, response-threshold, natureswarm, natureswarm-neighbour, bee, solitary, two-level-coordinator; 128 to 1,024 drones (--range large): coordinator, response-threshold, natureswarm-neighbour-fade10 |
| Models | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B; with --range large: Gemini 2.5 Flash-Lite for the drones and Gemini 4 Argon for the coordinator |
| Team sizes and worlds | 8, 16, 32, 64, 128 drones, and 128, 256, 512, 1,024 drones with --range large; simple and complex world |
| Seeds | 0-2 |
| Episodes of the default grid | 720; 72 with --range large |
| The paper's run | 8 to 128 drones: 960 episodes, US$48.84; 128 to 1,024 drones with Gemini 4 Argon as the coordinator: 110 episodes, US$246.06 |
| Settings, script | `configs/rescue-scaling.json`, `scripts/b_rescue_scaling.py` |

</details>

<details>
<summary><b>(c) hub-failures</b>: Silent base, radio loss, false reports, lying scouts, blocked trail (Fig. 6a, 6b)</summary>

```bash
natureswarm experiment hub-failures --smoke      # offline: 16 episodes, 4 s
natureswarm experiment hub-failures --plan      # the default grid
```

| | |
|---|---|
| Reproduces | Fig. 6a, Fig. 6b |
| Test bed | RescueEnv single-base missions and NatureEnv missions in which a hub can fail |
| Designs | coordinator, natureswarm |
| Models | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B, Gemma 3 12B |
| Team sizes and worlds | RescueEnv, 8 drones: rescue-basefail (silent base), rescue-blackout (radio loss), rescue-misinfo (false reports), rescue-clustered (reference (drones)); NatureEnv: nest-k7-liars (lying scouts), nest-k7-static (reference (scouts)), trail-block-early (blocked trail), trail-block (reference (trail)) |
| Seeds | RescueEnv 3-5; NatureEnv 3-5, and 0-2 for gpt-oss 20B and Gemma 3 12B |
| Episodes of the default grid | 192 |
| The paper's run | within the US$16.79 of NatureSwarm's development and confirmation; first robustness grids US$20.99 (RescueEnv) and US$13.08 (NatureEnv) |
| Settings, script | `configs/hub-failures.json`, `scripts/c_hub_failures.py` |

</details>

<details>
<summary><b>(d) realtime</b>: Simulated real time and slow, lossy links (Fig. 6c, 6d)</summary>

```bash
natureswarm experiment realtime --smoke      # offline: 8 episodes, 6 s
natureswarm experiment realtime --plan      # the default grid
natureswarm experiment realtime --study links      # Fig. 6c
```

| | |
|---|---|
| Reproduces | Fig. 6c, Fig. 6d |
| Test bed | RescueEnv in simulated time (model calls take time; mesh radio) |
| Designs | simulated time: coordinator, two-level-coordinator, response-threshold, natureswarm-neighbour-fade10; slow, lossy links (--study links): coordinator, two-level-coordinator, solitary, bee, ant, flock, broadcast, shared-board, natureswarm |
| Models | simulated time: Gemini 2.5 Flash-Lite for the drones, Gemini 4 Argon for the coordinator and the two-level coordinator; links: Gemini 2.5 and 3.1 Flash-Lite |
| Team sizes and worlds | simulated time: 16, 32, 64, 128, 256 drones, clustered and wildfire world, conditions realistic and ideal; links: rt-clustered-32, rt-clustered-64, rt-wildfire-32, rt-wildfire-64 |
| Seeds | simulated time 0-3; links 0-2 |
| Episodes of the default grid | 320; 432 with --study links |
| The paper's run | crossing study: 342 episodes, US$174.86; slow, lossy links: US$37.94 |
| Settings, script | `configs/realtime.json`, `scripts/d_realtime.py` |

</details>

<details>
<summary><b>(e) adaptive</b>: NatureSwarm with a coordinator (earlier setting) (Supplementary Note 16)</summary>

```bash
natureswarm experiment adaptive --smoke      # offline: 15 episodes, 7 s
natureswarm experiment adaptive --plan      # the default grid
natureswarm experiment adaptive --part missions      # Supplementary Note 16
```

| | |
|---|---|
| Reproduces | Supplementary Note 16 |
| Test bed | RescueEnv, district worlds and four single-base missions |
| Designs | coordinator, natureswarm-adaptive, natureswarm, natureswarm-neighbour-fade10, response-threshold |
| Models | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite |
| Team sizes and worlds | districts: 8, 16, 32, 64, 128 drones, simple and complex world; missions with 8 drones: rescue-clustered, rescue-misinfo, rescue-basefail, rescue-blackout |
| Seeds | districts 600-602; missions 600-605 |
| Episodes of the default grid | 540 (300 in districts, 240 in missions) |
| The paper's run | 498 episodes, US$14.82 (Gemini 2.5 Flash-Lite); replication 186 episodes, list price US$17.22 |
| Settings, script | `configs/adaptive.json`, `scripts/e_adaptive.py` |

</details>

<details>
<summary><b>(f) span-law</b>: Span-of-control law: fit on small teams, predict larger ones (Supplementary Note 11)</summary>

```bash
natureswarm experiment span-law --smoke      # offline: 16 s
natureswarm experiment span-law      # fits the paper's points; no model call
natureswarm experiment span-law --runs results/rescue-scaling      # the law on your own episodes
```

| | |
|---|---|
| Reproduces | Supplementary Note 11 |
| Test bed | no episode is run: the law is fitted to stored D(N) points, or to the episodes of rescue-scaling |
| Designs | the coordinator against the best decentralized design per cell (bee, natureswarm, response-threshold) |
| Models | the stored D(N) points of the seven models of Supplementary Note 11; with --runs DIR, the models of your own rescue-scaling run |
| Team sizes and worlds | fitted on 8, 16 and 32 drones; predicts 64 drones and more |
| Seeds | none: no episode is run |
| Episodes of the default grid | none |
| The paper's run | fits: no call. Out-of-sample tests: 36 episodes, US$9.00, and 96 episodes, US$3.66 |
| Settings, script | `configs/span-law.json`, `scripts/f_span_law.py` |

</details>

<details>
<summary><b>(g) padding-planner</b>: Prompt padding and stronger central designs (Fig. 4b, 4c)</summary>

```bash
natureswarm experiment padding-planner --smoke      # offline: 17 episodes, 13 s
natureswarm experiment padding-planner --plan      # the default grid
natureswarm experiment padding-planner --part planner      # Fig. 4c
```

| | |
|---|---|
| Reproduces | Fig. 4b, Fig. 4c |
| Test bed | RescueEnv, district worlds |
| Designs | padding: the coordinator with prompts padded to their length at 32, 64 and 128 drones (neutral and foreign text); stronger central designs: coordinator, state-table-coordinator, per-district-coordinator, planner-tool-coordinator, two-level-coordinator, greedy-planner, response-threshold |
| Models | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B |
| Team sizes and worlds | padding: 8 drones; stronger central designs: 8, 16, 32, 64, 128 drones; simple and complex world |
| Seeds | 0-2 |
| Episodes of the default grid | 696 (126 padding, 570 stronger central designs) |
| The paper's run | padded prompts: 120 episodes, US$9.35; stronger central designs: 188 episodes, US$29.79, and the planner tool: 90 episodes, US$1.11 |
| Settings, script | `configs/padding-planner.json`, `scripts/g_padding_planner.py` |

</details>

<details>
<summary><b>(h) coupled-districts</b>: Coupled districts (Supplementary Note 6)</summary>

```bash
natureswarm experiment coupled-districts --smoke      # offline: 12 episodes, 10 s
natureswarm experiment coupled-districts --plan      # the default grid
```

| | |
|---|---|
| Reproduces | Supplementary Note 6 |
| Test bed | RescueEnv, district worlds with victims moved into hotspot districts |
| Designs | coordinator, state-table-coordinator, planner-tool-coordinator, response-threshold, natureswarm-neighbour, natureswarm, natureswarm-adaptive, greedy-planner, district-planner |
| Models | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B; the two planners use no model |
| Team sizes and worlds | 32 and 64 drones; simple and complex world; coupling 0, 0.25, 0.5, 0.75 |
| Seeds | 0-2 |
| Episodes of the default grid | 1,104 |
| The paper's run | 546 episodes, US$40.13; planner tool 54 episodes, US$0.74 |
| Settings, script | `configs/coupled-districts.json`, `scripts/h_coupled_districts.py` |

</details>

<details>
<summary><b>(i) text-task</b>: Text task on a ring of agents (Supplementary Note 6)</summary>

```bash
natureswarm experiment text-task --smoke      # offline: 20 episodes, 1 s
natureswarm experiment text-task --plan      # the default grid
natureswarm experiment text-task --clean      # the replication without generator cues
```

| | |
|---|---|
| Reproduces | Supplementary Note 6 |
| Test bed | text task: theft cases on a ring of 4 to 64 agents |
| Designs | coordinator, shared-board, neighbour-exchange, evidence-threshold, solitary; --clean adds per-case-coordinator |
| Models | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B |
| Team sizes and worlds | 4, 8, 16, 32, 64 agents on a ring |
| Seeds | task instances 0-5, every team of an instance |
| Episodes of the default grid | 2,790; 3,348 with --clean |
| The paper's run | 3,082 episodes, US$14.90; replication without generator cues (--clean): 3,456 episodes, US$13.25 |
| Settings, script | `configs/text-task.json`, `scripts/i_text_task.py` |

</details>

<details>
<summary><b>(j) team-evolution</b>: Whole-team evolution (Fig. 5c,d)</summary>

```bash
natureswarm experiment team-evolution --smoke      # offline: 12 s
natureswarm experiment team-evolution --plan      # the default grid
natureswarm experiment team-evolution --heldout      # winners on held-out seeds
```

| | |
|---|---|
| Reproduces | Fig. 5c,d |
| Test bed | RescueEnv: 8 drones, 64 drones, and 8 drones with a silent base |
| Designs | whole-team genomes: central or self-organized control, levels, channel and the switches of each mechanism |
| Models | Gemini 2.5 Flash-Lite |
| Team sizes and worlds | three regimes: 8 drones, 64 drones, 8 drones with a silent base; 2 lines of 10 genomes for 5 generations |
| Seeds | training seeds drawn per generation (5; 1 with 64 drones); held-out seeds 200-209 (200-204 with 64 drones) |
| Episodes of the default grid | at most 500, 100 and 500 per regime (identical designs share episodes) |
| The paper's run | 1,398 episodes, US$28.07 |
| Settings, script | `configs/team-evolution.json`, `scripts/j_team_evolution.py` |

</details>

<details>
<summary><b>(k) natureenv-hard</b>: NatureEnv: eight harder held-out missions (Supplementary Note 17)</summary>

```bash
natureswarm experiment natureenv-hard --smoke      # offline: 28 episodes, 2 s
natureswarm experiment natureenv-hard --plan      # the default grid
natureswarm experiment natureenv-hard --paper      # the stored summary of the paper's run
```

| | |
|---|---|
| Reproduces | Supplementary Note 17 |
| Test bed | NatureEnv, eight harder held-out missions |
| Designs | coordinator, natureswarm, solitary, bee, ant, flock, broadcast |
| Models | Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B, Gemma 3 12B |
| Team sizes and worlds | the eight harder missions: nest-k12-rival, nest-k12-glimpse, trail-maze, forage-risk, compete-flux-vs-hierarchy, compete-flux-vs-broadcast, migrate-f30-barrier, migrate-f30-crosswind |
| Seeds | 20-22 |
| Episodes of the default grid | 672 |
| The paper's run | 672 episodes (seven designs, four models, seeds 20 to 22), US$3.76 at list prices |
| Settings, script | `configs/natureenv-hard.json`, `scripts/k_natureenv_hard.py` |

</details>

Options shared by every experiment: `--smoke`, `--models`, `--seeds`, `--out`, `--plan`, `--max-spend` (a cap in US$
on uncached calls), `--parallel`, `--quiet`. Every call is cached on disk, an existing episode file is never rerun,
and an interrupted run resumes. A language model samples its replies and providers change their models: a rerun of a
paper cell is a new sample from the same design, world and seed (`REPRODUCE.md`, "What to expect from a rerun").

## Customization

Three steps each; [docs/customization.md](docs/customization.md) has the code, and `tests/test_customization.py`
runs every recipe.

| To add | Step 1 | Step 2 | Step 3 |
|---|---|---|---|
| **a design** | register its switches as an `Org` (`natureenv/common.py`) and a `RescueOrg` (`rescueenv/orgs.py`) | add a `Design(...)` with its paper name to `DESIGNS` (`natureswarm/designs.py`) | `natureswarm run natureenv --mission migrate-f30-hawks --design <name>` |
| **a mission** | add a `RescueConfig` (`rescueenv/missions.py`) or a `(family, config)` entry (`natureenv/missions.py`) | set what differs: silence of the base, radio range, false reports, cavities, drift | `natureswarm run rescue --mission <name> --design natureswarm` |
| **a model back end** | point `VLLM_BASE_URL` at any OpenAI-compatible server | name the model `vllm/<served name>`; add its price to `PRICES_PER_M` (`llm.py`) | add `--model vllm/<served name>` to any command |

## Results at a glance

From the paper's abstract; the figures and their intervals are in the paper.

| | |
|---|---|
| **1,024** | agents in the largest teams, in three test beds: collective decisions of animal groups, a drone rescue and an epidemic response |
| **41% and 79%** | of victims saved with 128 drones in a wildfire rescue: coordinators run by smaller language models, and drones that took tasks by response thresholds, a model of how social insects divide labour |
| **six of seven** | models whose decline a span-of-control law, fitted on small teams, predicted |
| **under a third** | of the price per episode of a frontier model's coordinator, for NatureSwarm run by a smaller model that came close to it with 1,024 drones |
| **9.9 to 46.9 points** | more victims rescued by NatureSwarm than by each of the strongest central designs tested, when radio range was cut or the base fell silent |

Control experiments traced the decline to assigning every drone among the whole team's tasks in one reply. Once the
world kept moving during model calls, NatureSwarm outperformed even the frontier model's coordinator in teams of 32
and 64 drones. In the epidemic response, NatureSwarm's counties averted more of a new variant's infections and of all
infections than state coordinators run by the same models. When organizations evolved, smaller models' populations
dropped the coordinator, and the frontier model's, with 16 drones, kept it.

## Repository layout

```
natureswarm/             the Python package
  core/                  NatureSwarm for any task: Task interface, records, mechanisms, organizations, search
  designs.py             every design of the paper under its paper name; one builder per test bed
  api.py                 run_rescue, run_natureenv, run_text, run_rescue_realtime: one episode, one record
  engine.py              decision engines with the paper's settings (language model or model-free)
  policies.py            model-free policies for offline runs
  llm.py                 language-model client: Gemini API, OpenRouter, OpenAI-compatible servers; cache and costs
  law.py                 the span-of-control law: fit, prediction, intervals, breakpoints
  report.py              tables and paired comparisons from a results directory
  natureenv/             NatureEnv: 24 missions and eight harder held-out missions
  rescueenv/             RescueEnv: single base, districts, coupled districts, simulated time, message board,
                         district coordinators, auction, NatureSwarm with a coordinator, evolution
  pandemicenv/           PandemicEnv: county metapopulation model, testing task, designs, the P6 runner
  surgeenv/              the hospital-transfer task of the Supplementary Information
  textenv/               the text task
  experiments/           experiments (a) to (k), each with a smoke mode
  viz/                   trace recorder, trace schema, packing, GIF and MP4 export
  cli.py                 the natureswarm command
  prompts.py             natureswarm prompts: the exact prompts of any design, built by the code the runs use
  data/                  D(N) points of the span law, padding text, harder-mission summary, PandemicEnv data
paper/                   the scripts that produced the paper's results: runners, analyses, figure scripts
configs/                 one settings file per experiment: paper item, designs, models, team sizes, worlds, seeds
scripts/                 one launcher per experiment (python scripts/b_rescue_scaling.py --smoke)
examples/                short runnable scripts with their expected output
viewer/                  the episode viewer (static page), recorded episodes, render and screenshot tools
docs/                    using NatureSwarm in your project, architecture, evaluation, scores, customization, names,
                         where the prompts are built (docs/prompts.md; docs/README.md lists every page)
tests/                   the test suite (offline)
assets/                  pictures of this page
REPRODUCE.md             figure-by-figure reproduction guide for the current version of the paper
CHANGELOG.md, CITATION.cff, LICENSE, .env.example
```

The environments keep the code names under which the studies ran (`hierarchy` for the coordinator, `roost` and
`mosaic` for NatureSwarm, `tick` for a time step), because prompts, random streams and stored results depend on that
code. `natureswarm.designs` translates, and [docs/name_mapping.md](docs/name_mapping.md) has the full table.

## Tests

```bash
python -m pytest -q                           # the default suite: 2,054 tests, about 9 minutes
python -m pytest -q -m "slow or not slow"     # everything, including the large grids of pinned episodes
uv tool run flake8 natureswarm scripts examples tests      # or: flake8, after pip install -e ".[dev]"
```

The tests run offline. `tests/test_golden.py` replays 660 episodes whose results were pinned with the code that
produced the paper's results (161 of them in the default suite), `tests/test_natureenv_hard.py` 144 episodes of the
harder missions, and `tests/test_modules.py` the variants of NatureSwarm with modules removed. The language-model
client is tested with a fake transport. `.github/workflows/tests.yml` runs the suite on Python 3.12 and 3.13.

## Data availability

The episode records, decision logs and analysis outputs behind the paper's figures (about 3 GB, and a 12 GB call
cache for exact replays) are not in this repository. They will be deposited in a public archive on publication; no
DOI has been assigned yet. [`paper/data_manifest.tsv`](paper/data_manifest.tsv) lists the files each figure script
reads. This repository ships what its code needs: the processed public data of PandemicEnv (about 2.4 MB: county
populations, commuting flows, case reports and wastewater sites, with their sources and licences in
`natureswarm/data/pandemic/README.md`) and its stored calibration, the D(N) points of the span law, the padding text
(the opening chapters of *Pride and Prejudice*, public domain) with the measured prompt lengths, the summary of the
harder missions, and the recorded episodes of the viewer.

## Team

| Role | Name | Affiliation |
|---|---|---|
| Team lead | [Kunlun Zhu](https://kunlun-zhu.github.io/) | University of Illinois Urbana-Champaign |
| Core contributors | [Hongyi Du](https://www.hongyidu.ai/) | University of Illinois Urbana-Champaign |
| | [Junyu Lu](https://www.linkedin.com/in/csjimmylu/) | University of Illinois Urbana-Champaign |
| Contributors | [Zhenhailong Wang](https://mikewangwzhl.github.io/) | University of Illinois Urbana-Champaign |
| | [Cheng Qian](https://qiancheng0.github.io/) | University of Illinois Urbana-Champaign |
| | [Zhongzhu Zhou](https://www.zhongzhuzhou.org/) | The University of Sydney |
| | Malavika Venu | University of Illinois Urbana-Champaign |
| | [Xiangru Tang](https://scholar.google.com/citations?user=gGcRkpYAAAAJ) | Google |
| | Xiaomin Li | MatrAIx; Harvard University |
| Advisory committee | [Pan Lu](https://lupantech.github.io/) | Stanford University |
| | [Shang Zhu](https://shang-zhu.github.io/) | Together AI |
| | [Jiaxuan You](https://cs.stanford.edu/~jiaxuan/) | University of Illinois Urbana-Champaign |
| | [James Zou](https://www.james-zou.com/) | Stanford University |
| | [Heng Ji](https://blender.cs.illinois.edu/hengji.html) | University of Illinois Urbana-Champaign |
| | [Gene Robinson](https://sib.illinois.edu/directory/profile/generobi) | University of Illinois Urbana-Champaign |

Correspondence: Heng Ji (<hengji@illinois.edu>) and Gene Robinson (<generobi@illinois.edu>). Questions about
the code are welcome as issues on this repository.

## Acknowledgements

We thank Together AI for its academic grant sponsorship.
<!-- Further acknowledgements and funding: to be added by the authors, as in the paper. -->

## Citation

If you use this code, please cite the paper. A DOI will be added on publication; `CITATION.cff` has the same entry.

```bibtex
@unpublished{zhu2026natureswarm,
  author = {Zhu, Kunlun and Du, Hongyi and Lu, Junyu and Wang, Zhenhailong and Qian, Cheng and Zhou, Zhongzhu and Venu, Malavika and Tang, Xiangru and Li, Xiaomin and Lu, Pan and Zhu, Shang and You, Jiaxuan and Zou, James and Ji, Heng and Robinson, Gene},
  title  = {Nature-inspired coordination helps multi-agent language-model systems where central control reaches its limits},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```

## License

MIT. See [`LICENSE`](LICENSE).
