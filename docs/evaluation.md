# Evaluation modes

Everything the paper evaluates can be reached from one command, `natureswarm run`, which runs one episode and prints
its score. This page lists the modes, one command each. Every command below was run for this release; they run
without a key, because the default model is `classic`: agents are then played by model-free policies
(`natureswarm/policies.py`) that read the same prompts an agent of a language model reads. Add
`--model gemini-2.5-flash-lite` (or any model of `docs/models_and_settings.md`) to run the same episode with a
language model.

The same modes are open from Python (`run_rescue`, `run_natureenv`, `run_text`, `run_rescue_realtime` in
`natureswarm/api.py`) and, as grids over designs, models and seeds, from the experiments
(`natureswarm experiments`, [`REPRODUCE.md`](../REPRODUCE.md)).

## 1. The three test beds

| Test bed | What an episode is | Command | Score |
|---|---|---|---|
| **RescueEnv** | drones search a burning area for victims; 8 drones around one base, or districts of eight drones up to 1,024 | `natureswarm run rescue --design natureswarm --mission rescue-clustered` | victims rescued (%) |
| **NatureEnv** | 24 missions in four families taken from field biology: nest-site selection (bees), foraging and trails (ants), competition between two colonies, migration (birds) | `natureswarm run natureenv --mission nest-k7-static --design bee` | the mission's score (see [reading_scores.md](reading_scores.md)) |
| **Text task** | 4 to 64 agents on a ring, each holding documents of theft cases; the team answers who did it | `natureswarm run text --design neighbour-exchange --agents 8` | cases answered correctly (%) |

`natureswarm missions` prints every mission, world and team size. [`environments.md`](environments.md) describes
what each test bed simulates.

## 2. Designs

`natureswarm designs` prints every design under its paper name, its natural source, whom an agent hears from and who
decides, and the test beds it runs in. `--design` takes the paper name.

| Group | Designs (`--design`) |
|---|---|
| Baselines | `coordinator`, `solitary`, `broadcast`, `shared-board` |
| One mechanism from one collective | `bee`, `ant`, `flock`, `response-threshold`, `wolf`, `school`, `slime`, `firefly` |
| NatureSwarm | `natureswarm` (team-wide), `natureswarm-neighbour`, `natureswarm-neighbour-fade10`, `natureswarm-adaptive` |
| Stronger central designs | `two-level-coordinator`, `state-table-coordinator`, `per-district-coordinator`, `planner-tool-coordinator`, `matched-coordinator`, `greedy-planner` (no model) |

```bash
natureswarm run rescue --design coordinator        --world simple --drones 16
natureswarm run rescue --design response-threshold --world simple --drones 16
```

A design that does not exist in a test bed is refused with the list of designs that do.

## 3. NatureSwarm in its three forms

| Form | What differs | Command |
|---|---|---|
| **NatureSwarm, network-wide sharing** | every drone's record merges with those of all drones connected by radio, directly or through others | `natureswarm run rescue --design natureswarm --world simple --drones 32 --seed 600` |
| **NatureSwarm, neighbour sharing** | records pass only between drones in radio range, one hop per time step; `-fade10` adds fading: another drone's report stops being offered after 10 time steps | `natureswarm run rescue --design natureswarm-neighbour-fade10 --world simple --drones 32 --seed 600` |
| **NatureSwarm with a coordinator** (an earlier setting) | starts under the coordinator and hands over to NatureSwarm when 9 or more idle drones await orders, when half the orders cannot be read, or, drone by drone, after 6 time steps without a message from the base | `natureswarm run rescue --design natureswarm-adaptive --world simple --drones 32 --seed 600` |

In NatureEnv the design is `natureswarm` (team-wide):
`natureswarm run natureenv --mission nest-k7-liars --design natureswarm`.

## 4. NatureSwarm with single mechanisms switched off

`--without` removes modules from NatureSwarm in RescueEnv. `natureswarm designs --modules` prints this table.

| `--without` | Module | What it borrows from nature | Without it |
|---|---|---|---|
| `searched-cells` | the record of searched cells | part of the record that every drone carries (communal roosts as information centres) | drones cannot tell which cells are unseen |
| `status` | what other drones are doing | part of the record that every drone carries | a drone cannot see how many others head to a site |
| `empty-sites` | sites found empty | stop signals of honeybees and evaporating trails: a newer report replaces an older one | a drone that finds a site empty no longer stops the recruitment of others to it |
| `second-drone` | calls for a second drone | wolves need several hunters for large prey | a drone waiting at a trapped victim no longer calls a second drone |
| `neighbour-relay` | neighbour sharing | each starling tracks its six or seven nearest neighbours | records merge across the whole radio network again |
| `fading` | fading | the trail pheromones of ants evaporate | another drone's report is offered for as long as the mission lasts |

```bash
natureswarm run rescue --design natureswarm-neighbour-fade10 --world simple --drones 32 --seed 600 --without searched-cells
natureswarm run rescue --design natureswarm --mission rescue-blackout --seed 3 --without second-drone
```

The paper's study (Supplementary Note 8) removed one module at a time from `natureswarm-neighbour-fade10` with 128
drones in both district worlds (seeds 4500 to 4503) and from `natureswarm` in the eight-drone missions
`rescue-blackout` and `rescue-basefail` (seeds 4500 to 4509), with Gemini 2.5 Flash-Lite and gpt-oss 20B. From Python,
`natureswarm.designs.without(design, modules)` returns the code name of the variant, which `run_rescue` accepts as a
design. `tests/test_modules.py` pins these variants against the constructors of the study.

## 5. Team size and worlds

District worlds hold districts of eight drones, each with its own base station: 8, 16, 32, 64, 128, 256, 512 or
1,024 drones. Two worlds: `simple` (three clusters and six single victims per district, a quarter trapped, one slow
fire) and `complex` (two ignitions, fast spread, half of the victims trapped, a late group of victims).

```bash
natureswarm run rescue --design natureswarm --world complex --drones 64
natureswarm run rescue --design natureswarm-neighbour --world simple --drones 32 --coupling 0.5   # work crosses districts
```

`--coupling 0.25`, `0.5` or `0.75` (32 or 64 drones) moves that share of each district's victims into a hotspot
district. NatureEnv and the text task take `--agents`.

## 6. Disruptions

| Disruption | Where | Command |
|---|---|---|
| silent base (time steps 15 to 44) | RescueEnv, 8 drones | `natureswarm run rescue --design natureswarm --mission rescue-basefail --seed 3` |
| radio loss | RescueEnv, 8 drones | `natureswarm run rescue --design natureswarm --mission rescue-blackout --seed 3` |
| false reports | RescueEnv, 8 drones | `natureswarm run rescue --design natureswarm --mission rescue-misinfo --seed 3` |
| lying scouts | NatureEnv, nest-site selection | `natureswarm run natureenv --mission nest-k7-liars --design bee` |
| hawks on the route | NatureEnv, migration | `natureswarm run natureenv --mission migrate-f30-hawks --design flock` |
| a trail blocked early | NatureEnv, trails | `natureswarm run natureenv --mission trail-block-early --design ant` |

## 7. The harder held-out missions

Eight missions, two per family, each derived from a mission of the main study and harder along one axis
(Supplementary Note 17): `nest-k12-rival`, `nest-k12-glimpse`, `trail-maze`, `forage-risk`,
`compete-flux-vs-hierarchy`, `compete-flux-vs-broadcast`, `migrate-f30-barrier`, `migrate-f30-crosswind`.

```bash
natureswarm run natureenv --mission migrate-f30-barrier --design coordinator --seed 20
natureswarm experiment natureenv-hard --paper      # the stored summary of the paper's run: 672 episodes
```

## 8. Simulated real time

With `--realtime`, a model call takes simulated time (the measured speed of each model, `natureswarm/engine.py`) and
drones talk over a mesh radio; a drone waits while its call is in flight. `realistic` applies both, `ideal` is the
turn-based control, `latency` applies call time alone. Worlds are `clustered` and `wildfire`, with 16 to 256 drones.

```bash
natureswarm run rescue --design natureswarm-neighbour-fade10 --realtime realistic --world clustered --drones 16
natureswarm run rescue --design coordinator --realtime ideal --world clustered --drones 16
```

## 9. Model-free policy or language model

```bash
natureswarm run rescue --design natureswarm-neighbour --world simple --drones 8                                # model-free
natureswarm run rescue --design natureswarm-neighbour --world simple --drones 8 --model gemini-2.5-flash-lite  # a model
```

The second command was run for this release with a key: 81 decisions, US$0.012 at list prices, 26 s. Keys are read
from the environment or from `.env` (`.env.example`); model names select the back end by their prefix
([`models_and_settings.md`](models_and_settings.md)). A model-free run prints which policy answered how many prompts;
where no policy reads a design's prompts (the coordinator in district worlds, NatureSwarm in NatureEnv) a valid
option is drawn at random and the output says so. Scores of model-free runs check the code and are not results of the
paper.

## 10. Watching a run

Add `--trace FILE` to write the episode as a trace, then open it or export it:

```bash
natureswarm run rescue --design natureswarm-neighbour --world simple --drones 32 --seed 600 --trace nsw.json
natureswarm run rescue --design coordinator           --world simple --drones 32 --seed 600 --trace coord.json
natureswarm view coord.json nsw.json                                  # both in the viewer, side by side
natureswarm render coord.json nsw.json -o pair.gif --titles "coordinator|NatureSwarm, neighbour sharing"
```

Traces are written for the district worlds of RescueEnv (any design, model-free or with a language model) and for the
nest-site, trail and migration missions of NatureEnv (the first designs). `natureswarm record` writes the same traces
without printing a score. `natureswarm render` exports a GIF, an MP4 or a PNG still and needs Node.js with the
`playwright` package and ffmpeg; it names what is missing. [`../viewer/README.md`](../viewer/README.md) describes the
viewer.

## 11. From one episode to a table

```bash
natureswarm experiment rescue-scaling --smoke --seeds 0-2            # 30 model-free episodes, about 15 s
natureswarm report results/rescue-scaling-smoke --compare natureswarm-neighbour coordinator
```

[`reading_scores.md`](reading_scores.md) explains every number these commands print and every field of the files
they write.
