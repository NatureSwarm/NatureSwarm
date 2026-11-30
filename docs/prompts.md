# Prompts

Every prompt in this package is built in code, from the state of the episode at the moment an agent decides. There
are no prompt files and no templates on disk: the test bed's mission class writes the system text (the world, the
team's goal and the design's instruction), the observation (what the agent sees, what its design's channel tells
it, its options) and the reply format, and in the general layer the organization assembles the prompt from your
task's `describe`, `observe` and `options` and the mechanisms' notes and marks.

`natureswarm prompts` prints the exact text for a design, a test bed, a team size and a seed. It runs the same code
as `natureswarm run` and `natureswarm compare`, and it calls no model and needs no key.

## Printing the prompts

```bash
natureswarm prompts --list                                               # test beds, designs, missions
natureswarm prompts --env rescue --design coordinator --drones 8 --seed 0
natureswarm prompts --env rescue --design natureswarm-neighbour-fade10 --world complex --drones 64 --tick 5
natureswarm prompts --env nature --design bee --mission forage-patchy
natureswarm prompts --env pandemic --design coordinator
natureswarm prompts --env text --design evidence-threshold --tick 1
natureswarm prompts --env core-grid --design bee --tick 3 --all
```

| Option | Meaning |
|---|---|
| `--env` | `rescue` (RescueEnv), `nature` (NatureEnv), `pandemic` (PandemicEnv), `text` (the text task), `core-grid` and `core-tickets` (the general layer on `GridRescue` and `TicketTriage`) |
| `--design` | a design by its paper name (`natureswarm designs`); default `natureswarm`, and `neighbour-exchange` in the text task. In the general layer: `natureswarm`, `central`, `board`, `solitary`, one of the paper's single-mechanism designs (`bee`, `ant`, `slime`, `flock`, `wolf`, `school`, `firefly`, `broadcast`, `response-threshold`) or a saved configuration (JSON file) |
| `--drones`, `--agents` | the team size: drones, scouts, counties (PandemicEnv, default 16) or investigators; default the test bed's own |
| `--seed` | the episode seed (PandemicEnv: 0 means 400, the first seed of its study) |
| `--mission`, `--world` | RescueEnv: a single-base mission (default `rescue-clustered`) or a district world (`simple`, `complex`, with `--drones`); NatureEnv: a mission (default `nest-k7-static`) |
| `--instance` | the text task's instance |
| `--tick` | show the first decisions at or after this time step (default 0); in the text task a time step is a round of reading, in PandemicEnv a day |
| `--all` | print every prompt of that time step, not only the first agent's and the first coordinator's |
| `--list` | list the test beds and their designs |

How it works: the command builds the episode with the builders of `natureswarm/designs.py` (or `SwarmConfig.build`
in the general layer) and plays it with the policy without a model until the time step asked for. At that time
step it keeps the prompts the mission hands to its decision engine, prints the first agent's and the first
coordinator's, and ends the episode. In PandemicEnv the days before are played by a stand-in model whose empty
replies leave every team and alert as they are. The header names the function that built the prompts and the
methods of the mission class that write pieces of them. A model would receive the system text as its system message
and the prompt as its user message, unchanged.

From Python, `natureswarm.prompts.capture` returns the same prompts as data:

```python
from natureswarm.prompts import capture
c = capture("rescue", "coordinator", seed=0, n=8)
print(c.where)                                 # the function that built them
print(c.prompts[0].system, c.prompts[0].user)
```

The paper's test beds keep the words of the research code in their prompts: a time step is a `tick`, and the
designs' code names (`hierarchy`, `roost`, `mosaic`) appear in file and class names ([name_mapping.md](name_mapping.md)).

## Where each test bed builds its prompts

Paths are under `natureswarm/`.

### RescueEnv

| Designs | System text | Prompt at a decision |
|---|---|---|
| the first designs on the single-base missions: solitary, broadcast, bee, ant, flock, response-threshold (first build), wolf, school, slime, firefly, the message board | `rescueenv/mission.py`: `RescueMission.system`, with the design's instruction from `rescueenv/orgs.py` (`GUIDE`; knock-outs `KNOCKOUT_GUIDE`, variants `VARIANT_GUIDE`; chosen by `guide`) | `RescueMission.decide`; the options and the channel's text from `RescueMission.options` (`bee_text`, `threshold_text`, `wolf_text`, `board_text`); the reply format `FORMAT_RULES` in `natureenv/common.py` |
| coordinator | `RescueMission.coord_system` | `RescueMission.coordinate` |
| corrected designs: response-threshold drones (`threshold2-v2`), `ant2-v1`, `slime2-v1` | `rescueenv/fixes.py`: `FixRescue.system` and `guide` | `FixRescue.decide` and `FixRescue.options`, then `RescueMission.decide` |
| NatureSwarm, network-wide sharing (`roost-v1`) | `rescueenv/roost.py`: `RoostRescue.system` | `RescueMission.decide`, with the record in `RoostRescue.options` |
| NatureSwarm, neighbour sharing (with or without fading), and its variants with modules removed | `rescueenv/evo_regimes.py`: `_Mosaic.system` | `RescueMission.decide`, with `_Mosaic.options` |
| NatureSwarm with a coordinator (`mosaic-adapt-v1`) | as the coordinator while it leads, then as NatureSwarm | `rescueenv/router.py` (`RouterRescue.coordinate`) and `rescueenv/router_obs.py`, set up by `rescueenv/mosaic_adapt.py` |
| two-level coordinator, single base | `RescueMission.coord_system` | `rescueenv/realtime.py`: `_Real.coord_h2` |
| district worlds (8 to 1,024 drones) | `rescueenv/span.py`: `_SpanText.system` and `_SpanText.coord_system`, which reword the texts above for districts (`span_text`) | the classes above, cloned per world (`span.classes`); the coordinator `_SpanMission.coordinate`; two levels `_SpanReal._coord_h2`; three levels `rescueenv/frontier_span.py`: `_Span3._coord_h2` |
| coordinator variants in the district worlds | `rescueenv/centre_plus.py`: `_Table.coord_system`, `_Shard.coord_system`, `_Tool.coord_system` | `_Table.coordinate` (state table), `_Shard.coordinate` (per district), `_Tool.coordinate` (planner tool); `rescueenv/centre_cadence.py`: `_Local.coordinate` (matched control); `rescueenv/centre_batched.py`: `_Batched.coordinate` |
| simulated time | `rescueenv/realtime.py`: `_Real.system` | `rescueenv/realtime.py` and `rescueenv/realtime_crossing.py`; the three phrases that differ from the turn-based prompts are listed in `policies.py` (`turn_based`) |

The greedy and district-bound planners make no model call, so they have no prompts. The command does not run the
simulated-time layer.

### NatureEnv

| Missions | System text | Prompt at a decision |
|---|---|---|
| nest-site selection | `natureenv/nest.py`: `NestMission.system`, with the design's instruction from `natureenv/common.py` (`ORG_GUIDE`, chosen by `org_guide`) | `NestMission.nest_decisions` (where to go; options in `_options`, the channel's text in `_channel_text`), `NestMission.visit_decisions` (the rating after an inspection); the coordinator `NestMission._coordinate` |
| foraging, trails and competition | `natureenv/forage.py`: `ForageMission.system`; the coordinator `ForageMission.coord_system` | `ForageMission.decide` with `ForageMission.options`; the coordinator `ForageMission.coordinate` |
| migration | `natureenv/migrate.py`: `MigrateMission.system` | `MigrateMission.decide`; the flock's leader `MigrateMission.lead` |
| NatureSwarm (`roost-v3`) | `natureenv/roost.py`: `RoostNest.system`, `RoostForage.system`, `RoostMigrate.system` | as above, with the record's text from the same classes (`RoostNest._channel_text`, `RoostNest.visit_decisions`) |
| corrected bee, ant and flock designs | `natureenv/fixes.py`: `FixNest.system`, `FixForage.system`, `FixMigrate.system` | the same classes |
| harder held-out missions | as the mission family | `natureenv/hard.py` (`_HardMigrate.decide` and the other classes there) |
| large colonies, two-level coordinator | `natureenv/scaling.py`: `NestH2.system`, `ForageH2.group_system` | `natureenv/scaling.py` |

The reply format of both NatureEnv and RescueEnv is `FORMAT_RULES` in `natureenv/common.py`, and the replies are
read by `parse_decision` and `parse_orders` there.

### PandemicEnv

| Designs | System text | Prompt at a decision |
|---|---|---|
| county designs: NatureSwarm (`swarm4`), its earlier versions (`swarm`, `swarm2`), the boards (`board`, `board-all`) | `pandemicenv/designs.py`: `SYSTEM_COUNTY`, formatted where the calls are made (`_County.ask`, `Swarm2.decide`, `GlobalBoard._ask_and_post`) | `_County.own_block` (the county's own view and partners) and `_County.instructions` (the reply lines, `FORMAT`), with each design's records or board: `Swarm.decide`, `Swarm2.decide`, `Board.decide` (`designs.py`), `Swarm4.decide` (`designs_v4.py`), `GlobalBoard.decide` (`designs_board.py`) |
| state coordinator (`coordinator`, `coordinator_gate`, `coordinator-load`) | `pandemicenv/designs.py`: `SYSTEM_STATE` | `Coordinator.decide` (with `GatedCoordinator.rule_lines`); `CoordinatorLoad` in `designs_v4.py` |

The programs without a model (`none`, `thresholds`, `ears`, `detect`, `oracle`, `eva`) have no prompts.

### Text task

`textenv/team.py`: the system text is `SYSTEM` with the design's `ROLE`; `build_call` writes each call's prompt
(the case, the documents from `doc_section` or `case_section`, and the reply format `FORMAT_ONE`, `FORMAT_ALL`,
`FORMAT_ASK` or `FORMAT_LAST`); `run_episode` makes the calls.

### Hospital-transfer task

`surgeenv/designs.py` builds the prompts of the hospital-transfer task of the Supplementary Information. The command
does not print them.

### The general layer

| Organization | System text | Prompt at a decision |
|---|---|---|
| NatureSwarm (every configuration, solitary agents included) | `core/organizations.py`: `NatureSwarm.prompt`: the task's `describe()`, "You are agent ...", the mechanisms' `guide`, and the answer format (`answer_format`, with the fields the mechanisms ask for) | `NatureSwarm.prompt`: the time step, the task's `observe()`, the agent's record (`core/record.py`, `Record.lines`), the mechanisms' `notes`, and the task's `options()` with the marks the mechanisms add in `shape` (`core/mechanisms.py`) |
| central coordinator | `CentralCoordinator.prompt` | `CentralCoordinator.prompt`: every reachable agent's `observe()`, the reports so far, the options of each agent waiting for an order |
| message board | `MessageBoard.prompt` (answer format `ANSWER_BOARD`) | `MessageBoard.prompt`: the agent's `observe()`, the board, its options |

Your own task supplies the words of `describe`, `observe` and the options' texts; `core/toy.py` has those of
`GridRescue` and `TicketTriage`. The prompt with which a model proposes configurations for a search is `PROPOSE` in
`core/adapt.py`.

## Example: RescueEnv, 8 drones, seed 0

`natureswarm prompts --env rescue --design coordinator --drones 8 --seed 0` prints the coordinator's prompt at the
first time step:

```text
RescueEnv | rescue-clustered, 8 drones | coordinator (code name hierarchy) | seed 0
Time step 0: 1 coordinator prompt. Built in natureswarm/rescueenv/mission.py: RescueMission.coordinate (called from RescueMission.decide).
Pieces of the text: natureswarm/rescueenv/mission.py: RescueMission.coord_system.
No model was called. docs/prompts.md lists where each test bed builds its prompts.

=== system text (the coordinator) ===
You coordinate a team of 8 search-and-rescue drones from the base station after an earthquake, in a disaster area of 35 by 35 cells with the base in the middle. Drones fly up to 3 cells per tick and spot victims within 2 cells. Most victims are rescued when one drone hovers over them for two ticks; victims trapped under rubble need two drones there at the same time. A fire is spreading; it kills victims it reaches and destroys drones caught in it, and flying right next to the flames risks heat damage. Batteries last 30 ticks of flight; drones recharge at base, and their autopilot flies them home when the battery runs low. Radios reach 12 cells, and drones relay for each other; you hear only drones connected to the base network. The goal is to rescue as many victims as possible, as early as possible. You read the drones' reports and assign each idle drone one option.

=== prompt (the coordinator, time step 0) ===
Tick 0 of 60.
Fire: burning in the outer south-east area.
Drones:
- drone 0: at base, battery 30 ticks, idle, awaiting orders
- drone 1: at base, battery 30 ticks, idle, awaiting orders
- drone 2: at base, battery 30 ticks, idle, awaiting orders
- drone 3: at base, battery 30 ticks, idle, awaiting orders
- drone 4: at base, battery 30 ticks, idle, awaiting orders
- drone 5: at base, battery 30 ticks, idle, awaiting orders
- drone 6: at base, battery 30 ticks, idle, awaiting orders
- drone 7: at base, battery 30 ticks, idle, awaiting orders
Victim sites reported to base:
none
Area coverage known to base: inner north 0%, inner north-east 0%, inner east 0%, inner south-east 0%, inner south 0%, inner south-west 0%, inner west 0%, inner north-west 0%, outer north 0%, outer north-east 0%, outer east 0%, outer south-east 0%, outer south 0%, outer south-west 0%, outer west 0%, outer north-west 0%.

Idle drones awaiting orders: 0, 1, 2, 3, 4, 5, 6, 7.
Options for every idle drone (the same numbers for all drones):
1. Search the outer south-east area
2. Search the inner south area
3. Search the inner north-east area
4. Search the outer north-west area
5. Search the outer south-west area
6. Search the inner east area
7. Search the outer north area
8. Search the outer east area
9. Search the inner west area
10. Search the outer west area
11. Search the outer south area
12. Search the inner north-west area
13. Search the inner south-east area
14. Search the inner south-west area
15. Search the outer north-east area
16. Search the inner north area
17. Hold position as a radio relay for 8 ticks
18. Return to base to recharge (at base: wait 2 ticks)

Assign every idle drone one option.
Think briefly (at most four short sentences). Then end your reply with the requested lines, one per drone, exactly in the form shown, with a single number after each label.
DRONE 0: <option number>
DRONE 1: <option number>
DRONE 2: <option number>
DRONE 3: <option number>
DRONE 4: <option number>
DRONE 5: <option number>
DRONE 6: <option number>
DRONE 7: <option number>
```

`natureswarm prompts --env rescue --design natureswarm --drones 8 --seed 0` prints the first drone's prompt under
NatureSwarm with network-wide sharing (the other seven drones receive the same text with their own number, their own
list of the other drones and their own order of the areas):

```text
RescueEnv | rescue-clustered, 8 drones | NatureSwarm, network-wide sharing (code name roost-v1) | seed 0
Time step 0: 8 agent prompts. Built in natureswarm/rescueenv/mission.py: RescueMission.decide (called from RescueMission.step).
Pieces of the text: natureswarm/rescueenv/roost.py: RoostRescue.system; natureswarm/rescueenv/roost.py: RoostRescue.options.
No model was called. docs/prompts.md lists where each test bed builds its prompts.

=== system text (drone 0) ===
You are drone 0 of 8 search-and-rescue drones working from one base station after an earthquake. The area is 35 by 35 cells with the base in the middle. You fly up to 3 cells per tick and spot victims within 2 cells. Most victims are rescued when one drone hovers over them for two ticks; victims trapped under rubble need two drones there at once. A fire is spreading: it kills the victims it reaches and destroys drones caught in it, and flying next to the flames risks heat damage. Your battery lasts 30 ticks of flight; you recharge at base, and the autopilot flies you home when it runs low. Radios reach 12 cells, and drones relay for each other. The team's goal is to rescue as many victims as possible, as early as possible. Each drone carries its own record of the team's reports: the victim sites drones saw, with how many victims, when and by how many drones, which sites drones found empty, where each drone has searched and what each drone is doing. Drones pass their records to every drone connected to them by radio, directly or through other drones, so the records do not depend on the base station. There is no coordinator: each drone decides for itself. A reported site is offered only while the newest report of it shows victims: a drone that finds a site empty stops others from being sent there. Go to a site reported by others only when its report is better than what you know yourself, and trust what you see yourself. A drone waiting alone at a victim trapped under rubble calls for a second drone, and the call is passed on with the records.

=== prompt (drone 0, time step 0) ===
Tick 0 of 60. Battery: 30 ticks of flight left.
You are at base. You are within radio range of the base network.
You have rescued 0 victims so far.
Fire: burning in the outer south-east area; the nearest flames are 14 cells south-east of you.
Since your last decision: The mission starts; you are at base with a full battery.
What the other drones are doing, from your record:
- drone 1 (tick 0): deciding what to do next
- drone 2 (tick 0): deciding what to do next
- drone 3 (tick 0): deciding what to do next
- drone 4 (tick 0): deciding what to do next
- drone 5 (tick 0): deciding what to do next
- drone 6 (tick 0): deciding what to do next
- drone 7 (tick 0): deciding what to do next
Options:
1. Search the inner east area (you and the drones you heard from have seen 0% of its cells)
2. Search the inner west area (you and the drones you heard from have seen 0% of its cells)
3. Search the inner south area (you and the drones you heard from have seen 0% of its cells)
4. Search the outer south-west area (you and the drones you heard from have seen 0% of its cells)
5. Search the inner north-east area (you and the drones you heard from have seen 0% of its cells)
6. Search the outer north-east area (you and the drones you heard from have seen 0% of its cells)
7. Search the outer north area (you and the drones you heard from have seen 0% of its cells)
8. Search the outer south-east area (you and the drones you heard from have seen 0% of its cells)
9. Search the inner south-east area (you and the drones you heard from have seen 0% of its cells)
10. Search the outer south area (you and the drones you heard from have seen 0% of its cells)
11. Search the outer east area (you and the drones you heard from have seen 0% of its cells)
12. Search the outer west area (you and the drones you heard from have seen 0% of its cells)
13. Search the inner north area (you and the drones you heard from have seen 0% of its cells)
14. Search the inner north-west area (you and the drones you heard from have seen 0% of its cells)
15. Search the outer north-west area (you and the drones you heard from have seen 0% of its cells)
16. Search the inner south-west area (you and the drones you heard from have seen 0% of its cells)
17. Wait at base for 2 ticks

Think briefly (at most four short sentences). Then end your reply with the requested lines, each on its own line, exactly in the form shown, with a single number after each label.
DECISION: <option number>
```

With `--tick 10` the command shows the first decisions from time step 10 on. The coordinator decides at time step 12,
and its prompt lists the victim sites reported to the base and how much of each area the base knows to be searched.
Under NatureSwarm the drones are busy until time step 14; the first drone's prompt then says what each other drone
was last reported doing and offers the sites in its record.
