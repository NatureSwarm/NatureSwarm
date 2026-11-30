# Names in the paper and in the code

The environments were developed over many studies, and their code names are older than the paper's vocabulary. The
code names stay, because the prompts, the random streams (which are seeded with these names) and every stored result
depend on them. This file is the full translation. `natureswarm.designs` applies it: its builders take the paper
names, and `natureswarm designs` prints the table from the code.

## Designs

| In the paper | Name in this package | Code name | Where it is defined |
|---|---|---|---|
| coordinator (raw-report coordinator) | `coordinator` | `hierarchy` | `natureenv/common.py`, `rescueenv/orgs.py`; prompts in `rescueenv/mission.py`, `rescueenv/span.py` |
| solitary agents | `solitary` | `solitary` | same |
| broadcast | `broadcast` | `broadcast` | same |
| bee | `bee` | `bee` | same |
| ant | `ant` | `ant` | same |
| flock | `flock` | `flock` | same |
| message board (NatureEnv; the base-station board under slow links) | `shared-board` | `board` | `natureenv/common.py`; under slow links `rescueenv/realtime.py` |
| response-threshold drones | `response-threshold` | `threshold2-v2` | `rescueenv/fixes.py` |
| message board (RescueEnv, round 39) | `board` in `natureswarm run rescue --design board` | `board` | `rescueenv/orgs.py`, `rescueenv/mission.py` (`board_post`, `board_text`) |
| message board (PandemicEnv) | `board-all` | `board-all` | `pandemicenv/designs_board.py` (`GlobalBoard`) |
| district coordinators | | `district-coord` | `rescueenv/district_coord.py` |
| consensus-based auction | | `auction` | `rescueenv/auction.py` |
| NatureSwarm with a coordinator (study X-2, Fig. 2d,e) | | `natureswarm-frozen-coord` | `rescueenv/r14_x2.py` (`FrozenCoordRescue`) |
| NatureSwarm, default setting (neighbour sharing, fading after 10 time steps) | `natureswarm-neighbour-fade10` | `mosaic-11101-con-f10` | `rescueenv/evo_regimes.py`, `rescueenv/mosaic_adapt.py` (`make_con_f10`) |
| NatureSwarm with network-wide sharing | `natureswarm` | `roost-v1` (RescueEnv), `roost-v3` (NatureEnv) | `rescueenv/roost.py`, `natureenv/roost.py` |
| NatureSwarm in PandemicEnv (general alerts by case load) | `swarm4` | `swarm4` | `pandemicenv/designs_v4.py` (`Swarm4`) |
| state coordinator (PandemicEnv) | `coordinator` | `coordinator` | `pandemicenv/designs.py` (`Coordinator`) |
| response-threshold drones, first build | `response-threshold-original` | `threshold` | `rescueenv/orgs.py` |
| wolf, school, slime, firefly | the same names | the same names | `rescueenv/orgs.py`, `rescueenv/mission.py` |
| NatureSwarm, network-wide sharing | `natureswarm` | `roost-v1` (RescueEnv), `roost-v3` (NatureEnv) | `rescueenv/roost.py`, `natureenv/roost.py` |
| NatureSwarm, neighbour sharing | `natureswarm-neighbour` | `mosaic-11101-con-f0` | `rescueenv/evo_regimes.py` (`MosaicSpec`, relay `contact`) |
| NatureSwarm, neighbour sharing, reports fade after 10 time steps | `natureswarm-neighbour-fade10` | `mosaic-11101-con-f10` | `rescueenv/evo_regimes.py`, `rescueenv/mosaic_adapt.py` (`make_con_f10`) |
| NatureSwarm with a coordinator (earlier setting) | `natureswarm-adaptive` | `mosaic-adapt-v1` | `rescueenv/mosaic_adapt.py`, on `rescueenv/router_obs.py` |
| earlier switching design (Supplementary Note 8) | code name only | `router-v2`, `router-obs` | `rescueenv/router.py`, `rescueenv/router_obs.py`, `natureenv/router.py` |
| two-level coordinator | `two-level-coordinator` | `hierarchy2` | `rescueenv/realtime.py`, `rescueenv/span.py`, `natureenv/scaling.py` |
| three-level coordinator | `three-level-coordinator` | `hierarchy3` | `rescueenv/frontier_span.py` |
| matched control | `matched-coordinator` | `centre-local1` | `rescueenv/centre_cadence.py` |
| state-table coordinator | `state-table-coordinator` | `centre-table` | `rescueenv/centre_plus.py` |
| per-district coordinator | `per-district-coordinator` | `centre-shard` | `rescueenv/centre_plus.py` |
| coordinator with the planner tool | `planner-tool-coordinator` | `centre-tool` | `rescueenv/centre_plus.py` |
| batched coordinator | `batched-coordinator` | `centre-batched` | `rescueenv/centre_batched.py` |
| greedy planner | `greedy-planner` | `centre-greedy` | `rescueenv/centre_plus.py`, `rescueenv/planner_std.py` |
| district-bound planner | `district-planner` | `centre-greedy-district` | `rescueenv/coupled.py` |
| corrected ("fixed") designs | code names | `bee2-v1`, `ant2-v1`, `flock2-v1` (NatureEnv); `ant2-v1`, `slime2-v1`, `threshold2-v1`, `threshold2-v2` (RescueEnv) | `natureenv/fixes.py`, `rescueenv/fixes.py` |
| text task: neighbour exchange | `neighbour-exchange` | `neighbour` | `textenv/team.py` |
| text task: evidence-threshold agents | `evidence-threshold` | `threshold` | `textenv/team.py` |
| text task: coordinator called once per case | `per-case-coordinator` | `percase` | `textenv/team.py` |

The key of a NatureSwarm variant reads `mosaic-<coverage><status><verify><majority><pairing>-<relay>-f<fade>`: five
switches (1 = on), the relay (`net` = team-wide, `con` = neighbour-only) and the number of time steps after which
other drones' reports fade (0 = never). `mosaic-11101-net-f0` is NatureSwarm with network-wide sharing, the same design as `roost-v1`.

## Words

| In the paper | In the code and the prompts |
|---|---|
| time step | `tick` |
| design | `org`, organization |
| mechanism, module | `rule`, component, gene |
| NatureSwarm | `roost` (first), `Mosaic` (later) |
| central design, coordinator | `centre`, `hierarchy` |
| district world, growing teams | `span` world |
| simple world, complex world | world of `rescue-clustered`; world of `rescue-wildfire` with trapped and late victims |
| silent base, radio loss, false reports | `basefail`, `blackout`, `misinfo` |
| lying scouts, blocked trail | `nest-k7-liars`, `trail-block-early` |
| simulated real time, slow and lossy links | `realtime`, the realistic-constraint layer |
| coupled districts | `coupled` |
| whole-team evolution | evolution across regimes (`evo_regimes`); settings R0, R1, R2 |
| D(N), N* | coordinator advantage and breakpoint (`law.py`) |
| code-only drones | `code_threshold_policy`, `heuristic_policy` |

## Modules and the studies they hold

| Module | Study |
|---|---|
| `natureenv/nest.py`, `forage.py`, `migrate.py`, `missions.py`, `common.py`, `run.py` | NatureEnv's 24 missions, the designs, the reply parser and the grid runner |
| `natureenv/classic.py` | rule-based NatureEnv agents |
| `natureenv/hard.py` | the eight harder held-out missions of NatureEnv (Supplementary Note 17) and their rule-based policy |
| `natureenv/roost.py`, `router.py`, `router_veto.py` | NatureSwarm in NatureEnv; the earlier switching design |
| `natureenv/fixes.py` | corrected bee, ant and flock designs |
| `natureenv/scaling.py`, `span.py` | NatureEnv with 10 to 200 agents; the two-level coordinator |
| `natureenv/realtime.py`, `realtime_queue.py` | simulated call time, the mesh radio, the cap on calls in flight |
| `natureenv/alarm.py`, `evolve.py`, `evolve_multilevel.py`, `evodesign.py` | selection studies in NatureEnv and the NatureEnv design search |
| `natureenv/economy.py`, `evo_economy.py` | the colony economy of search-methods round 4 |
| `rescueenv/world.py`, `mission.py`, `missions.py`, `orgs.py`, `run.py` | RescueEnv's world, the eleven first designs, the missions and the grid runner |
| `rescueenv/classic.py`, `code_threshold.py`, `heuristic_drone.py` | rule-based drones and coordinator; code-only response-threshold and NatureSwarm drones |
| `rescueenv/roost.py`, `router.py`, `router_obs.py`, `mosaic_adapt.py`, `v50_adapt_variants.py` | NatureSwarm, the switching designs, NatureSwarm with a coordinator (an earlier setting) and its threshold variants |
| `rescueenv/fixes.py` | corrected ant, slime and response-threshold designs |
| `rescueenv/span.py`, `frontier_span.py` | district worlds with 8 to 128 and 256 to 1,024 drones; the three-level coordinator |
| `rescueenv/centre_plus.py`, `planner_std.py`, `centre_cadence.py`, `centre_batched.py` | state table, per-district coordinator, greedy planner, planner tool, matched control, batched coordinator |
| `rescueenv/read_padding.py` | padded coordinator prompts |
| `rescueenv/coupled.py`, `v50_coupled_mosaic.py` | coupled districts |
| `rescueenv/realtime.py`, `realtime_crossing.py` | RescueEnv under the realistic constraints; the real-time study |
| `rescueenv/evo_regimes.py`, `evo_span.py` | whole-team evolution and its 16-drone follow-up |
| `rescueenv/evo_methods.py`, `evo_methods2.py`, `evo_methods3.py` | search-methods rounds 1 to 3 |
| `rescueenv/levels.py`, `levels_costly.py` | levels of selection with costless and costly cooperation |
| `textenv/cases.py`, `cues.py`, `team.py` | the text task: cases, the cue analysis, the designs and scoring |

## Paths in docstrings

Module docstrings name files of the research repository that are not part of this release:
`registrations/<file>.md` is a pre-registration or development protocol (`docs/registrations.md` lists them),
`scripts/nc_*.py` are the original runners and analyses, whose episode logic the experiment scripts here reproduce,
`results/...` are default output folders, and a few `tests/test_*.py` named there are tests of the research repository
that depend on its stored episodes and are not shipped.
