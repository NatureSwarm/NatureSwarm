# Registrations of the studies

Most studies of the paper were registered: the hypotheses, the grid, the tests and the budget rule were written down
and committed before the study's data existed (Supplementary Note 1 of the paper lists every registration and every
deviation, and Supplementary Data 1, sheet `prereg-files`, the commit that first contains each file).

The registration documents are frozen records of the research repository and are **not part of this code release**.
Module docstrings in this package cite them as `registrations/<file>`; the table says which study each one belongs to
and which module and experiment of this package run it.

| Study | Registration documents | Module | Experiment |
|---|---|---|---|
| NatureEnv targeted missions (lying scouts, early block, ...) | `prereg_natureenv_targeted.md` | `natureenv/missions.py` | (c) `hub-failures` |
| RescueEnv robustness missions (false reports, radio loss, silent base) | `prereg_rescue_robustness.md` | `rescueenv/missions.py` | (c) `hub-failures` |
| NatureSwarm: development and confirmation | `design_dev_protocol.md`, `prereg_confirm_nature.md` | `natureenv/roost.py`, `rescueenv/roost.py` | (a) `natureenv-grid --set confirmation`, (c) |
| Earlier switching design (router) | `router_protocol.md`, `prereg_router.md` | `natureenv/router.py`, `rescueenv/router.py` | none |
| Audit of the designs and the corrected designs | `design_audit.md`, `prereg_design_fixes.md` | `natureenv/fixes.py`, `rescueenv/fixes.py` | none |
| Agent-number scaling in NatureEnv | `prereg_scaling.md` | `natureenv/scaling.py` | none |
| Realistic constraints (call time, mesh radio) | `prereg_realistic.md` | `natureenv/realtime.py`, `rescueenv/realtime.py` | (d) `realtime --study links` |
| Span of control, 8 to 128 drones | `prereg_span.md` | `rescueenv/span.py`, `natureenv/span.py` | (b) `rescue-scaling` |
| Stronger coordinator; second model for evolution | `prereg_strong_checks.md` | `rescueenv/span.py`, `rescueenv/evo_regimes.py` | (b), (j) |
| Information load (neighbour sharing) | `prereg_info_load.md` | `rescueenv/evo_regimes.py` | (b) |
| Frontier span, 128 to 1,024 drones | `prereg_frontier_span.md` | `rescueenv/frontier_span.py` | (b) `rescue-scaling --range large` |
| District options and a decision at every time step | `prereg_p-cadence.md`, `prereg_v45_options-x-cadence.md` | `rescueenv/centre_cadence.py` | (b) |
| Argon's own NatureSwarm, neighbour sharing | `prereg_p-frontier-own.md` | `rescueenv/frontier_span.py` | (b) |
| Padded prompts | `prereg_read_padding.md` | `rescueenv/read_padding.py` | (g) `padding-planner --part padding` |
| State table, per-district coordinator, greedy planner | `prereg_competent_centre.md` | `rescueenv/centre_plus.py` | (g) `padding-planner --part planner` |
| Planner tool | `prereg_planner_tool.md` | `rescueenv/centre_plus.py` | (g) |
| Batched coordinator; budget-matched coordinators | `prereg_batched_centre.md`, `prereg_v45_budget-matched.md` | `rescueenv/centre_batched.py` | none |
| Coupled districts | `prereg_coupled_worlds.md`, `prereg_coupled_tool.md`, `prereg_v50_mosaic-coupled-districts.md` | `rescueenv/coupled.py`, `rescueenv/v50_coupled_mosaic.py` | (h) `coupled-districts` |
| Own-model comparator; planner under failures | `prereg_reviewer_checks.md`, `prereg_fig3c_fill.md` | `rescueenv/planner_std.py` | (c) |
| Real time, 16 to 256 drones | `prereg_realtime_crossing.md`, `law_predictions_realtime.md`, `prereg_v50_argon-realtime-128-latency.md` | `rescueenv/realtime_crossing.py` | (d) `realtime` |
| Real time with a cap on calls in flight | `prereg_p-concurrency.md`, `prereg_v45_concurrency-argon-mosaic.md` | `natureenv/realtime_queue.py` | none |
| NatureSwarm with a coordinator (earlier setting) | `prereg_adaptive_mosaic.md`, `prereg_adaptive_second_model.md`, `prereg_v50_adaptive-threshold-sensitivity.md` | `rescueenv/mosaic_adapt.py`, `rescueenv/v50_adapt_variants.py` | (e) `adaptive` |
| NatureSwarm with one module removed | `prereg_v45_mosaic-loo.md` | `rescueenv/evo_regimes.py`, `natureswarm/designs.py` (`without`) | no grid script; one episode with `natureswarm run rescue --without MODULE` |
| Code-only drones | `prereg_v45_code-only-baseline.md` | `rescueenv/code_threshold.py`, `rescueenv/heuristic_drone.py` | the model-free runs of every experiment |
| Span law: out-of-sample tests | `prereg_span_theory.md`, `prereg_span_theory2.md`, `prereg_v50_law-text-task.md` | `natureswarm/law.py` | (f) `span-law` |
| Text task and its replication | `prereg_text_task.md`, `prereg_text_task_clean.md` | `textenv/` | (i) `text-task` |
| Whole-team evolution; 16-drone follow-up; more lines and random search | `prereg_evo_regimes.md`, `prereg_evo_span.md`, `prereg_p-search-power.md`, `prereg_v50_search-space-baseline.md` | `rescueenv/evo_regimes.py`, `rescueenv/evo_span.py` | (j) `team-evolution` |
| Search methods, rounds 1 to 4 | `evo_dev_protocol.md` to `evo_dev_protocol4.md`, `prereg_evo_methods.md` to `prereg_evo_methods4.md` | `rescueenv/evo_methods*.py`, `natureenv/economy.py`, `natureenv/evo_economy.py` | none |
| Levels of selection | `prereg_levels_selection.md`, `prereg_levels_costly.md`, `prereg_multilevel.md` | `rescueenv/levels.py`, `rescueenv/levels_costly.py`, `natureenv/evolve_multilevel.py` | none |
| Harder held-out missions of NatureEnv | `prereg_natureenv_hard.md` | `natureenv/hard.py` | (k) `natureenv-hard` |

The first main grids of NatureEnv and RescueEnv had no registration file beyond their fixed models and grids.
