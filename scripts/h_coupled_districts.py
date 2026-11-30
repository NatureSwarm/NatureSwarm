#!/usr/bin/env python3
"""(h) coupled-districts: Coupled districts.

  Reproduces     Supplementary Note 6
  Test bed       RescueEnv, district worlds with victims moved into hotspot districts
  Designs        coordinator, state-table-coordinator, planner-tool-coordinator, response-threshold,
                 natureswarm-neighbour, natureswarm, natureswarm-adaptive, greedy-planner, district-planner
  Models         Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B; the two planners use no model
  Sizes, worlds  32 and 64 drones; simple and complex world; coupling 0, 0.25, 0.5, 0.75
  Seeds          0-2
  Episodes       default grid: 1,104
  Paper's run    546 episodes, US$40.13; planner tool 54 episodes, US$0.74
  Smoke run      --smoke: 12 episodes, 10 s on a desktop computer, no key
  Settings       configs/coupled-districts.json (read by the experiment)

    python scripts/h_coupled_districts.py --smoke      # offline, model-free policies
    python scripts/h_coupled_districts.py --plan       # print the episodes of the default grid and stop
    python scripts/h_coupled_districts.py --help       # every option

The same as "natureswarm experiment coupled-districts"; the code is in natureswarm/experiments/coupled_districts.py.
"""
from natureswarm.experiments.coupled_districts import main

if __name__ == "__main__":
    raise SystemExit(main())
