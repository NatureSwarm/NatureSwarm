#!/usr/bin/env python3
"""(g) padding-planner: Prompt padding and stronger central designs.

  Reproduces     Fig. 4b, Fig. 4c
  Test bed       RescueEnv, district worlds
  Designs        padding: the coordinator with prompts padded to their length at 32, 64 and 128 drones (neutral and
                 foreign text); stronger central designs: coordinator, state-table-coordinator,
                 per-district-coordinator, planner-tool-coordinator, two-level-coordinator, greedy-planner,
                 response-threshold
  Models         Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B
  Sizes, worlds  padding: 8 drones; stronger central designs: 8, 16, 32, 64, 128 drones; simple and complex world
  Seeds          0-2
  Episodes       default grid: 696 (126 padding, 570 stronger central designs)
  Paper's run    padded prompts: 120 episodes, US$9.35; stronger central designs: 188 episodes, US$29.79, and the
                 planner tool: 90 episodes, US$1.11
  Smoke run      --smoke: 17 episodes, 13 s on a desktop computer, no key
  Settings       configs/padding-planner.json (read by the experiment)

    python scripts/g_padding_planner.py --smoke      # offline, model-free policies
    python scripts/g_padding_planner.py --plan       # print the episodes of the default grid and stop
    python scripts/g_padding_planner.py --help       # every option

The same as "natureswarm experiment padding-planner"; the code is in natureswarm/experiments/padding_planner.py.
"""
from natureswarm.experiments.padding_planner import main

if __name__ == "__main__":
    raise SystemExit(main())
