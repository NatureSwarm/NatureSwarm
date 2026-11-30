#!/usr/bin/env python3
"""(b) rescue-scaling: RescueEnv: teams of 8 to 128 and up to 1,024 drones.

  Reproduces     Fig. 3e, Fig. 3d, Fig. 2f
  Test bed       RescueEnv, district worlds of 8 to 1,024 drones
  Designs        8 to 128 drones: coordinator, matched-coordinator, response-threshold, natureswarm,
                 natureswarm-neighbour, bee, solitary, two-level-coordinator; 128 to 1,024 drones (--range large):
                 coordinator, response-threshold, natureswarm-neighbour-fade10
  Models         Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B; with --range large: Gemini 2.5 Flash-Lite
                 for the drones and Gemini 4 Argon for the coordinator
  Sizes, worlds  8, 16, 32, 64, 128 drones, and 128, 256, 512, 1,024 drones with --range large; simple and complex
                 world
  Seeds          0-2
  Episodes       default grid: 720; 72 with --range large
  Paper's run    8 to 128 drones: 960 episodes, US$48.84; 128 to 1,024 drones with Gemini 4 Argon as the coordinator:
                 110 episodes, US$246.06
  Smoke run      --smoke: 10 episodes, 5 s on a desktop computer, no key
  Settings       configs/rescue-scaling.json (read by the experiment)

    python scripts/b_rescue_scaling.py --smoke      # offline, model-free policies
    python scripts/b_rescue_scaling.py --plan       # print the episodes of the default grid and stop
    python scripts/b_rescue_scaling.py --help       # every option

The same as "natureswarm experiment rescue-scaling"; the code is in natureswarm/experiments/rescue_scaling.py.
"""
from natureswarm.experiments.rescue_scaling import main

if __name__ == "__main__":
    raise SystemExit(main())
