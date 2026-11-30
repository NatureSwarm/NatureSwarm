#!/usr/bin/env python3
"""(e) adaptive: NatureSwarm with a coordinator (earlier setting).

  Reproduces     Supplementary Note 16
  Test bed       RescueEnv, district worlds and four single-base missions
  Designs        coordinator, natureswarm-adaptive, natureswarm, natureswarm-neighbour-fade10, response-threshold
  Models         Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite
  Sizes, worlds  districts: 8, 16, 32, 64, 128 drones, simple and complex world; missions with 8 drones:
                 rescue-clustered, rescue-misinfo, rescue-basefail, rescue-blackout
  Seeds          districts 600-602; missions 600-605
  Episodes       default grid: 540 (300 in districts, 240 in missions)
  Paper's run    498 episodes, US$14.82 (Gemini 2.5 Flash-Lite); replication 186 episodes, list price US$17.22
  Smoke run      --smoke: 15 episodes, 7 s on a desktop computer, no key
  Settings       configs/adaptive.json (read by the experiment)

    python scripts/e_adaptive.py --smoke      # offline, model-free policies
    python scripts/e_adaptive.py --plan       # print the episodes of the default grid and stop
    python scripts/e_adaptive.py --help       # every option

The same as "natureswarm experiment adaptive"; the code is in natureswarm/experiments/adaptive.py.
"""
from natureswarm.experiments.adaptive import main

if __name__ == "__main__":
    raise SystemExit(main())
