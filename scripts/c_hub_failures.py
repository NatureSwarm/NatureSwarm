#!/usr/bin/env python3
"""(c) hub-failures: Silent base, radio loss, false reports, lying scouts, blocked trail.

  Reproduces     Fig. 6a, Fig. 6a, Fig. 6b
  Test bed       RescueEnv single-base missions and NatureEnv missions in which a hub can fail
  Designs        coordinator, natureswarm
  Models         Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B, Gemma 3 12B
  Sizes, worlds  RescueEnv, 8 drones: rescue-basefail (silent base), rescue-blackout (radio loss), rescue-misinfo
                 (false reports), rescue-clustered (reference (drones)); NatureEnv: nest-k7-liars (lying scouts),
                 nest-k7-static (reference (scouts)), trail-block-early (blocked trail), trail-block (reference
                 (trail))
  Seeds          RescueEnv 3-5; NatureEnv 3-5, and 0-2 for gpt-oss 20B and Gemma 3 12B
  Episodes       default grid: 192
  Paper's run    within the US$16.79 of NatureSwarm's development and confirmation; first robustness grids US$20.99
                 (RescueEnv) and US$13.08 (NatureEnv)
  Smoke run      --smoke: 16 episodes, 4 s on a desktop computer, no key
  Settings       configs/hub-failures.json (read by the experiment)

    python scripts/c_hub_failures.py --smoke      # offline, model-free policies
    python scripts/c_hub_failures.py --plan       # print the episodes of the default grid and stop
    python scripts/c_hub_failures.py --help       # every option

The same as "natureswarm experiment hub-failures"; the code is in natureswarm/experiments/hub_failures.py.
"""
from natureswarm.experiments.hub_failures import main

if __name__ == "__main__":
    raise SystemExit(main())
