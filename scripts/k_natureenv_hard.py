#!/usr/bin/env python3
"""(k) natureenv-hard: NatureEnv: eight harder held-out missions.

  Reproduces     Supplementary Note 18
  Test bed       NatureEnv, eight harder held-out missions
  Designs        coordinator, natureswarm, solitary, bee, ant, flock, broadcast
  Models         Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B, Gemma 3 12B
  Sizes, worlds  the eight harder missions: nest-k12-rival, nest-k12-glimpse, trail-maze, forage-risk,
                 compete-flux-vs-hierarchy, compete-flux-vs-broadcast, migrate-f30-barrier, migrate-f30-crosswind
  Seeds          20-22
  Episodes       default grid: 672
  Paper's run    672 episodes (seven designs, four models, seeds 20 to 22), US$3.76 at list prices
  Smoke run      --smoke: 28 episodes, 2 s on a desktop computer, no key
  Settings       configs/natureenv-hard.json (read by the experiment)

    python scripts/k_natureenv_hard.py --smoke      # offline, model-free policies
    python scripts/k_natureenv_hard.py --plan       # print the episodes of the default grid and stop
    python scripts/k_natureenv_hard.py --help       # every option

The same as "natureswarm experiment natureenv-hard"; the code is in natureswarm/experiments/natureenv_hard.py.
"""
from natureswarm.experiments.natureenv_hard import main

if __name__ == "__main__":
    raise SystemExit(main())
