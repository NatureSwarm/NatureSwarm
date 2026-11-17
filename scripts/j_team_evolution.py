#!/usr/bin/env python3
"""(j) team-evolution: Whole-team evolution.

  Reproduces     Extended Data Fig. 1a, Extended Data Fig. 1b, Extended Data Fig. 1e
  Test bed       RescueEnv: 8 drones, 64 drones, and 8 drones with a silent base
  Designs        whole-team genomes: central or self-organized control, levels, channel and the switches of each
                 mechanism
  Models         Gemini 2.5 Flash-Lite
  Sizes, worlds  three regimes: 8 drones, 64 drones, 8 drones with a silent base; 2 lines of 10 genomes for 5
                 generations
  Seeds          training seeds drawn per generation (5; 1 with 64 drones); held-out seeds 200-209 (200-204 with 64
                 drones)
  Episodes       default grid: at most 500, 100 and 500 per regime (identical designs share episodes)
  Paper's run    1,398 episodes, US$28.07
  Smoke run      --smoke: 12 s on a desktop computer, no key
  Settings       configs/team-evolution.json (read by the experiment)

    python scripts/j_team_evolution.py --smoke      # offline, model-free policies
    python scripts/j_team_evolution.py --plan       # print the episodes of the default grid and stop
    python scripts/j_team_evolution.py --help       # every option

The same as "natureswarm experiment team-evolution"; the code is in natureswarm/experiments/team_evolution.py.
"""
from natureswarm.experiments.team_evolution import main

if __name__ == "__main__":
    raise SystemExit(main())
