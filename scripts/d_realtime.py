#!/usr/bin/env python3
"""(d) realtime: Simulated real time and slow, lossy links.

  Reproduces     Fig. 6c, Fig. 6d
  Test bed       RescueEnv in simulated time (model calls take time; mesh radio)
  Designs        simulated time: coordinator, two-level-coordinator, response-threshold,
                 natureswarm-neighbour-fade10; slow, lossy links (--study links): coordinator, two-level-coordinator,
                 solitary, bee, ant, flock, broadcast, shared-board, natureswarm
  Models         simulated time: Gemini 2.5 Flash-Lite for the drones, Gemini 4 Argon for the coordinator and the
                 two-level coordinator; links: Gemini 2.5 and 3.1 Flash-Lite
  Sizes, worlds  simulated time: 16, 32, 64, 128, 256 drones, clustered and wildfire world, conditions realistic and
                 ideal; links: rt-clustered-32, rt-clustered-64, rt-wildfire-32, rt-wildfire-64
  Seeds          simulated time 0-3; links 0-2
  Episodes       default grid: 320; 432 with --study links
  Paper's run    crossing study: 342 episodes, US$174.86; slow, lossy links: US$37.94
  Smoke run      --smoke: 8 episodes, 6 s on a desktop computer, no key
  Settings       configs/realtime.json (read by the experiment)

    python scripts/d_realtime.py --smoke      # offline, model-free policies
    python scripts/d_realtime.py --plan       # print the episodes of the default grid and stop
    python scripts/d_realtime.py --help       # every option

The same as "natureswarm experiment realtime"; the code is in natureswarm/experiments/realtime.py.
"""
from natureswarm.experiments.realtime import main

if __name__ == "__main__":
    raise SystemExit(main())
