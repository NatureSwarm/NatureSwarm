#!/usr/bin/env python3
"""(f) span-law: Span-of-control law: fit on small teams, predict larger ones.

  Reproduces     Supplementary Note 11, Supplementary Note 11, Supplementary Note 11
  Test bed       no episode is run: the law is fitted to stored D(N) points, or to the episodes of rescue-scaling
  Designs        the coordinator against the best decentralized design per cell (bee, natureswarm,
                 response-threshold)
  Models         the stored D(N) points of the seven models of Supplementary Note 11; with --runs DIR, the models of your own
                 rescue-scaling run
  Sizes, worlds  fitted on 8, 16 and 32 drones; predicts 64 drones and more
  Seeds          none: no episode is run
  Episodes       none
  Paper's run    fits: no call. Out-of-sample tests: 36 episodes, US$9.00, and 96 episodes, US$3.66
  Smoke run      --smoke: 16 s on a desktop computer, no key
  Settings       configs/span-law.json (read by the experiment)

    python scripts/f_span_law.py --smoke      # offline, model-free policies
    python scripts/f_span_law.py --plan       # print the episodes of the default grid and stop
    python scripts/f_span_law.py --help       # every option

The same as "natureswarm experiment span-law"; the code is in natureswarm/experiments/span_law.py.
"""
from natureswarm.experiments.span_law import main

if __name__ == "__main__":
    raise SystemExit(main())
