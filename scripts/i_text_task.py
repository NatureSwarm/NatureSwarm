#!/usr/bin/env python3
"""(i) text-task: Text task on a ring of agents.

  Reproduces     Supplementary Note 6
  Test bed       text task: theft cases on a ring of 4 to 64 agents
  Designs        coordinator, shared-board, neighbour-exchange, evidence-threshold, solitary; --clean adds
                 per-case-coordinator
  Models         Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B
  Sizes, worlds  4, 8, 16, 32, 64 agents on a ring
  Seeds          task instances 0-5, every team of an instance
  Episodes       default grid: 2,790; 3,348 with --clean
  Paper's run    3,082 episodes, US$14.90; replication without generator cues (--clean): 3,456 episodes, US$13.25
  Smoke run      --smoke: 20 episodes, 1 s on a desktop computer, no key
  Settings       configs/text-task.json (read by the experiment)

    python scripts/i_text_task.py --smoke      # offline, model-free policies
    python scripts/i_text_task.py --plan       # print the episodes of the default grid and stop
    python scripts/i_text_task.py --help       # every option

The same as "natureswarm experiment text-task"; the code is in natureswarm/experiments/text_task.py.
"""
from natureswarm.experiments.text_task import main

if __name__ == "__main__":
    raise SystemExit(main())
