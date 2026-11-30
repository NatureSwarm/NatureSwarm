#!/usr/bin/env python3
"""(a) natureenv-grid: NatureEnv: designs by mission family and model.

  Reproduces     Fig. 3a, Fig. 3b, Fig. 3c
  Test bed       NatureEnv, the 24 missions
  Designs        main set: coordinator, solitary, bee, ant, flock, broadcast; confirmation set: coordinator,
                 natureswarm, shared-board, bee, solitary
  Models         main set: Gemini 2.5 Flash-Lite, Gemini 3.1 Flash-Lite, Gemma 3 12B, gpt-oss 20B, Qwen3 8B, Llama
                 3.1 8B Instruct, OLMo 2 7B Instruct, Mistral 7B Instruct v0.3; confirmation set: Gemini 2.5
                 Flash-Lite, Gemini 3.1 Flash-Lite, gpt-oss 20B, Gemma 3 12B
  Sizes, worlds  the 24 missions of NatureEnv; the confirmation set adds nest-k7-liars, trail-block-early
  Seeds          0-2; confirmation set: 3-5, and 0-2 for gpt-oss 20B and Gemma 3 12B
  Episodes       default grid: 3,456 (--set main); 1,560 (--set confirmation)
  Paper's run    main set: 3,456 episodes (six designs, eight models, seeds 0 to 2); confirmation set: NatureSwarm
                 with network-wide sharing, the message board, bee and solitary agents with four models
  Smoke run      --smoke: 32 episodes, 2 s on a desktop computer, no key
  Settings       configs/natureenv-grid.json (read by the experiment)

    python scripts/a_natureenv_grid.py --smoke      # offline, model-free policies
    python scripts/a_natureenv_grid.py --plan       # print the episodes of the default grid and stop
    python scripts/a_natureenv_grid.py --help       # every option

The same as "natureswarm experiment natureenv-grid"; the code is in natureswarm/experiments/natureenv_grid.py.
"""
from natureswarm.experiments.natureenv_grid import main

if __name__ == "__main__":
    raise SystemExit(main())
