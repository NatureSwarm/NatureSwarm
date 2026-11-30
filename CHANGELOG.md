# Changelog

## 2.1.0 (2026-11-30)

The paper's results are unchanged (version 86 of the manuscript cites release 2.0.0, whose experiments this
release keeps as they were).


- **Every mechanism of the paper's designs in the general layer** (`natureswarm.core.mechanisms`): `Broadcast`
  (broadcast), `Recruitment` (bee: graded adverts, quorum, stop signals), `TrailReinforcement` (ant),
  `TransportNetwork` (slime mould), `NearestNeighbours` (flock), `PartnerCalls` (wolf), `QuorumMove` (fish school) and
  `SyncedMessaging` (firefly), on any `Task`. New genes `messages`, `recruit`, `trails`, `nearest`, `partners` and
  `moves`, off by default, so every earlier configuration, named starting point and search keeps its behaviour;
  `search(genes=GENES)` and `natureswarm adapt --all-genes` vary them. `SwarmConfig.paper_design(name)` builds each
  single-mechanism design; `natureswarm compare --config bee` compares it. New mechanism hooks (`known`, `guide`,
  `fields`, `answered`, `hold`) and an optional `Task.position`.
- **`natureswarm prompts`** prints the exact system text and prompt an agent receives, for any design of RescueEnv,
  NatureEnv, PandemicEnv, the text task and the general layer, built by the code the runs use, without a model call.
  `docs/prompts.md` lists where every test bed and design builds its prompts.

## 2.0.0 (2026-11-30)

Matches version 84 of the manuscript.

- **NatureSwarm for any task** (`natureswarm.core`): a `Task` interface of six methods; a per-agent record of what is
  known about each target, who saw it and when; seven mechanisms (stigmergy, fading, neighbour and network sharing,
  claims, first-hand reports with a quorum, response thresholds with a shared budget); four organizations
  (NatureSwarm, with an optional switch away from a coordinator that serves late; central coordinator; message
  board; solitary agents); language-model agents through the package's client or any function, and model-free agents
  for tests and screening; `SwarmConfig` to save and load an organization as JSON; `search` and `confirm`, which
  choose NatureSwarm's mechanisms on development seeds (with settings proposed by a model if asked) and test the
  choice on new seeds. Commands `natureswarm compare` and `natureswarm adapt`. Two built-in tasks (`GridRescue`,
  `TicketTriage`), a warehouse example written from scratch (`examples/custom_task.py`), a guide
  (`docs/use_in_your_project.md`) and an overview of the code (`docs/architecture.md`).
- **PandemicEnv** (`natureswarm.pandemicenv`) with its processed public data and stored calibration, the designs of
  the paper (NatureSwarm with general alerts, the state coordinator, the message board, the programs without a
  model) and a runner with the settings of the registered study P6 (`natureswarm run pandemic`); the stored P6
  episodes of the programs replay exactly (`tests/test_pandemic.py`). The hospital-transfer task (`surgeenv`) of the
  Supplementary Information.
- **RescueEnv** additions since 1.0.0: the message board, the district coordinators, the consensus-based auction,
  NatureSwarm with a coordinator as in study X-2, the event schedules and leases of the later studies, the
  pipelined coordinator and the wider evolution genome. The four RescueEnv modules that changed went in as the
  research repository's changes; the 660 pinned episodes of `tests/test_golden.py` are unchanged.
- **`paper/`**: the runner, analysis and figure scripts that produced the paper's results, reading stored results
  from a data folder (`NATURESWARM_PAPER_ROOT`), with the list of files each figure reads.
- `REPRODUCE.md` rewritten for the current version of the paper (Figs 1 to 6, the Results and the Supplementary
  Notes).

## 1.0.0 (2026-11-17)

Submission release, matching version 21 of the manuscript.

- The eight harder held-out missions of NatureEnv (Supplementary Note 18): `natureswarm/natureenv/hard.py`,
  experiment (k) `natureenv-hard` with the stored summary of the paper's run (`--paper`), a smoke mode and tests that
  replay 144 pinned rule-based episodes.
- Episode viewer: a grouped list of 17 recorded episodes with design comparisons side by side (two or three panels),
  the harder missions, a text under each player saying what the recording is, deep links and keys. Large rescue traces
  are stored in a compact form (`natureswarm.viz.pack`).
- Examples: five short scripts for the core ideas, each with its expected output stored and checked by a test.
- Evaluation from the command line: `natureswarm run --without MODULE` switches single modules of NatureSwarm off
  (the arms of the module-removal study, Supplementary Note 8; `natureswarm designs --modules`), `--trace FILE` writes
  a run as a trace (district worlds of RescueEnv; nest-site, trail and migration missions of NatureEnv), and the
  recorders take `--design` and `--model`.
- `natureswarm report DIR`: scores by model, cell and design, the coordinator advantage, calls, tokens, cost and
  orders per call, and paired comparisons of two designs with a bootstrap interval over seeds.
- `natureswarm render`: GIF, MP4 and PNG export of one trace or of two or three side by side (optional; Node.js with
  playwright, and ffmpeg).
- Settings of the experiments: one file per experiment in `configs/`, read by the experiment and repeated in the
  header of its launcher in `scripts/`; the files travel with the wheel.
- README in the form of a project front page with recorded-episode animations, captures of the viewer and every item
  of the Nature Research code and software checklist (`docs/nature_software_checklist.md`); `docs/evaluation.md`,
  `docs/reading_scores.md`, `docs/customization.md`; `.env.example`.
- Experiments write under `results/` (it was `runs/`).
- Tidying: unused imports and dead assignments removed, a lint configuration (`.flake8`); behaviour is unchanged
  (the pinned episodes of `tests/test_golden.py` are the check).

## 0.1.0 (2026-11-16)

First packaged version.

- The three test beds (`natureenv`, `rescueenv`, `textenv`) as the studies ran them, with a registry of the designs
  under the paper's names.
- Language-model client (Gemini API, OpenRouter, OpenAI-compatible servers) with a call cache and cost accounting;
  model-free policies for offline runs.
- Ten experiment scripts, (a) to (j), each with an offline smoke mode.
- The span-of-control law with the D(N) points of the paper's seven models.
- Episode viewer and a trace recorder for the bee, ant, bird and drone-rescue scenes; `record_rescue_stored` turns a
  stored rescue episode (for example one run by a language model) into a trace.
