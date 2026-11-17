# Changelog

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
