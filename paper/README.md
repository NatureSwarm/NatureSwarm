# The scripts behind the paper

The full paper, main text and Methods followed by the Supplementary Information in one file: [`NatureSwarm_Zhu_et_al_2026.pdf`](NatureSwarm_Zhu_et_al_2026.pdf) (manuscript version 87, December 2026). The arXiv version will follow.

This folder holds the scripts that produced the results of the paper (Nature Machine Intelligence manuscript, version
84): the runners of every experiment, the analysis scripts that turn stored episodes into the paper's numbers, and the
scripts that draw the main-text figures. With the stored results (the data deposit), a reader can redraw every
main-text figure and rerun every experiment without the research repository.

| Path | Contents |
|---|---|
| `paper/figures/` | the main figure scripts (Figs 1 to 6) and every module they import (65 files) |
| `paper/runners/` | the runner of every experiment behind Figs 2 to 6, the Results and the Supplementary Notes, with the modules they import (84 files) |
| `paper/analysis/` | the analysis scripts: sections of the results ledger, study summaries, bootstrap and Holm tests, the law reanalysis, the checks on stored episodes and the generators of Supplementary Notes 28 to 34 (157 files) |
| `paper/_root.py` | `paper_root()`, `enter()`, `fig_out()`: where the scripts find the data and where figures go |
| `paper/data_manifest.tsv` | every data file the main figure scripts read, plus the results ledger and the study summaries: path under the data root, size in bytes, what needs it (1,416 files, 124.6 MB) |
| `paper/files.tsv` | every copied script, its path in the research repository, and why it is here (listed, or imported by which script) |

Each folder is self-contained. A module that a script imports is copied next to it, so some modules (for example
`nc_span_run.py`, `nature_style.py`) sit in more than one folder; the copies are identical.

## How the copies differ from the research code

The files were copied by `scripts/release_paper_scripts.py` of the research repository. They keep the research code
byte for byte, so the code paths are those that made the paper, except for these changes:

* Imports of the research packages point into this package: `from rescueenv.x import` reads
  `from natureswarm.rescueenv.x import` (also `natureenv`, `textenv`, `pandemicenv`, `surgeenv`), and `marsi.llm`
  reads `natureswarm.llm`. These are the rules of the package's own sync (`scripts/release_sync.py`).
* The repository root: `ROOT = Path(__file__).resolve().parents[1]` reads `ROOT = paper_root()`. The scripts read
  `ROOT / "experiments/..."`, `ROOT / "paper_nc/..."` and `ROOT / "paper_nmi/..."` under the data root, in the layout of
  the research repository. The note generators' own folder and the output folder of `experiments/law_r18` and
  `experiments/review_r14` scripts are the same folders under the data root.
* `sys.path.insert(0, str(ROOT))` inserts this package checkout, and `sys.path.insert(0, str(ROOT / "scripts"))` the
  script's own folder.
* One line after the module docstring, marked `[paper/_root.py]`, imports `paper/_root.py` and changes into the data
  root. The research scripts always ran from the repository root, and some of them use paths relative to the working
  directory (`experiments/...`). Relative paths that you give a runner (`--out experiments/nc/main`) are therefore
  taken from the data root, as in the scripts' own usage lines.
* Figures go to `fig_out()`: the `--outdir` of a figure script, else `$NATURESWARM_FIG_OUT`, else `paper/out`. A
  relative folder is taken from the directory you started in. A folder inside the data root is refused, so a figure
  script never writes into the deposit. (If this checkout lies inside the data root, as `release/NatureSwarm` does
  inside the research repository, only folders under `paper/` or outside the data root are accepted.)
* In comments and docstrings, paths of the research notes (`paper_nc/notes/`) read `registrations/`. In code they stay
  `paper_nc/notes/`: some runners read their registration from the data root.

The usage lines in the scripts' docstrings still name the research paths (`python3 scripts/r14_x2_run.py ...`). The
commands below give the paths of this folder.

## Setting up

1. Install the package from the repository root: `pip install -e .`. The figure and analysis scripts also need
   `matplotlib numpy pandas scipy statsmodels pypdf python-pptx lxml requests` (`pip install` them).
2. Programs: poppler (`pdftoppm`, `pdfinfo`, `pdftotext`) for Figs 1, 2 and 5; LibreOffice (`soffice`) for Fig. 1;
   tectonic for Fig. 5.
3. Data: unpack the deposit, which keeps the layout of the research repository (`experiments/`, `paper_nc/notes/`,
   `paper_nmi/sections/`, `paper_nmi/figures/table_icons/`). Either set `NATURESWARM_PAPER_ROOT=path/to/deposit` or
   unpack it at `paper/data` (the default). `paper/data_manifest.tsv` lists the files the main figures need.

All commands are typed from the repository root (the folder that holds `natureswarm/` and `paper/`). Below,
`$NATURESWARM_PAPER_ROOT` stands for the data root, and `out` for an output folder outside it.

## Redrawing the main figures

```
export NATURESWARM_PAPER_ROOT=path/to/deposit NATURE_FIG_STYLE=nmi
NATURESWARM_FIG_OUT=out python paper/figures/nature_fig1_overview.py         # Fig. 1 (no data; LibreOffice)
python paper/figures/nature_v44_fig_natureswarm.py --outdir out             # Fig. 2
python paper/figures/nature_v44_fig_scale.py --outdir out                   # Fig. 3
NATURE_FIG4_V50=1 python paper/figures/nature_v49_fig4.py --outdir out      # Fig. 4
NATURESWARM_FIG_OUT=out python paper/figures/nmi_fig5_ab.py                 # Fig. 5a,b
NATURESWARM_FIG_OUT=out python paper/figures/nature_v49_fig5.py --bottom    # Fig. 5c,d
NATURESWARM_FIG_OUT=out python paper/figures/nmi_fig5_compose.py            # Fig. 5: stacks the two parts (tectonic)
python paper/figures/nature_v44_fig_disrupt.py --outdir out                 # Fig. 6
```

Each writes `<name>_nmi.pdf` and a 300 dpi PNG: `nat_fig1_overview_main_nmi`, `nat_v44_fig_natureswarm_nmi`,
`nat_v44_fig_scale_nmi`, `nat_v50_fig_why_nmi`, `nat_v49_fig5_episode_nmi` (from `nat_v49_fig5_ab_nmi` and
`nat_v49_fig5_bottom_nmi`) and `nat_v44_fig_disrupt_nmi`. On 30 November 2026 these eight commands, run against the
research repository as the data root, drew PNGs identical pixel for pixel to the paper's figures. They make no model
call and need no API key. `nmi_fig5_compose.py` reads the two Fig. 5 parts from the same output folder, so give the
three Fig. 5 commands the same `NATURESWARM_FIG_OUT`.

Fig. 5a,b are drawn from `experiments/nc/fig5_cases/simple-32_s2.json`. `python paper/figures/nmi_fig5_ab.py --extract`
rebuilds that file by replaying two stored episodes from the call cache (`.cache/llm` under the data root, 12 GB).

## Rerunning experiments and analyses

* Model access: `GEMINI_API_KEY` for model names without a prefix (Gemini API), `OPENROUTER_API_KEY` for `or/...`
  models (OpenRouter), `VLLM_BASE_URL` for the self-hosted models (Qwen3 8B, Llama 3.1 8B, Mistral 7B, OLMo 2 7B).
  Every call costs money except on vLLM; the "Paid calls" columns below give what the paper's runs cost at list price.
* Runners write episodes, decision logs and a spend ledger (`spend.jsonl`) under the data root, in the folders the
  tables name, and skip episodes that already exist. Many pass the call cache `$NATURESWARM_PAPER_ROOT/.cache/llm`;
  with the deposited cache a finished episode replays without a new call.
* Run the no-call modes first: most runners have `dry` (rule-based episodes), `fake`, `plan` or `project` (episode
  counts and projected cost). `python paper/runners/<x>.py --help` lists the subcommands; the docstring at the top of
  each script describes them.
* Spending caps: most runners take `--cap`, `--max-spend` or `--max-usd` and stop before a block that would pass it.
* Registered studies check their registration before `run`: the registration (`paper_nc/notes/prereg_*.md` under the
  data root) must be committed in git with the line `Status: registered`. `r14_x2_run.py` and `r14_x3b_run.py` also
  check the SHA-256 of the frozen research files that the registration lists (for example `rescueenv/r14_x2.py`,
  `scripts/r14_x2_run.py`) under the data root. The runners with this check: `law_r18_l7_run`, `nc_batched_centre_run`,
  `nc_e1_onehop_run`, `nc_e3_run`, `nc_evo_economy_run`, `nc_evo_methods_run`, `nc_evo_methods2_run`,
  `nc_evo_methods3_run`, `nc_frontier_span_run`, `nc_realtime_crossing_run`, `nc_reviewer_checks_run`,
  `nc_span_theory_run`, `nc_span_theory2_run`, `nc_v30_p_cadence_run`, `nc_v30_p_concurrency_run`,
  `nc_v30_p_frontier_own_run` (also run by `r39_argon_board_run`), `nc_v30_p_search_power_run`, `nc_v41_adaptive_run`,
  `nc_v45_budget_matched_run`, `nc_v45_code_only_run`, `nc_v45_mosaic_loo_run`, `nc_v45_options_cadence_run`,
  `r14_x1_run`, `r14_x2_run`, `r14_x3_run`, `r14_x3b_run`, `r14_x4_run`.
* Analysis scripts write their results where the paper's figures read them: sections of
  `experiments/RESULTS_NC.md`, `summary.json` and `results.json` files of each study, and `.tex` files under
  `paper_nmi/`, all under the data root. Work on a copy of the deposit if you want to keep the original. Their
  supplementary figures go to `fig_out()`. Scripts that print a summary are redirected by hand, for example
  `python paper/analysis/pandemic_analyze_p6.py > "$NATURESWARM_PAPER_ROOT/experiments/pandemic/p6_summary.md"`.
* The two test beds' own grid runners are package modules: `python -m natureswarm.natureenv.run` and
  `python -m natureswarm.rescueenv.run`. They do not change into the data root, so give them an absolute `--out`
  under it.

Abbreviations in the tables: 2.5FL = Gemini 2.5 Flash-Lite, 3.1FL = Gemini 3.1 Flash-Lite, "3 smaller" = 2.5FL, 3.1FL
and gpt-oss 20B, Argon = Gemini 4 Argon, "2 Gemini" = 2.5FL and 3.1FL. Data paths are under the data root;
`nc/x` stands for `experiments/nc/x`, `r14/x` for `experiments/r14/x`, `pandemic/x` for `experiments/pandemic/x`.
"Ledger" is `experiments/RESULTS_NC.md`. US$ amounts are the paper's spend ledgers.

## Main-text figures

| Fig. | Panels and what they show | Figure script | Runner | Analysis | Data | Models | Paid calls |
|---|---|---|---|---|---|---|---|
| 1 | a-c: the collectives, the twelve designs, the test beds and NatureSwarm (schematic) | `paper/figures/nature_fig1_overview.py` (drawing primitives `make_fig_pptx.py`; python-pptx and LibreOffice) | none | none | none | none | No |
| 2 | a-c: the scene, a drone's record, who decides | `paper/figures/nature_v44_fig_natureswarm.py` | none | none | `paper_nmi/figures/table_icons/icon_{bee,ant,bird,wolf}.pdf` | none | No |
| 2 | d: victims rescued against team size 8-128 (coordinator, response-threshold drones, NatureSwarm, NatureSwarm with a coordinator, X-2); e: NatureSwarm with a coordinator minus the coordinator in four 8-drone missions (panels by `nature_v49_fig2.py`, `nature_v49_fig3.adaptive_panel_v25`) | as above | `python paper/runners/r14_x2_run.py run --stage 1` (std cells, 8 and 16 drones), then `--stage 2` (32 and 128 drones) | `python paper/analysis/r14_x2.py` | `r14/x2/episodes/span/<model>/<world>-<n>/{hierarchy,threshold2-v2,frozen,frozen-coord}/`, `r14/x2/episodes/std/<model>/rescue-*/{frozen-coord,hierarchy}/` | 2.5FL, 3.1FL (Gemini API) | Yes: X-2, 2,068 episodes, US$113.04 |
| 2 | f: Argon coordinator against 2.5FL teams and the message board, 128-1,024 drones, rescues and list price | as above (`nature_v49_fig2.to_1024`) | `python paper/runners/nc_frontier_span_run.py run --arms A,T --step 3`; `python paper/runners/r39_board_run.py run --part scale`, then `--part large` | `python paper/analysis/nc_frontier_span.py analyze --write`; `python paper/analysis/r39_board_analyze.py`; `python paper/analysis/nc_price_1024.py` | ledger "Where a frontier centre's span ends" and "Tokens, cost and spend"; `nc/frontier_span`; `nc/r39_board/summary.json` from `nc/r39_board/rescue` | Argon coordinator, 2.5FL | Yes: frontier span 110 episodes, US$246.06; message board ledger US$694.15 (all parts) |
| 2 | g: one recorded day, 256 Dallas counties, NatureSwarm; h: variant and all infections averted against 16-1,024 counties: NatureSwarm, state coordinator, detection program, message board (both by `nmi_fig2_row3.py`) | as above | `python paper/runners/pandemic_p6_run.py rules` (no model), then `run`; `python paper/runners/r39_board_run.py run --part pandemic` | `python paper/analysis/pandemic_analyze_p6.py` | `pandemic/p6/<model>/dallas-<n>/{swarm4,coordinator,detect,none}/s40[0-2].json`; `pandemic/r39/<model>/dallas-<n>/board-all/` | 2.5FL, 3.1FL; rule programs | Yes: P6 about US$160 (90 model episodes); board about US$486 of the message board ledger |
| 3 | a: NatureEnv score of six designs, 24 missions; c: score by model | `paper/figures/nature_v44_fig_scale.py` (panels by `nature_v49_fig2.py`, `nature_fig_natureenv.py`, `nature_fig2_span.py`) | `python -m natureswarm.natureenv.run --missions all --orgs main --models <model> --seeds 0,1,2 --out "$NATURESWARM_PAPER_ROOT/experiments/nc/main"` | `python paper/analysis/nc_analysis.py experiments/nc/main` | ledger "Main grid (experiments/nc/main)"; `nc/main` | 2.5FL, 3.1FL (Gemini API); gpt-oss 20B, Gemma 3 12B (OpenRouter); Qwen3 8B, Llama 3.1 8B, Mistral 7B, OLMo 2 7B (vLLM) | Yes: about US$73 with the MiMo replication |
| 3 | b: the same missions and two disrupted ones, five designs incl. NatureSwarm (network-wide) and the message board, new seeds | as above | `python paper/runners/nc_design_run.py run --env nature ...` (see its docstring) | `python paper/analysis/nc_design_confirm.py confirm` | ledger "Developed nature-inspired design" and "Confirmation scores"; `nc/design_dev`, `nc/design_confirm` | 2.5FL, 3.1FL, gpt-oss 20B, Gemma 3 12B | Yes: US$16.79 (development and confirmation) |
| 3 | d: prompt pages at 8, 32 and 128 drones; e: 41% against 79% at 128 drones | as above | `python paper/runners/nc_span_run.py run --models <model>`; `python paper/runners/nc_info_load_run.py d --models <model>` | `python paper/analysis/nc_span.py`; `python paper/analysis/nc_info_load.py --part d`; `python paper/analysis/nc_v39_table.py` | ledger "Span of control", "Information load", "v39: headline estimates"; `nc/span`, `nc/info_load` | 3 smaller | Yes: span 960 episodes, US$48.84 |
| 3 | f: per-model facets: coordinator, response-threshold drones, matched control, district coordinators, two-level coordinator, NatureSwarm default; Argon facet | as above | `nc_span_run.py run`; `nc_strong_checks_run.py span --sizes 8,32,128`; `nc_v30_p_cadence_run.py run`; `r28_district_coord_run.py run`; `r34_conf10_run.py`; `r39_gptoss_nsw_run.py`; `nc_v30_p_frontier_own_run.py run` (all in `paper/runners/`) | `nc_span.py`, `nc_strong_checks.py`, `nc_v30_p_cadence.py`, `r28_district_coord.py`, `nc_v30_p_frontier_own.py` (in `paper/analysis/`) | `nc/span/rescue/*/*/{hierarchy,hierarchy2}`; `nc/strong_checks/span/rescue/or_google_gemini-4-argon`; `nc/v30/P-cadence`; `nc/r28_district/episodes`; `nc/frontier_span/span/rescue/*/*/mosaic-11101-con-f10`; `nc/r34_conf10/rescue`; `nc/v30/P-frontier-own` | 3 smaller, Argon | Yes: P-cadence US$3.27; district US$2.78; default NatureSwarm US$8.25 and US$1.30 (gpt-oss); strong checks US$32.15; P-frontier-own US$63.90 |
| 4 | a: 2x2 of full or district options and every second step or every step | `NATURE_FIG4_V50=1 python paper/figures/nature_v49_fig4.py` (law row by `nmi_fig4_law_r18.py`) | `python paper/runners/nc_v45_options_cadence_run.py run --block 4500` | `python paper/analysis/nc_v45_options_cadence.py` | ledger "v45 S2: options x cadence factorial"; `nc/v45/options-x-cadence` | 3 smaller | Yes: 600 episodes, US$24.98 |
| 4 | b: rescues against prompt length, real and padded 8-drone teams | as above | `python paper/runners/nc_read_padding_run.py` (`replay`, `calibrate`, then the run subcommands of its docstring) | `python paper/analysis/nc_read_padding.py` | ledger "Reading without more to do: padding"; `nc/read_padding` | 3 smaller (Argon at the 128-drone length) | Yes: 120 episodes, US$9.35 |
| 4 | c: state-table coordinator, planner tool, greedy planner | as above | `python paper/runners/nc_centre_run.py run --arms A,B --models <model>`; `python paper/runners/nc_planner_tool_run.py run` | `python paper/analysis/nc_centre.py`; `python paper/analysis/nc_planner_tool.py` | ledger "Competent centres" and "A coordinator with a planner tool"; `nc/competent_centre`, `nc/planner_tool` | 3 smaller; the greedy planner uses no model | Yes: US$29.79 and US$1.11 |
| 4 | d: 128 drones: coordinator, token-matched (batches of 8), call-matched | as above | `python paper/runners/nc_v45_budget_matched_run.py run --stage A --block 4500`; `python paper/runners/nc_batched_centre_run.py run` | `python paper/analysis/nature_v59_sfig_cost.py` (writes `nc/v59/cost_performance.csv`); `nc_v45_budget_matched.py`, `nc_batched_centre.py` | `nc/v59/cost_performance.csv` from `nc/v45/budget-matched`, `nc/batched_centre` | 3 smaller | Yes: US$57.02 and US$4.89 |
| 4 | e: each model's coordinator against team size, the law fitted at 8-32 drones; f: predicted against observed for 17 larger teams and four new models (L7); g: loss per doubling against the rise in cross-district orders | as above | `nc_span_theory_run.py`, `nc_span_theory2_run.py`, `nc_reviewer_checks_run.py`, `nc_strong_checks_run.py`, `python paper/runners/law_r18_l7_run.py calibrate`, `predict --write`, `test`, `evaluate` | `python paper/analysis/b1_law_reanalysis.py` (uses `a2_fixed_comparator.py`); `python paper/analysis/nc_laws.py all` | `experiments/law_r18/b1_results.json`; `nc/laws/figure_data/span_predictions_by_candidate.csv`; `experiments/law_r18/l7/{evaluation_L7,predictions_L7}.json` from `law_r18/l7/span`; series from `nc/span`, `nc/strong_checks`, `nc/span_theory`, `nc/span_theory2`, `nc/reviewer_checks`, `nc/frontier_span` | 3 smaller, Argon, Gemini 3.6 Flash, Gemini 2.5 Flash, Llama 4 Maverick; L7: Gemini 3.5 Flash-Lite, 3.8 Flash, 4 Carbon, 4 Hydrogen | Yes: L7 294 episodes, US$329.22; panel g uses stored episodes only |
| 5 | a: coordinator call at time step 18, 32 drones; b: a NatureSwarm drone (no fading) at time step 37 | `paper/figures/nmi_fig5_ab.py`, composed by `nmi_fig5_compose.py` | `python paper/runners/nc_span_run.py run`; `python paper/runners/nc_info_load_run.py d` | `python paper/figures/nmi_fig5_ab.py --extract` (cache replay) | `nc/fig5_cases/simple-32_s2.json` from `nc/span/rescue/gemini-2.5-flash-lite/simple-32/hierarchy/s2.json` and `nc/info_load/span/rescue/gemini-2.5-flash-lite/simple-32/mosaic-11101-con-f0/s2.json` | 2.5FL | No for the figure; the stored runs were part of the span and information-load studies |
| 5 | c: genomes by generation, seven populations of ten; d: 64 drones on new seeds, network-wide and neighbour sharing, tokens per call | `paper/figures/nature_v49_fig5.py --bottom` | `python paper/runners/nc_evo_regimes_run.py evolve --regimes R0,R1,R2`, then `heldout --model gemini-2.5-flash-lite`; `nc_strong_checks_run.py evolve --lines 2` | `python paper/analysis/nc_evo_regimes.py`; `python paper/analysis/nc_strong_checks.py` | ledger "Evolution across regimes" (and "Robustness checks", check B); `nc/evo_regimes`, `nc/strong_checks` | 2.5FL (3.1FL population) | Yes: 1,398 episodes, US$28.07 |
| 6 | a: five disruption cards, network-wide NatureSwarm minus the coordinator; open diamonds: default setting on new seeds | `paper/figures/nature_v44_fig_disrupt.py` (panels by `nature_v49_fig3.py`) | `python paper/runners/nc_design_run.py run ...`; `python paper/runners/nc_e1_onehop_run.py run --part A` | `python paper/analysis/nc_design_confirm.py confirm`; `python paper/analysis/nc_e1_onehop.py` | `nc/design_confirm/v49_fig3_hub_cells.json` (recomputed from `nc/main`, `nc/targeted`, `nc/design_dev`, `nc/design_confirm`, `nc/rescue_robust` if absent); ledger "Pre-registered primary outcomes"; `nc/e1_onehop/summary.json` | 2.5FL, 3.1FL, gpt-oss 20B, Gemma 3 12B | Yes: E1 297 episodes, US$12.65 |
| 6 | b: score change of 15 designs under each disruption, decoy share, coordinator rank | as above (`nature_figs_centre_mosaic.py`, `nature_fig_fragile.py`) | `python -m natureswarm.rescueenv.run --missions robust --orgs main,variants ... --out "$NATURESWARM_PAPER_ROOT/experiments/nc/rescue_robust"`; `nc_targeted_run.py run --part A`/`B`; `nc_realistic_run.py run`; `nc_fig3c_fill_run.py run`; `nc_reviewer_checks_run.py`; `r39_board_run.py run --part disrupt` | `rescue_robustness.py`, `nc_targeted.py`, `nc_realistic.py`, `nc_info_load.py`, `nc_reviewer_checks.py`, `nc_fig3c_fill.py`, `note30.py`, `r39_board_analyze.py` (in `paper/analysis/`) | ledger sections of `nc/rescue_robust`, `nc/targeted`, `nc/info_load`, `nc/realistic`, `nc/reviewer_checks`; `nc/fig3c_fill/cells.json`; `paper_nmi/sections/supp_note30_review_r28.tex`; `nc/r39_board/summary.json` | 3 smaller, Argon coordinator | Yes (see the studies); `fig3c_fill` US$0 (call cache) |
| 6 | c: score change under slow lossy links against the share of time waiting | as above | `python paper/runners/nc_realistic_run.py run` | `python paper/analysis/nc_realistic.py` | ledger "Realistic-constraint worlds"; `nc/realistic` | 2.5FL, 3.1FL (gpt-oss 20B, Argon coordinator) | Yes: US$37.94 |
| 6 | d: real time, Argon coordinator and two-level coordinator against decentralized teams, law band; open markers: cap of four calls in flight | as above | `python paper/runners/nc_realtime_crossing_run.py run --step K`; `python paper/runners/nc_v45_concurrency_argon_run.py run --stage all` | `python paper/analysis/nc_realtime_crossing.py analyze --write`; `python paper/analysis/nc_laws.py all`; `python paper/analysis/nc_v45_concurrency_argon.py` | ledger "When a frontier centre loses in real time" and "v45 S1"; `nc/realtime_crossing/figure_data.csv`; `nc/laws/{predictions_realtime.json,rt_pairs.csv,rt_wait_cells.csv,time_law.json}`; `paper_nc/notes/law_predictions_realtime.md`; `nc/v45/concurrency-argon-mosaic/results.json` | Argon (coordinator and NatureSwarm), 2.5FL drones | Yes: 342 episodes, US$174.86; cap 48 episodes, US$61.07 |
| 6 | e: rescued by time step under a silent base station | as above | `python paper/runners/nc_evo_regimes_run.py heldout --model <model>` | `python paper/analysis/nc_evo_regimes.py` | `nc/evo_regimes/episodes/<model>/{R0,R2}/<design>/s20[0-9].json` | 2.5FL, 3.1FL | Yes (part of the evolution study above) |

## Supplementary Notes

Runner and analysis names refer to `paper/runners/<name>.py` and `paper/analysis/<name>.py`; run them as
`python paper/runners/<name>.py <subcommand>`. For Notes 11, 14, 20 and 28 to 34 the second column names first the
generator that writes the Note's `.tex` file or its tables from stored results (`python paper/analysis/<generator>.py`);
the other Notes were written from the analyses listed.

| Note | Title | Generator / analysis | Runners | Data | Models | Paid calls |
|---|---|---|---|---|---|---|
| 1 | Pre-registration and departures | none (text) | none | `paper_nc/notes/prereg_*.md`; `spend.jsonl` of each study | none | No |
| 2 | The coordinator in small teams | `nc_analysis`, `nc_design_confirm`, `rescue_analysis`, `nc_strong_model` | `python -m natureswarm.natureenv.run`, `python -m natureswarm.rescueenv.run`, `nc_design_run` | `nc/main`, `nc/design_confirm`, `nc/rescue_main`, `nc/rescue_robust`; ledger "Stronger model replication" | 8 models; MiMo-V2.6-Pro (OpenRouter) | Yes |
| 3 | A centre's span of control in detail | `nc_span`, `nc_v45_options_cadence` | `nc_span_run`, `nc_v45_options_cadence_run` | `nc/span`, `nc/v45/options-x-cadence` | 3 smaller | Yes: US$48.84 and US$24.98 |
| 4 | Reading and bookkeeping in detail | `nc_read_padding` | `nc_read_padding_run` | `nc/read_padding` | 3 smaller, Argon | Yes: US$9.35 |
| 5 | A coordinator called once per batch of eight | `nc_batched_centre` | `nc_batched_centre_run` | `nc/batched_centre` | 3 smaller | Yes: US$4.89 |
| 6 | Coupled districts and the text task | `nc_coupled`, `nc_coupled_tool`, `nc_v50_coupled_mosaic`, `nc_shared_area`, `nc_text`, `nc_text_clean`, `nc_v50_law_text` | `nc_coupled_run`, `nc_coupled_tool_run`, `nc_v50_coupled_mosaic_run`, `nc_shared_area_run`, `nc_text_run`, `nc_text_clean_run` | `nc/coupled`, `nc/coupled_tool`, `nc/v50/mosaic-coupled-districts`, `nc/shared_area`, `nc/text_task`, `nc/text_task_clean`, `nc/v50/law-text-task` | 3 smaller, Argon | Yes: coupled US$40.13; v50 S6 US$72.26; shared area about US$16.5; text task US$14.90 and US$13.25 |
| 7 | A single centre under failures | `nc_reviewer_checks`, `nc_round3_controls` (also its runner), `nc_v45_code_only`, `nc_realistic` | `nc_reviewer_checks_run`, `nc_v45_code_only_run`, `nc_realistic_run` | `nc/reviewer_checks`, `nc/round3_controls`, `nc/v45/code-only-baseline`, `nc/realistic` | none (greedy planner, programs), 2.5FL, Argon | Partly |
| 8 | NatureSwarm and the router | `nc_design_confirm`, `nc_router`, `nc_v45_mosaic_loo`, `nc_v45_code_only`, `nc_v41_adaptive`, `nc_v50_adaptive_sens` | `nc_design_run`, `nc_router_run`, `nc_v45_mosaic_loo_run`, `nc_v45_code_only_run`, `nc_v41_adaptive_run`, `nc_v50_adaptive_sens_run` | `nc/design_dev`, `nc/design_confirm`, `nc/router_dev`, `nc/router_confirm`, `nc/router_evo`, `nc/v45/mosaic-loo`, `nc/v45/code-only-baseline`, `nc/v41/adaptive_mosaic` | 2.5FL, gpt-oss 20B | Yes: module removal US$19.06; v41 US$14.82 |
| 9 | Team evolution and search methods | `nc_evo_regimes`, `nc_v30_p_search_power`, `nc_evo_methods`, `nc_evo_methods2`, `nc_evo_methods3`, `nc_v50_search_space`, `nc_evo_span` | `nc_evo_regimes_run`, `nc_v30_p_search_power_run`, `nc_evo_methods_run`, `nc_evo_methods2_run`, `nc_evo_methods3_run`, `nc_evo_economy_run`, `nc_v50_search_space_run`, `nc_evo_span_run` | `nc/evo_regimes`, `nc/v30/P-search-power`, `nc/evo_methods`, `nc/evo_methods2`, `nc/evo_methods3`, `nc/evo_methods4`, `nc/v50/search-space-baseline`, `nc/evo_span` | 2.5FL; Argon as operator (search methods) and coordinator (`evo_span`) | Yes: US$28.07, US$52.74, US$22.80; search methods about US$790; `evo_span` US$43.85 |
| 10 | Levels of selection | `nc_levels`, `nc_levels_costly` | `nc_levels_run`, `nc_levels_costly_run` | `nc/levels`, `nc/levels_costly` | 2.5FL | Yes: US$32.58 and US$27.08 |
| 11 | Laws of span of control, time and selection | `nmi_si_note11_r18` (the round-18 part), `nc_laws`, `nc_realtime_crossing`, `b1_law_reanalysis`, `b2_forms_and_shared`, `a2_fixed_comparator` | `nc_span_theory_run`, `nc_span_theory2_run`, `nc_frontier_span_run`, `nc_realtime_crossing_run`, `law_r18_l7_run`, `nc_shared_area_run` | `nc/laws`, `nc/span_theory`, `nc/span_theory2`, `nc/frontier_span`, `nc/realtime_crossing`, `experiments/law_r18`, `experiments/law_r18/l7`, `nc/shared_area` | 9 models and the four L7 models | Yes: L7 US$329.22 (other studies above) |
| 12 | Scope of the study | none (text) | none | none | none | No |
| 13 | Existing benchmarks and multi-agent methods | none (text) | none | none | none | No |
| 14 | Completing the disruption table of Fig. 6b | `nc_fig3c_fill` (writes `nc/fig3c_fill/note15.tex`) | `nc_fig3c_fill_run dry`, then `run` | `nc/fig3c_fill` | Argon | No: US$0 (call cache) |
| 15 | Price of an episode, 128-1,024 drones | `nc_price_1024` | `nc_frontier_span_run` | `nc/frontier_span` | Argon, 2.5FL | Yes: US$246.06 (frontier span) |
| 16 | NatureSwarm with a coordinator under a second model | `nc_adaptive_m2` | `nc_adaptive_m2_run run --phase 1`, then `--phase 2` | `nc/adaptive_m2` | 3.1FL | Yes: US$10.06 |
| 17 | Harder held-out missions in NatureEnv | `nc_hard_analyse` | `nc_hard_run --max-usd 30` | `nc/hard` | 2.5FL, 3.1FL, gpt-oss 20B, Gemma 3 12B | Yes: US$3.76 |
| 18 | NatureSwarm under disruptions and slow links (E1) | `nc_e1_onehop` | `nc_e1_onehop_run run --part A`, `--part B` | `nc/e1_onehop` | 2 Gemini | Yes: US$12.65 |
| 19 | Coordinator leases on missions that change (E3) | `nc_e3` | `nc_e2_dev_run dev`, `nc_e3_run run --phase 1`, `--phase 2` | `nc/e2_dev`, `nc/e3` | Argon base station, 2.5FL drones | Yes: US$59.91 (development US$25.22) |
| 20 | PandemicEnv, every study | `pandemic_supp_note20 OUTDIR`; `pandemic_analyze`, `pandemic_analyze_main`, `pandemic_analyze_p3`, `pandemic_analyze_p4`, `pandemic_analyze_p5`, `pandemic_secondary` | `pandemic_run calibrate`, `rules`, `run --stage p1` (to `p5`) | `pandemic/p1`, `pandemic/p2-*`, `pandemic/p3`, `pandemic/p4`, `pandemic/p5`, `pandemic/*_summary.*` | 2.5FL, 3.1FL, Argon (P1) | Yes: P1 about US$292; P5 about US$86 |
| 21 | Settings of NatureSwarm by study | none (hand-written table) | none | none | none | No |
| 22 | Checks on stored episodes | `a1_orders`, `a2_fixed_comparator`, `a5_neutral` | none (stored episodes) | `experiments/review_r14/*_results.json` and `*_summary.md` | none | No |
| 23 | NatureSwarm against the strongest central designs (X-1) | `r14_x1` | `r14_x1_run run` | `r14/x1` | 2 Gemini | Yes: US$121.99 |
| 24 | One fixed setting of NatureSwarm and parameter sensitivity (X-2) | `r14_x2` | `r14_x2_run run --stage 1`, `--stage 2` | `r14/x2` | 2 Gemini | Yes: US$113.04 |
| 25 | A reversible switch (X-3) | `r14_x3`, `r14_x3b` | `r14_x3_dev`, `r14_x3_run run --phase 1`, `--phase 2`, `r14_x3b_run run --phase 1`, `--phase 2` | `r14/x3` | 2 Gemini (Argon smoke test) | Yes: US$71.02 |
| 26 | Main comparisons on new seeds (X-4) | `r14_x4` | `r14_x4_run run --registration-approved --part all` | `r14/x4` | 2 Gemini, Argon | Yes: US$93.87 |
| 27 | Real-time lead under other timing settings (X-5) | `r14_x5` | `r14_x5_run` (`plan`, `dry`, then the run subcommands of its docstring) | `r14/x5` | Argon, 2.5FL | Yes: US$38.53 |
| 28 | Full reports behind the Results | `make_note28` (reads `paper_nmi/notes/round23/draft_results.json`) | the studies above | the studies above | none | No |
| 29 | How fast the teams rescued victims | `completion_time` | none (stored episodes) | `nc/span`, `nc/info_load/span`, `nc/realtime_crossing/main` | none | No |
| 30 | Split coordinators, default NatureSwarm, hospital transfers | `note30`, `r28_district_coord`, `nc_centre`, `surge_analyze --stage pilot`, `--stage span` | `r28_district_coord_run run`, `nc_centre_run`, `surge_run run --stage pilot` (and the later stages of its docstring) | `nc/r28_district`, `nc/competent_centre`, `nc/v41/adaptive_mosaic`, `nc/adaptive_m2`, `nc/realistic`, `experiments/surge` | 2 Gemini, gpt-oss 20B; Argon (SurgeEnv) | Yes: district US$2.78; SurgeEnv about US$34 |
| 31 | Real time in one area whose victims grow | `note31`, `r29_rt_shared` | `r29_rt_shared_run run --size <n>` | `nc/r29_rt_shared` | Argon, 2.5FL | Yes: 112 episodes, US$72.54 |
| 32 | General alerts by case load in PandemicEnv | `note32`, `note32_search`, `note34` (controls part), `pandemic_analyze_p6`, `pandemic_r34_analyze` | `pandemic_dev12_run run`, `pandemic_dev13_run proxy`, `run`; `pandemic_p6_run rules`, `run`; `pandemic_search_r32 run`, `summary`; `pandemic_r34_run rules`, `run`, `rules-c`, `run-c` | `pandemic/dev12`, `pandemic/dev13`, `pandemic/p6`, `pandemic/r32_search`, `pandemic/r34` | 2 Gemini; the mechanism search uses rule programs only | Yes: development rounds about US$13 and US$61; P6 about US$160; controls about US$35; search no |
| 33 | Spans kept small, wider evolution, auction, default NatureSwarm | `note34` (rescue part), `r34_evo2_analyze`, `r34_auction_analyze`, `nc_v45_concurrency_argon` | `r28_district_coord_run`, `r34_conf10_run`, `r39_gptoss_nsw_run`, `nc_v45_concurrency_argon_run`, `r34_evo2_run evolve`, `heldout`, `r34_auction_run` | `nc/r28_district`, `nc/span`, `nc/r34_conf10`, `nc/e1_onehop`, `nc/v45/concurrency-argon-mosaic`, `nc/evo_regimes2`, `nc/r34_auction` | 2 Gemini, gpt-oss 20B, Argon; the auction uses no model | Yes: US$8.25 and US$1.30; cap US$61.07; wider evolution US$11.62; auction no |
| 34 | A message board without a central organizer | `note39`, `r39_board_analyze` | `r39_board_run run --part scale`, `large`, `disrupt`, `capped`, `pandemic`; `r39_argon_board_run run` | `nc/r39_board/{rescue,disrupt,pandemic,argon}`, `nc/r39_board/summary.json`, `pandemic/r39` | 2.5FL, 3.1FL, Argon | Yes: US$694.15 and US$186.86 (Argon) |

## Regenerating this folder

From the research repository: `python3 scripts/release_paper_scripts.py --write` copies the scripts again, and
`python3 scripts/release_paper_scripts.py --manifest` redraws the main figures under an audit hook (reads logged,
writes outside a temporary folder and network connections refused) and rewrites `data_manifest.tsv`.
