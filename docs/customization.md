# Customization

How to add a design, a mission or a model back end. Each recipe is three steps, and each is exercised by
`tests/test_customization.py`.

| To add | Step 1 | Step 2 | Step 3 |
|---|---|---|---|
| **a design** (a variant of a mechanism) | register its switches: `ORGS["flock-5"] = Org("flock-5", "flock", neighbours=5)` in `natureswarm/natureenv/common.py`, and `RescueOrg(...)` in `natureswarm/rescueenv/orgs.py` | give it a paper name: add a `Design(...)` to `DESIGNS` in `natureswarm/designs.py` | run it: `natureswarm run natureenv --mission migrate-f30-hawks --design flock-5` |
| **a mission** | RescueEnv: add a `RescueConfig` to `ROBUST_MISSIONS` in `natureswarm/rescueenv/missions.py`. NatureEnv: add `(family, config)` to `MISSIONS` in `natureswarm/natureenv/missions.py` | choose what differs from an existing mission by its fields (silence of the base, radio range, false reports, cavities, drift, ...) | run it: `natureswarm run rescue --mission rescue-basefail-long --design natureswarm` |
| **a model back end** | an OpenAI-compatible server needs no code: `export VLLM_BASE_URL=http://host:8000/v1` | name the model `vllm/<served name>`; add its price to `PRICES_PER_M` (`natureswarm/llm.py`) and, for simulated time, its speed to `CALL_SPEEDS` (`natureswarm/engine.py`) | run it: `natureswarm run rescue --design natureswarm --model vllm/<served name>` |

## A design

A design is the answer to two questions: whom an agent hears from, and who decides. In the code these are the
switches of an `Org` (NatureEnv) or a `RescueOrg` (RescueEnv); the field comments in both classes say what each
switch does (number of neighbours seen, evaporation of marks, quorum, stop signals, ...).

```python
# natureswarm/natureenv/common.py
ORGS["flock-5"] = Org("flock-5", "flock", neighbours=5)
# natureswarm/rescueenv/orgs.py
ORGS["flock-5"] = RescueOrg("flock-5", "flock", neighbours=5)
# natureswarm/designs.py, in DESIGNS
Design("flock-5", "flock, five neighbours", "bird flocks", "each agent sees its five nearest neighbours",
       natureenv="flock-5", mission="flock-5", districts="flock-5"),
```

`natureswarm designs` then lists it, and `natureswarm run`, the Python API and the `--designs` option of every
experiment accept its name. In the district worlds the base class runs variants of the kinds `solitary`, `bee`,
`hierarchy`, `flock` and `broadcast`.

NatureSwarm's own variants need no registration: `natureswarm.designs.without(design, modules)` and `--without`
switch modules off ([`evaluation.md`](evaluation.md), section 4). In the code a variant is named
`mosaic-<five module bits>-<con|net>-f<fade>`, and any such name is accepted as a design in RescueEnv.

A mechanism of a new kind, with its own prompt text and its own exchange between agents, is a mission class. Two
examples to start from: `natureswarm/natureenv/hard.py` (mission classes derived from the standard ones, with the
policy for model-free runs next to them) and `MosaicRescue` in `natureswarm/rescueenv/evo_regimes.py` (NatureSwarm's
record with relay and fading).

## A mission

```python
# natureswarm/rescueenv/missions.py, in ROBUST_MISSIONS: the base is silent from time step 10 to 54
"rescue-basefail-long": RescueConfig("rescue-basefail-long", "robust", world="rescue-clustered", base_down=(10, 55)),
# natureswarm/natureenv/missions.py: six cavities of fixed quality
MISSIONS["nest-k6-static"] = ("nest", NestConfig("nest-k6-static", k_sites=6, drift="static"))
```

A world is fixed by the mission and the seed, so a new mission is comparable across designs from its first run. The
fields of `RescueConfig` (`natureswarm/rescueenv/mission.py`), `NestConfig`, `ForageConfig` and `MigrateConfig`
(`natureswarm/natureenv/`) are commented one by one. To put a mission into an experiment, add its name to the
experiment's file in `configs/` or pass `--missions`.

To draw a new kind of world in the viewer, write frames in the trace format ([`trace_schema.md`](trace_schema.md));
the player draws the scenes `bees`, `ants`, `birds`, `forage`, `maze` and `rescue`.

## A model back end

The client (`natureswarm/llm.py`) chooses the back end from the model name:

| Model name | Back end | Setting |
|---|---|---|
| no prefix (`gemini-2.5-flash-lite`) | Gemini API | `GEMINI_API_KEY` |
| `or/<provider>/<model>` | OpenRouter | `OPENROUTER_API_KEY` |
| `vllm/<served name>` | any server with the OpenAI chat-completions interface (vLLM, llama.cpp, a gateway) | `VLLM_BASE_URL`, `VLLM_API_KEY` if the server asks |

Every back end shares the cache, the retry logic, the token accounting and `--max-spend`. A model without an entry
in `PRICES_PER_M` is priced at zero, and a model without a registered speed is timed as Gemini 2.5 Flash-Lite in
simulated time. For an interface of another kind, pass your own client: any object with
`generate(model, user, system=None, *, temperature, seed, max_output_tokens, ...)` that returns an `LLMResponse` can
be given as `client=` to `run_rescue`, `run_natureenv` and `make_engine` (`FakeLLM` in the same file is the
smallest example).

## An experiment

An experiment is a list of jobs and a function that runs one job (`natureswarm/experiments/common.py`). Copy the
shortest one, `natureswarm/experiments/natureenv_hard.py`, add a settings file `configs/<name>.json`, a line in
`EXPERIMENTS` (`natureswarm/experiments/__init__.py`) and a launcher in `scripts/`. `tests/test_configs.py` then
checks the settings file, and `natureswarm report` reads its results.
