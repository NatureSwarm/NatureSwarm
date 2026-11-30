# Models, sampling settings, seeds and costs

The values in this file are those of the paper's runs (November 2026). They are recorded here so that a rerun can
match them; check each provider's current catalogue and prices before starting.

## Models

Identifiers as passed to `natureswarm.llm.LLMClient` (`or/` = OpenRouter, `vllm/` = an OpenAI-compatible server,
no prefix = Gemini API).

| Model | Identifier | Route | Used for |
|---|---|---|---|
| Gemini 2.5 Flash-Lite | `gemini-2.5-flash-lite` | Gemini API | every grid; one of the three smaller models |
| Gemini 3.1 Flash-Lite | `gemini-3.1-flash-lite` | Gemini API | every grid; one of the three smaller models |
| gpt-oss 20B | `or/openai/gpt-oss-20b` | OpenRouter | every grid; one of the three smaller models (low reasoning effort) |
| Gemma 3 12B | `or/google/gemma-3-12b-it` | OpenRouter | NatureEnv and RescueEnv main grids; NatureSwarm's confirmation |
| Qwen3 8B | `vllm/qwen3-8b` | self-hosted (vLLM 0.32, thinking disabled) | NatureEnv main grid |
| Llama 3.1 8B Instruct | `vllm/llama3.1-8b` | self-hosted | NatureEnv main grid |
| OLMo 2 7B Instruct | `vllm/olmo2-7b` | self-hosted | NatureEnv main grid |
| Mistral 7B Instruct v0.3 | `vllm/mistral-7b` | self-hosted | NatureEnv main grid |
| MiMo-V2.6-Pro | `or/xiaomi/mimo-v2.6-pro` | OpenRouter | replication of both main grids |
| Gemini 4 Argon | `gemini-4-argon`; `or/google/gemini-4-argon` | Gemini API and OpenRouter | the frontier model: coordinator with 8 to 1,024 drones, real time, text task |
| Gemini 3.6 Flash | `or/google/gemini-3.6-flash` | OpenRouter | span law, first out-of-sample test |
| Gemini 2.5 Flash | `or/google/gemini-2.5-flash` | OpenRouter | span law, second out-of-sample test |
| Llama 4 Maverick | `or/meta-llama/llama-4-maverick` | OpenRouter | span law, second out-of-sample test |
| Mistral Medium 3.1, gpt-oss 120B | `or/mistralai/mistral-medium-3.1`, `or/openai/gpt-oss-120b` | OpenRouter | span law, calibrated only |

The self-hosted models ran with vLLM on one GPU each with 4,096 tokens of context. For `vllm/<name>` set
`VLLM_BASE_URL` to the server's `/v1` address; the name after the prefix is the model name sent to the server.

## Sampling settings

| Setting | Value | Where |
|---|---|---|
| Temperature | 0.7 for every agent call | `natureswarm/engine.py` |
| Seed of a call | derived from the episode seed, the agent and the time step | `natureenv/common.py` (`DecisionEngine`) |
| Reply budget, NatureEnv | 350 output tokens (coordinators 600, raised with the colony in the scaling studies) | `engine.py`, `natureenv/common.py` |
| Reply budget, RescueEnv | 700 output tokens; drones of reasoning models 2,000 | `engine.py`, `rescueenv/run.py` |
| Reply budget, coordinators in district worlds | at least 2,000 tokens plus 40 per idle drone ordered | `rescueenv/span.py` |
| Reply budget, Gemini 4 Argon | 32,768 tokens (its output limit) in the studies with 128 to 1,024 drones and in real time | `--frontier-budget`, `engine.FRONTIER_REPLY_BUDGET` |
| Reply budget, text task | 2,000 tokens plus 150 per case answered in the call (Argon: 8,000 plus 150) | `textenv/team.py` |
| Reasoning | gpt-oss: low effort; Gemini 2.5 Flash-Lite: no thinking in RescueEnv and the text task; other models: their default | `engine.default_thinking` |
| Call cache | every call is stored by its full request and replayed | `llm.py` |

## Reply format and unreadable replies

Agents end every reply with one labelled line per requested quantity (`RATING: 7`, `DECISION: 3`), and the parser
reads the last occurrence of each label, clamping ratings and signals to 0 to 10. Without a decision label it takes
the last option number in the final 200 characters. A reply with no valid option falls back to staying, resting or
holding position, and an agent whose coordinator order cannot be read stays or rests; in RescueEnv a drone in the
field then returns to base. Each record counts these cases (`llm.parse_failures`, `llm.fallback_parses`,
`result.counts.unread_orders`). Code: `natureenv/common.py` (`parse_decision`, `parse_orders`).

## Seeds

A seed fixes the habitat or world for every design and model.

| Study | Seeds |
|---|---|
| Main grids | 0-2 |
| Growing teams (district worlds) | 0-2 in both worlds |
| Targeted NatureEnv missions | 0-5 |
| RescueEnv robustness missions | 0-4 with 8 drones, 0-2 at larger scale |
| NatureSwarm confirmation | 3-5 for the development models, 0-2 for the two models not used in development |
| NatureSwarm with a coordinator (earlier setting) | 600-602 in district worlds, 600-605 in the 8-drone missions |
| Coupled districts | 0-2; NatureSwarm on new seeds 5010-5014 |
| Real-time study | 0-3 |
| Whole-team evolution | fresh training seeds per generation; held-out seeds 200-209 (200-204 with 64 drones) |
| Text task | task instances 0-5 |

## Prices and call speeds

List prices in US$ per million input and output tokens, as recorded when the runs were made (`PRICES_PER_M` in
`natureswarm/llm.py`): Gemini 2.5 Flash-Lite 0.10 and 0.40; Gemini 3.1 Flash-Lite 0.25 and 1.50; gpt-oss 20B 0.018 and
0.09; Gemma 3 12B 0.05 and 0.15; Gemini 4 Argon 2 and 10 (not in the table of the client; OpenRouter reports the cost
of each call, and through the Gemini API the client prices an unlisted model at zero, so add its price to
`PRICES_PER_M` before budgeting). Self-hosted models are priced at zero. Reasoning tokens count as output.

Call speeds used in simulated time (overhead in seconds, prompt tokens per second, output tokens per second), from
median regressions on the studies' own uncached calls: Gemini 2.5 Flash-Lite 0.47, 18,300, 324; Gemini 3.1 Flash-Lite
0.79, 18,300, 358; gpt-oss 20B 0.53, 18,300, 113; Gemini 4 Argon 2.78, 18,300, 86 (`natureenv/realtime.py`,
`natureswarm/engine.py`).

## Costs of the original studies

`REPRODUCE.md` gives the episodes and the API spend of each study next to its figure. The studies ran under
registered budget caps with cut rules that removed seeds or cells before they ran.
