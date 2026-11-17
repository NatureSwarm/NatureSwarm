"""Decision engines with the settings of the paper's runs.

``make_engine(model, seed, env)`` returns the engine that plays every decision of an episode:

* ``model="classic"`` (the default of every example and smoke test): no language model. Each prompt is answered by
  the model-free policy written for it (``natureswarm.policies``). Nothing is sent over the network and no key is
  needed.
* any other name: a language model reached through ``natureswarm.llm.LLMClient``. Names without a prefix go to the
  Gemini API (``gemini-2.5-flash-lite``), ``or/...`` to OpenRouter (``or/openai/gpt-oss-20b``) and ``vllm/...`` to an
  OpenAI-compatible server. Keys are read from the environment (see the README).

Settings of the paper's runs (docs/methods/seeds_and_budgets.md of the research repository; the same values are in the
runners of the studies): agents sample at temperature 0.7; replies may use up to 350 output tokens in NatureEnv and
700 in RescueEnv, and the drones of reasoning models receive 2,000; gpt-oss runs at low reasoning effort, Gemini 2.5
Flash-Lite is asked for no thinking in RescueEnv and the text task, and other models keep their default; the seed of
every call derives from the episode seed, the agent and the time step. Coordinators' reply budgets grow with the
team inside the mission code.
"""
from __future__ import annotations

import os
from typing import Optional

from .natureenv.common import DecisionEngine
from .natureenv.realtime import SPEEDS, Constraints, TimedEngine
from .policies import OfflinePolicy
from .rescueenv.run import MAX_OUTPUT, thinking_for

CLASSIC = "classic"
OFFLINE_NAMES = (CLASSIC, "offline", "rule", "planner")     # "planner": designs that make no call at all
REPLY_BUDGET = {"natureenv": 350, "rescueenv": MAX_OUTPUT}       # the text task sets its budget per call
REASONING_DRONE_BUDGET = 2000         # drones of reasoning models (docs/methods/seeds_and_budgets.md)
FRONTIER_REPLY_BUDGET = 32768         # Gemini 4 Argon in the frontier-span and real-time studies (its output limit)
TEMPERATURE = 0.7

# call speeds registered for the real-time study: (overhead in s, prompt tokens per s, output tokens per s)
ARGON = "gemini-4-argon"
ARGON_SPEED = (2.78, 18300.0, 86.0)
CALL_SPEEDS = dict(SPEEDS)
CALL_SPEEDS[ARGON] = ARGON_SPEED
CALL_SPEEDS["or/google/gemini-4-argon"] = ARGON_SPEED


def is_offline(model: str) -> bool:
    return model in OFFLINE_NAMES


def default_thinking(model: str, env: str):
    """The reasoning setting of the paper's runs for this model and test bed (None = the model's default)."""
    if env == "natureenv":
        return "low" if "gpt-oss" in model else None
    return thinking_for(model)


def make_client(models, concurrency: int = 48, timeout_s: float = 180.0, max_retries: int = 10,
                cache_dir: Optional[str] = None):
    """An ``LLMClient`` for the given model names, or None when every model is the model-free policy.

    The cache directory is ``$NATURESWARM_CACHE`` or ``.cache/llm`` under the working directory. A Gemini key is
    needed only when a model without a prefix is used.
    """
    models = [models] if isinstance(models, str) else list(models)
    if all(is_offline(m) for m in models):
        return None
    from .llm import LLMClient
    native = any(not is_offline(m) and not m.startswith(("or/", "vllm/")) for m in models)
    key = None if native else "unused-no-gemini-model"
    cache = cache_dir or os.environ.get("NATURESWARM_CACHE") or ".cache/llm"
    return LLMClient(api_key=key, cache_dir=cache, max_concurrency=concurrency, timeout_s=timeout_s,
                     max_retries=max_retries)


def make_engine(model: str = CLASSIC, seed: int = 0, env: str = "rescueenv", client=None, policy=None,
                max_output_tokens: Optional[int] = None, thinking="auto", workers: int = 32,
                constraints: Optional[Constraints] = None, temperature: float = TEMPERATURE):
    """The engine of one episode.

    env: natureenv or rescueenv (selects the reply budget and the reasoning rule of the paper's runs).
    client: an ``LLMClient`` shared by many episodes (``make_client``); created on demand when omitted.
    policy: a model-free policy to use instead of the default ``OfflinePolicy`` when the model is "classic".
    constraints: a ``Constraints`` object for simulated time and the mesh radio; the engine then also records each
    call's simulated latency. With the model-free policy, call times are those measured for Gemini 2.5 Flash-Lite.
    """
    budget = max_output_tokens or REPLY_BUDGET[env]
    if is_offline(model):
        pol = policy or OfflinePolicy()
        if constraints is not None:
            eng = TimedEngine(None, "gemini-2.5-flash-lite", temperature=temperature, policy=pol, base_seed=seed,
                              max_output_tokens=budget, workers=workers, constraints=constraints)
        else:
            eng = DecisionEngine(None, CLASSIC, temperature=temperature, policy=pol, base_seed=seed,
                                 max_output_tokens=budget, workers=workers)
        eng.offline = pol
        return eng
    if client is None:
        client = make_client([model])
    th = default_thinking(model, env) if thinking == "auto" else thinking
    if constraints is not None:
        return TimedEngine(client, model, temperature=temperature, base_seed=seed, max_output_tokens=budget,
                           thinking=th, workers=workers, constraints=constraints)
    return DecisionEngine(client, model, temperature=temperature, base_seed=seed, max_output_tokens=budget,
                          thinking=th, workers=workers)


def realtime_constraints(model: str, condition: str = "realistic") -> Constraints:
    """The constraints of the real-time study for a model: its registered call speed under ``realistic`` (call time
    and the mesh radio), or the turn-based control ``ideal``."""
    import dataclasses

    from .natureenv.realtime import CONDITIONS
    c = CONDITIONS[condition]
    if c.latency and model in CALL_SPEEDS and model not in SPEEDS:
        c = dataclasses.replace(c, speed=CALL_SPEEDS[model])
    return c
