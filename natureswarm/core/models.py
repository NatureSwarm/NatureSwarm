"""How organizations call a language model, or decide without one.

Every organization asks a ``Model`` for text: ``model.complete(system, user, seed=...)`` returns a ``Completion``.
Three kinds are provided:

``LLM("gemini-2.5-flash-lite")``          the package's client (Gemini API; ``or/<model>`` for OpenRouter;
                                          ``vllm/<model>`` for any OpenAI-compatible server, OpenAI included, through
                                          ``VLLM_BASE_URL``), with its cache, retries, token accounting and spend cap
``FunctionModel(lambda system, user: ...)`` any Python function, e.g. a wrapper around your own client
``None``                                  no model: agents follow the model-free rule of ``offline.py``, for tests,
                                          for quick searches of mechanisms and for debugging a new task
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class Model:
    """Base class: implement ``complete``."""
    name = "model"

    def complete(self, system: str, user: str, *, seed: int = 0) -> Completion:  # pragma: no cover - interface
        raise NotImplementedError


class FunctionModel(Model):
    """Wrap ``fn(system, user) -> str`` (or ``fn(system, user, seed) -> str``) as a model."""

    def __init__(self, fn: Callable, name: str = "function"):
        self.fn, self.name = fn, name
        self._lock = threading.Lock()
        self.calls = 0

    def complete(self, system: str, user: str, *, seed: int = 0) -> Completion:
        try:
            text = self.fn(system, user, seed)
        except TypeError:
            text = self.fn(system, user)
        with self._lock:
            self.calls += 1
        return Completion(str(text), len(system + user) // 4, len(str(text)) // 4)


class LLM(Model):
    """A model served through the package's ``LLMClient`` (``natureswarm.llm``)."""

    def __init__(self, name: str, *, temperature: float = 0.7, max_output_tokens: int = 1024, thinking=None,
                 client=None, concurrency: int = 32, max_spend_usd: Optional[float] = None):
        from ..engine import make_client
        self.name, self.temperature, self.max_output_tokens, self.thinking = name, temperature, max_output_tokens, thinking
        self.client = client or make_client([name], concurrency=concurrency)
        self.max_spend_usd = max_spend_usd
        self._lock = threading.Lock()
        self.spent = 0.0

    def complete(self, system: str, user: str, *, seed: int = 0) -> Completion:
        if self.max_spend_usd is not None and self.spent >= self.max_spend_usd:
            raise RuntimeError(f"spending cap of US${self.max_spend_usd:.2f} reached")
        r = self.client.generate(self.name, user, system, temperature=self.temperature, seed=seed,
                                 max_output_tokens=self.max_output_tokens, thinking=self.thinking, tag="core")
        with self._lock:
            self.spent += r.cost_usd if not r.cached else 0.0
        return Completion(r.text, r.prompt_tokens, r.output_tokens, r.cost_usd)


def as_model(model) -> Optional[Model]:
    """Accept a ``Model``, a model name, a function or ``None``."""
    if model is None or isinstance(model, Model):
        return model
    if isinstance(model, str):
        return None if model in ("offline", "classic", "none") else LLM(model)
    if callable(model):
        return FunctionModel(model)
    raise TypeError(f"not a model: {model!r}")
