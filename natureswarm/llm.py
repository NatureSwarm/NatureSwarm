"""Language-model client with a disk cache, retries, a concurrency limit and cost accounting.

Three back ends share one interface, ``LLMClient.generate``:

  Gemini native API        model names without a prefix, e.g. ``gemini-2.5-flash-lite`` (key: GEMINI_API_KEY)
  OpenRouter               model names with the prefix ``or/``, e.g. ``or/openai/gpt-oss-20b`` (key: OPENROUTER_API_KEY
                           or a file named by OPENROUTER_KEY_FILE)
  OpenAI-compatible server model names with the prefix ``vllm/`` (base URL: VLLM_BASE_URL, optional key VLLM_API_KEY)

Every call is cached on disk by its full request, so a finished episode replays without new calls, and priced at the
list prices recorded in ``PRICES_PER_M`` (cached calls are priced as if made, so budgets compare fairly). ``FakeLLM``
has the same interface and makes no network call; the tests use it. Keys are read from the environment or from a
``.env`` file in the working directory or one of its parents and are never written anywhere.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import requests
import requests.adapters

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
OPENROUTER_ROOT = "https://openrouter.ai/api/v1"

# USD per 1M tokens (input, output including thinking tokens), standard tier, as recorded when the paper's runs were
# made. Source: https://ai.google.dev/gemini-api/docs/pricing (read 2026-10-22). Check the providers' current prices
# before budgeting a new run; a model that is not listed here is priced at zero unless the provider reports its cost.
PRICES_PER_M = {
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.8-flash": (0.75, 3.75),
    # Open-weight models served through OpenRouter (list prices read 2026-11-02; the provider-reported
    # cost is used when the response carries one). Names carry the "or/" prefix used by generate().
    "or/meta-llama/llama-3.1-8b-instruct": (0.05, 0.08),
    "or/mistralai/mistral-nemo": (0.029, 0.03),
    "or/mistralai/ministral-8b-2512": (0.15, 0.15),
    "or/google/gemma-3-12b-it": (0.05, 0.15),
    "or/google/gemma-4-26b-a4b-it": (0.026, 0.077),
    "or/microsoft/phi-4": (0.07, 0.14),
    "or/openai/gpt-oss-20b": (0.018, 0.09),
    "or/qwen/qwen3.5-9b": (0.17, 0.25),
    "or/qwen/qwen-2.5-7b-instruct": (0.10, 0.20),
    "or/qwen/qwen3-14b": (0.12, 0.24),
    "or/ibm-granite/granite-4.2-8b": (0.06, 0.15),
    "or/nvidia/nemotron-3-nano-30b-a3b": (0.06, 0.24),
}


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False
    finish_reason: str = ""
    cost_usd: float = 0.0
    cache_key: str = ""
    provider: str = ""   # serving provider for OpenAI-compatible backends (OpenRouter reports it)

    def to_dict(self) -> dict:
        return asdict(self)


def nominal_cost(model: str, prompt_tokens: int, output_tokens: int, thought_tokens: int = 0) -> float:
    """List-price cost of one call. Counted for cached calls too, so budgets compare fairly."""
    p = PRICES_PER_M.get(model)
    if p is None:
        return 0.0
    return (prompt_tokens * p[0] + (output_tokens + thought_tokens) * p[1]) / 1e6


def load_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    for d in [Path.cwd(), *Path.cwd().parents]:
        f = d / ".env"
        if f.exists():
            for line in f.read_text().splitlines():
                line = line.strip()
                if line.startswith("GEMINI_API_KEY="):
                    value = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if value:                       # an empty line of the template is not a key
                        return value
    raise LLMError("GEMINI_API_KEY is not set; export it or put it in a .env file (see .env.example)")


def _env_file_value(name: str) -> Optional[str]:
    for d in [Path.cwd(), *Path.cwd().parents]:
        f = d / ".env"
        if f.exists():
            for line in f.read_text().splitlines():
                line = line.strip()
                if line.startswith(name + "="):
                    value = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if value:
                        return value
    return None


def _vllm_endpoint(name: str, avoid: Optional[str] = None) -> Optional[str]:
    """Base URL for a self-hosted model: .vllm_replicas.json or .vllm_endpoints.json (a JSON object that maps a model
    name to one base URL or to a list of replicas), then VLLM_BASE_URL. `avoid` (a base URL that just failed) is
    skipped when another replica exists."""
    for d in [Path.cwd(), *Path.cwd().parents]:
        f = d / ".vllm_replicas.json"
        if not f.exists():
            f = d / ".vllm_endpoints.json"
        if f.exists():
            try:
                eps = json.loads(f.read_text())
            except json.JSONDecodeError:
                eps = {}
            if name in eps:
                v = eps[name]
                if isinstance(v, list):
                    others = [u for u in v if avoid is None or u.rstrip("/") != avoid.rstrip("/")]
                    return random.choice(others or v)        # spread load across replicas
                return v
    return os.environ.get("VLLM_BASE_URL") or _env_file_value("VLLM_BASE_URL")


def load_openrouter_key() -> str:
    """OPENROUTER_API_KEY, or the file named by OPENROUTER_KEY_FILE (environment or .env). The key itself is
    never written to the repository."""
    key = os.environ.get("OPENROUTER_API_KEY") or _env_file_value("OPENROUTER_API_KEY")
    if key:
        return key
    path = os.environ.get("OPENROUTER_KEY_FILE") or _env_file_value("OPENROUTER_KEY_FILE")
    if path and Path(path).exists():
        return Path(path).read_text().strip()
    raise LLMError("no OpenRouter key: set OPENROUTER_API_KEY or OPENROUTER_KEY_FILE")


def _ca_bundle():
    for var in ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE"):
        if os.environ.get(var):
            return os.environ[var]
    return True


class Stats:
    """Thread-safe counters, in total and per tag."""

    def __init__(self):
        self._lock = threading.Lock()
        self.total: dict = defaultdict(float)
        self.by_tag: dict = defaultdict(lambda: defaultdict(float))

    def add(self, tag: str, **kw):
        with self._lock:
            for k, v in kw.items():
                self.total[k] += v
                self.by_tag[tag or "default"][k] += v

    def snapshot(self) -> dict:
        with self._lock:
            return {"total": dict(self.total), "by_tag": {t: dict(d) for t, d in self.by_tag.items()}}

    @staticmethod
    def delta(after: dict, before: dict) -> dict:
        a, b = after["total"], before["total"]
        return {k: a.get(k, 0.0) - b.get(k, 0.0) for k in set(a) | set(b)}


class LLMClient:
    def __init__(self, api_key: Optional[str] = None, cache_dir: Optional[str] = ".cache/llm",
                 max_concurrency: int = 6, max_retries: int = 7, timeout_s: float = 180.0,
                 use_cache: bool = True, verbose: bool = False):
        self.api_key = api_key or load_api_key()
        self._or_key: Optional[str] = None
        self.cache_dir = Path(cache_dir) if (use_cache and cache_dir) else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._sem = threading.Semaphore(max_concurrency)
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.verbose = verbose
        self.stats = Stats()
        self._verify = _ca_bundle()
        self._local = threading.local()
        self._max_concurrency = max_concurrency
        self._shared_session: Optional[requests.Session] = None
        self._session_lock = threading.Lock()

    # -- public ---------------------------------------------------------------------------
    def generate(self, model: str, user: str, system: Optional[str] = None, *, temperature: float = 0.0,
                 seed: int = 0, max_output_tokens: int = 2048, thinking=None, json_mode: bool = False,
                 json_schema: Optional[dict] = None, tag: str = "agent") -> LLMResponse:
        if model.startswith(("or/", "vllm/")):
            return self._generate_openai(model, user, system, temperature=temperature, seed=seed,
                                         max_output_tokens=max_output_tokens, thinking=thinking,
                                         json_mode=json_mode or bool(json_schema), tag=tag)
        gen = {"temperature": temperature, "seed": seed, "maxOutputTokens": max_output_tokens}
        if thinking is not None:
            # 2.5 models take a token budget; 3.x models take a level ("minimal", "low", "high").
            gen["thinkingConfig"] = {"thinkingBudget": thinking} if isinstance(thinking, int) else {"thinkingLevel": thinking}
        if json_mode or json_schema:
            gen["responseMimeType"] = "application/json"
        if json_schema:
            gen["responseSchema"] = json_schema
        body = {"contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": gen}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        key = self.cache_key({"model": model, "body": body})
        cached = self._read_cache(key)
        if cached is not None:
            cached.cached = True
            cached.cache_key = key
            self.stats.add(tag, calls=1, cache_hits=1, prompt_tokens=cached.prompt_tokens,
                           output_tokens=cached.output_tokens, thought_tokens=cached.thought_tokens,
                           cost_usd=cached.cost_usd)
            return cached
        r = self._request(model, body, key)
        self.stats.add(tag, calls=1, api_calls=1, prompt_tokens=r.prompt_tokens, output_tokens=r.output_tokens,
                       thought_tokens=r.thought_tokens, cost_usd=r.cost_usd, api_cost_usd=r.cost_usd)
        self._write_cache(key, r)
        return r

    # -- OpenAI-compatible backends (OpenRouter, vLLM) ------------------------------------------
    def _generate_openai(self, model: str, user: str, system: Optional[str], *, temperature: float, seed: int,
                         max_output_tokens: int, thinking, json_mode: bool, tag: str) -> LLMResponse:
        name = model.split("/", 1)[1]
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        body = {"model": name, "messages": messages, "temperature": temperature, "seed": seed,
                "max_tokens": max_output_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if thinking is not None:
            body["reasoning"] = {"effort": thinking} if isinstance(thinking, str) else {"max_tokens": int(thinking)}
        if model.startswith("or/"):
            body["usage"] = {"include": True}
        if model.startswith("vllm/") and "qwen3" in name.lower():
            body["chat_template_kwargs"] = {"enable_thinking": False}   # Qwen3 answers without a thinking block
        key = self.cache_key({"model": model, "body": body})
        cached = self._read_cache(key)
        if cached is not None:
            cached.cached = True
            cached.cache_key = key
            self.stats.add(tag, calls=1, cache_hits=1, prompt_tokens=cached.prompt_tokens,
                           output_tokens=cached.output_tokens, thought_tokens=cached.thought_tokens,
                           cost_usd=cached.cost_usd)
            return cached
        if model.startswith("or/"):
            if self._or_key is None:
                self._or_key = load_openrouter_key()
            url, auth = f"{OPENROUTER_ROOT}/chat/completions", self._or_key
        else:
            base = _vllm_endpoint(name)
            for _ in range(60):          # a tunnel being rebuilt is transient: wait up to ten minutes for it
                if base:
                    break
                time.sleep(10)
                base = _vllm_endpoint(name)
            if not base:
                raise LLMError(f"no endpoint for {model}: set VLLM_BASE_URL")
            url, auth = base.rstrip("/") + "/chat/completions", (os.environ.get("VLLM_API_KEY") or _env_file_value("VLLM_API_KEY") or "none")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {auth}"}
        last_err = ""
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                with self._sem:
                    resp = self._session().post(url, json=body, headers=headers, timeout=self.timeout_s,
                                                verify=self._verify if url.startswith("https") else True)
            except requests.RequestException as e:
                last_err = f"{type(e).__name__}: {e}"
                self.stats.add("default", retries=1)
                self._sleep(attempt, None, last_err)
                if model.startswith("vllm/"):           # a dropped tunnel: try another replica of the same model
                    nb = _vllm_endpoint(name, avoid=url.rsplit("/chat/completions", 1)[0])
                    if nb:
                        url = nb.rstrip("/") + "/chat/completions"
                continue
            latency = time.time() - t0
            if resp.status_code == 200:
                try:
                    data = resp.json()
                except ValueError:
                    last_err = "non-JSON response"
                    self._sleep(attempt, None, last_err)
                    continue
                if data.get("error"):
                    last_err = str(data["error"])[:300]
                    code = (data["error"] or {}).get("code") if isinstance(data["error"], dict) else None
                    if code in (429, 500, 502, 503, 504, None):
                        self.stats.add("default", retries=1)
                        self._sleep(attempt, None, last_err)
                        continue
                    raise LLMError(f"{model}: {last_err}")
                r = self._parse_openai(model, data, latency, key)
                self.stats.add(tag, calls=1, api_calls=1, prompt_tokens=r.prompt_tokens, output_tokens=r.output_tokens,
                               thought_tokens=r.thought_tokens, cost_usd=r.cost_usd, api_cost_usd=r.cost_usd)
                self._write_cache(key, r)
                return r
            last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code in (408, 429, 500, 502, 503, 504):
                self.stats.add("default", retries=1)
                self._sleep(attempt, None, last_err)
                continue
            self.stats.add("default", errors=1)
            raise LLMError(f"{model}: {last_err}")
        self.stats.add("default", errors=1)
        raise LLMError(f"{model}: giving up after {self.max_retries} retries ({last_err})")

    @staticmethod
    def _parse_openai(model: str, data: dict, latency: float, key: str) -> LLMResponse:
        usage = data.get("usage") or {}
        ch = (data.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        text = msg.get("content") or ""
        pt = int(usage.get("prompt_tokens") or 0)
        ot = int(usage.get("completion_tokens") or 0)
        tt = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
        cost = usage.get("cost")
        if cost is None:
            p = PRICES_PER_M.get(model)
            cost = (pt * p[0] + ot * p[1]) / 1e6 if p else 0.0
        # completion_tokens already include reasoning tokens on OpenAI-compatible APIs; keep them separate
        return LLMResponse(text=text, model=model, prompt_tokens=pt, output_tokens=max(0, ot - tt), thought_tokens=tt,
                           latency_s=latency, cached=False, finish_reason=str(ch.get("finish_reason") or ""),
                           cost_usd=float(cost), cache_key=key, provider=str(data.get("provider") or ""))

    def list_models(self) -> list[dict]:
        resp = self._session().get(f"{API_ROOT}?pageSize=200", headers={"x-goog-api-key": self.api_key},
                                   timeout=60, verify=self._verify)
        resp.raise_for_status()
        return resp.json().get("models", [])

    # -- internals ------------------------------------------------------------------------
    @staticmethod
    def cache_key(payload: dict) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def _read_cache(self, key: str) -> Optional[LLMResponse]:
        if not self.cache_dir:
            return None
        p = self._cache_path(key)
        if not p.exists():
            return None
        try:
            return LLMResponse(**json.loads(p.read_text()))
        except (json.JSONDecodeError, TypeError, OSError):
            return None

    def _write_cache(self, key: str, r: LLMResponse):
        if not self.cache_dir:
            return
        p = self._cache_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        # Write to a private temporary file, then rename atomically. The name carries the process id as
        # well as the thread id: thread ids repeat across processes, and several runners can share one cache
        # directory.
        tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(r.to_dict(), ensure_ascii=False))
        os.replace(tmp, p)

    def _session(self) -> requests.Session:
        """One session shared by all threads, with a connection pool as large as the concurrency limit. Callers
        create short-lived worker threads, so per-thread sessions would open a new TLS connection (and a new
        proxy tunnel) for almost every call."""
        if self._shared_session is None:
            with self._session_lock:
                if self._shared_session is None:
                    sess = requests.Session()
                    adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=max(16, self._max_concurrency + 8))
                    sess.mount("https://", adapter)
                    sess.mount("http://", adapter)
                    self._shared_session = sess
        return self._shared_session

    def _request(self, model: str, body: dict, key: str) -> LLMResponse:
        url = f"{API_ROOT}/{model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        last_err = ""
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                with self._sem:
                    resp = self._session().post(url, json=body, headers=headers, timeout=self.timeout_s, verify=self._verify)
            except requests.RequestException as e:
                last_err = f"{type(e).__name__}: {e}"
                self.stats.add("default", retries=1)
                self._sleep(attempt, None, last_err)
                continue
            latency = time.time() - t0
            if resp.status_code == 200:
                return self._parse(model, resp.json(), latency, key)
            try:
                err = resp.json().get("error", {})
            except ValueError:
                err = {"message": resp.text[:300]}
            last_err = f"HTTP {resp.status_code}: {str(err.get('message', ''))[:300]}"
            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = None
                for d in err.get("details", []) or []:
                    if str(d.get("@type", "")).endswith("RetryInfo"):
                        try:
                            retry_after = float(str(d.get("retryDelay", "0s")).rstrip("s"))
                        except ValueError:
                            retry_after = None
                self.stats.add("default", retries=1)
                self._sleep(attempt, retry_after, last_err)
                continue
            self.stats.add("default", errors=1)
            raise LLMError(f"{model}: {last_err}")
        self.stats.add("default", errors=1)
        raise LLMError(f"{model}: giving up after {self.max_retries} retries ({last_err})")

    def _sleep(self, attempt: int, retry_after: Optional[float], why: str):
        delay = retry_after if retry_after else min(60.0, (2 ** attempt) + random.uniform(0, 1))
        if self.verbose:
            print(f"[llm] retry in {delay:.1f}s after {why}", flush=True)
        time.sleep(delay)

    @staticmethod
    def _parse(model: str, data: dict, latency: float, key: str) -> LLMResponse:
        usage = data.get("usageMetadata", {}) or {}
        cands = data.get("candidates") or []
        text, finish = "", ""
        if cands:
            c = cands[0]
            finish = c.get("finishReason", "")
            parts = (c.get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        else:
            finish = (data.get("promptFeedback") or {}).get("blockReason", "NO_CANDIDATES")
        pt = int(usage.get("promptTokenCount", 0) or 0)
        ot = int(usage.get("candidatesTokenCount", 0) or 0)
        tt = int(usage.get("thoughtsTokenCount", 0) or 0)
        return LLMResponse(text=text, model=model, prompt_tokens=pt, output_tokens=ot, thought_tokens=tt,
                           latency_s=latency, cached=False, finish_reason=finish,
                           cost_usd=nominal_cost(model, pt, ot, tt), cache_key=key)


class FakeLLM:
    """Deterministic stand-in for tests: ``fn(model, system, user) -> str``."""

    def __init__(self, fn: Callable[[str, Optional[str], str], str]):
        self.fn = fn
        self.stats = Stats()
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    def generate(self, model: str, user: str, system: Optional[str] = None, *, temperature: float = 0.0,
                 seed: int = 0, max_output_tokens: int = 2048, thinking=None, json_mode: bool = False,
                 json_schema: Optional[dict] = None, tag: str = "agent") -> LLMResponse:
        text = self.fn(model, system, user)
        with self._lock:
            self.calls.append({"model": model, "system": system, "user": user, "temperature": temperature,
                               "seed": seed, "tag": tag})
        pt, ot = len((system or "") + user) // 4, len(text) // 4
        cost = nominal_cost(model, pt, ot)
        self.stats.add(tag, calls=1, api_calls=1, prompt_tokens=pt, output_tokens=ot, cost_usd=cost, api_cost_usd=cost)
        return LLMResponse(text=text, model=model, prompt_tokens=pt, output_tokens=ot, finish_reason="STOP", cost_usd=cost)
