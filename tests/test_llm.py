"""The language-model client (natureswarm/llm.py) with a fake transport: no test here touches the network or a key.

The three back ends build the request the provider expects, read its reply and token counts, price the call, cache
it and retry on overload; and an episode played through the client's interface by ``FakeLLM`` runs the same code path
as a model episode (prompt out, labelled reply in, parsed decision)."""
import json

import pytest

from natureswarm import llm as L
from natureswarm import make_client, make_engine, run_natureenv, run_rescue
from natureswarm.natureenv.common import Decision, DecisionEngine, parse_decision, parse_orders

FAKE_KEY = "test-key-not-real"


class Resp:
    def __init__(self, status, data):
        self.status_code, self._data, self.text = status, data, json.dumps(data)

    def json(self):
        return self._data


class Session:
    """Stands in for requests.Session: records every POST and answers from a queue."""

    def __init__(self, replies):
        self.replies, self.posts = list(replies), []

    def post(self, url, json=None, headers=None, timeout=None, verify=None):
        self.posts.append({"url": url, "body": json, "headers": headers})
        return self.replies.pop(0)


def gemini_reply(text="DECISION: 2", pt=120, ot=8, tt=0):
    return Resp(200, {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}],
                      "usageMetadata": {"promptTokenCount": pt, "candidatesTokenCount": ot, "thoughtsTokenCount": tt}})


def openai_reply(text="DECISION: 1", pt=100, ct=30, rt=20, cost=None, provider="test"):
    usage = {"prompt_tokens": pt, "completion_tokens": ct, "completion_tokens_details": {"reasoning_tokens": rt}}
    if cost is not None:
        usage["cost"] = cost
    return Resp(200, {"choices": [{"finish_reason": "stop", "message": {"content": text}}], "usage": usage, "provider": provider})


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                                  # no .env of the working tree is read
    for var in ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "OPENROUTER_KEY_FILE", "VLLM_BASE_URL", "VLLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    c = L.LLMClient(api_key=FAKE_KEY, cache_dir=str(tmp_path / "cache"), max_retries=2)
    monkeypatch.setattr(c, "_sleep", lambda *a, **k: None)
    return c


def use(client, monkeypatch, replies) -> Session:
    s = Session(replies)
    monkeypatch.setattr(client, "_session", lambda: s)
    return s


def test_gemini_request_reply_cost_and_cache(client, monkeypatch):
    s = use(client, monkeypatch, [gemini_reply("thinking...\nDECISION: 2", pt=1000, ot=50, tt=10)])
    r = client.generate("gemini-2.5-flash-lite", "user text", "system text", temperature=0.7, seed=5, max_output_tokens=700, thinking=0)
    post = s.posts[0]
    assert post["url"].endswith("/gemini-2.5-flash-lite:generateContent") and post["headers"]["x-goog-api-key"] == FAKE_KEY
    gen = post["body"]["generationConfig"]
    assert gen == {"temperature": 0.7, "seed": 5, "maxOutputTokens": 700, "thinkingConfig": {"thinkingBudget": 0}}
    assert post["body"]["systemInstruction"]["parts"][0]["text"] == "system text"
    assert r.text.endswith("DECISION: 2") and (r.prompt_tokens, r.output_tokens, r.thought_tokens) == (1000, 50, 10)
    assert r.cost_usd == pytest.approx((1000 * 0.10 + 60 * 0.40) / 1e6) and not r.cached
    again = client.generate("gemini-2.5-flash-lite", "user text", "system text", temperature=0.7, seed=5, max_output_tokens=700, thinking=0)
    assert again.cached and again.text == r.text and len(s.posts) == 1            # served from the disk cache
    tot = client.stats.snapshot()["total"]
    assert tot["calls"] == 2 and tot["api_calls"] == 1 and tot["cache_hits"] == 1
    assert tot["cost_usd"] == pytest.approx(2 * r.cost_usd) and tot["api_cost_usd"] == pytest.approx(r.cost_usd)


def test_a_different_seed_or_prompt_is_a_different_call(client, monkeypatch):
    s = use(client, monkeypatch, [gemini_reply("a"), gemini_reply("b"), gemini_reply("c")])
    texts = [client.generate("gemini-2.5-flash-lite", u, None, seed=k).text for u, k in (("p", 1), ("p", 2), ("q", 1))]
    assert texts == ["a", "b", "c"] and len(s.posts) == 3
    assert "systemInstruction" not in s.posts[0]["body"]


def test_thinking_level_for_newer_gemini_models_and_json_mode(client, monkeypatch):
    s = use(client, monkeypatch, [gemini_reply("{}")])
    client.generate("gemini-3.1-flash-lite", "u", thinking="low", json_mode=True)
    gen = s.posts[0]["body"]["generationConfig"]
    assert gen["thinkingConfig"] == {"thinkingLevel": "low"} and gen["responseMimeType"] == "application/json"


def test_openrouter_request_reasoning_tokens_and_reported_cost(client, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    s = use(client, monkeypatch, [openai_reply("DECISION: 1", pt=100, ct=30, rt=20, cost=0.00042)])
    r = client.generate("or/openai/gpt-oss-20b", "user", "system", temperature=0.7, seed=3, max_output_tokens=700, thinking="low")
    post = s.posts[0]
    assert post["url"] == "https://openrouter.ai/api/v1/chat/completions" and post["headers"]["Authorization"] == f"Bearer {FAKE_KEY}"
    assert post["body"]["model"] == "openai/gpt-oss-20b" and post["body"]["reasoning"] == {"effort": "low"}
    assert post["body"]["messages"] == [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}]
    assert post["body"]["usage"] == {"include": True} and post["body"]["max_tokens"] == 700
    assert (r.prompt_tokens, r.output_tokens, r.thought_tokens) == (100, 10, 20)      # reasoning kept apart
    assert r.cost_usd == pytest.approx(0.00042) and r.provider == "test"


def test_openrouter_list_price_when_no_cost_is_reported(client, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    use(client, monkeypatch, [openai_reply(pt=1_000_000, ct=1_000_000, rt=0)])
    r = client.generate("or/openai/gpt-oss-20b", "u")
    assert r.cost_usd == pytest.approx(sum(L.PRICES_PER_M["or/openai/gpt-oss-20b"]))


def test_openai_compatible_server(client, monkeypatch):
    monkeypatch.setenv("VLLM_BASE_URL", "http://localhost:9000/v1")
    s = use(client, monkeypatch, [openai_reply("DECISION: 3", rt=0)])
    r = client.generate("vllm/qwen3-8b", "u", "s", seed=1)
    assert s.posts[0]["url"] == "http://localhost:9000/v1/chat/completions"
    assert s.posts[0]["body"]["chat_template_kwargs"] == {"enable_thinking": False} and "usage" not in s.posts[0]["body"]
    assert r.text == "DECISION: 3" and r.cost_usd == 0.0                              # self-hosted models are priced at zero


def test_overload_is_retried_and_a_client_error_is_raised(client, monkeypatch):
    s = use(client, monkeypatch, [Resp(429, {"error": {"message": "slow down"}}), gemini_reply("ok")])
    assert client.generate("gemini-2.5-flash-lite", "u").text == "ok" and len(s.posts) == 2
    assert client.stats.snapshot()["total"]["retries"] == 1
    use(client, monkeypatch, [Resp(400, {"error": {"message": "bad request"}})])
    with pytest.raises(L.LLMError, match="HTTP 400"):
        client.generate("gemini-2.5-flash-lite", "another prompt")
    use(client, monkeypatch, [Resp(503, {"error": {"message": "down"}})] * 3)
    with pytest.raises(L.LLMError, match="giving up"):
        client.generate("gemini-2.5-flash-lite", "a third prompt")


def test_keys_come_from_the_environment_or_a_dotenv_file_and_are_required(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_KEY_FILE", raising=False)
    with pytest.raises(L.LLMError, match="GEMINI_API_KEY"):
        L.LLMClient(cache_dir=None)
    with pytest.raises(L.LLMError, match="OpenRouter"):
        L.load_openrouter_key()
    (tmp_path / ".env").write_text(f'GEMINI_API_KEY="{FAKE_KEY}"\n')
    assert L.load_api_key() == FAKE_KEY
    monkeypatch.setenv("GEMINI_API_KEY", "from-environment")
    assert L.load_api_key() == "from-environment"


def test_make_client_needs_no_key_offline_and_no_gemini_key_for_other_back_ends(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert make_client(["classic"]) is None and make_client("planner") is None
    c = make_client(["or/openai/gpt-oss-20b", "classic"], cache_dir=str(tmp_path / "c"))
    assert isinstance(c, L.LLMClient)
    with pytest.raises(L.LLMError):
        make_client(["gemini-2.5-flash-lite"], cache_dir=str(tmp_path / "c"))


def test_nominal_cost_and_unknown_models():
    assert L.nominal_cost("gemini-2.5-flash-lite", 1_000_000, 0) == pytest.approx(0.10)
    assert L.nominal_cost("gemini-2.5-flash-lite", 0, 500_000, 500_000) == pytest.approx(0.40)
    assert L.nominal_cost("no-such-model", 10, 10) == 0.0


# ----------------------------------------------------------------------------- the reply format
def test_labelled_lines_are_read_and_the_last_occurrence_wins():
    import random
    d = Decision(0, 0, "s", "p", 5, fields=("RATING", "SIGNAL", "DECISION"), want_message=True)
    out = parse_decision("RATING: 3\nI reconsider.\n**RATING:** 14\nSIGNAL: 7\nMESSAGE: go north\nDECISION: option 4", d, random.Random(0))
    assert out == {"rating": 10.0, "signal": 7.0, "decision": 4, "message": "go north", "parsed": True}
    out = parse_decision("I would take the third one, so 3.", Decision(0, 0, "s", "p", 5), random.Random(0))
    assert out["decision"] == 3 and out["fallback"] and out["parsed"]
    out = parse_decision("no number here", Decision(0, 0, "s", "p", 5, default=5), random.Random(0))
    assert out["decision"] == 5 and not out["parsed"]


def test_coordinator_orders_are_read_per_agent():
    text = "DRONE 0: 3\n**DRONE 1:** option 2\nDRONE 12 - 7\nDRONE 0: 4\nDRONE 5: none"
    assert parse_orders(text, "DRONE", [0, 1, 2, 5, 12]) == {0: 4, 1: 2, 12: 7}


# ----------------------------------------------------------------------------- an episode through the client interface
def test_a_fake_model_plays_an_episode_through_the_model_code_path():
    seen = []

    def reply(model, system, user):
        seen.append((system, user))
        if "<option number>" in user and "DRONE" in user:                       # a coordinator: order every drone
            import re
            return "\n".join(f"DRONE {i}: 1" for i in re.findall(r"^DRONE (\d+): <option number", user, flags=re.M))
        return "I will search.\nSIGNAL: 5\nMESSAGE: none\nDECISION: 1"
    fake = L.FakeLLM(reply)
    rec = run_rescue("coordinator", model="gemini-2.5-flash-lite", seed=0, mission="rescue-clustered", client=fake)
    assert rec["model"] == "gemini-2.5-flash-lite" and "policy" not in rec
    assert rec["llm"]["calls"] == len(fake.calls) > 0 and rec["llm"]["parse_failures"] == 0
    assert rec["llm"]["prompt_tokens"] > 0 and rec["llm"]["cost_usd"] > 0          # list price of the fake calls
    assert rec["result"]["counts"]["unread_orders"] == 0
    assert all(c["temperature"] == 0.7 for c in fake.calls) and len({c["seed"] for c in fake.calls}) > 1
    rec = run_natureenv("nest-k4-static", "bee", model="gemini-2.5-flash-lite", seed=1,
                        client=L.FakeLLM(lambda m, s, u: "Looks fine.\nRATING: 7\nSIGNAL: 7\nDECISION: 1"))
    assert rec["llm"]["calls"] > 0 and rec["llm"]["parse_failures"] == 0 and 0 <= rec["score"] <= 1


def test_engine_settings_follow_the_paper():
    fake = L.FakeLLM(lambda m, s, u: "DECISION: 1")
    e = make_engine("gemini-2.5-flash-lite", 3, "rescueenv", client=fake)
    assert isinstance(e, DecisionEngine) and (e.temperature, e.max_output_tokens, e.thinking, e.base_seed) == (0.7, 700, 0, 3)
    e = make_engine("gemini-2.5-flash-lite", 3, "natureenv", client=fake)
    assert (e.max_output_tokens, e.thinking) == (350, None)
    assert make_engine("or/openai/gpt-oss-20b", 0, "rescueenv", client=fake).thinking == "low"
    assert make_engine("gemini-3.1-flash-lite", 0, "rescueenv", client=fake, max_output_tokens=2000).max_output_tokens == 2000
    off = make_engine("classic", 0)
    assert off.client is None and off.policy is off.offline
