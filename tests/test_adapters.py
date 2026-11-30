"""Adapters build the right request and read the reply, with stubbed clients."""

import json
from types import SimpleNamespace

import httpx

from glucoast.estimators.claude import ClaudeEstimator
from glucoast.estimators.ollama import OllamaEstimator
from glucoast.estimators.openai_compat import GPTEstimator, MetaEstimator
from glucoast.schema import Frame

REPLY = json.dumps({
    "items": [{"name": "toast", "weight_g": 50, "carb_pct": 50, "carbs_g": 25}],
    "total_carbs_g": 25, "low_carbs_g": 20, "high_carbs_g": 30,
    "meal_tags": ["bread"], "confidence_note": "",
})
FRAME = Frame(b"\xff\xd8fakejpeg", "sha", original_path=None, sharpness=1, width=1, height=1)


def test_claude_adapter(monkeypatch):
    seen = {}

    def create(**kw):
        seen.update(kw)
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=REPLY)],
            usage=SimpleNamespace(input_tokens=1500, output_tokens=200),
        )

    monkeypatch.setenv("GLUCOAST_PRICE_CLAUDE_IN", "4")
    monkeypatch.setenv("GLUCOAST_PRICE_CLAUDE_OUT", "20")
    e = ClaudeEstimator(model="claude-opus-5-5")
    e._client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    r = e.run(FRAME)
    assert r.error is None and r.estimate.point_g == 25
    assert r.cost_usd == round((1500 * 4 + 200 * 20) / 1e6, 6)
    img = seen["messages"][0]["content"][0]
    assert img["type"] == "image" and img["source"]["media_type"] == "image/jpeg"
    assert seen["fallbacks"] == "default"


def test_claude_refusal_is_an_error_not_a_crash():
    e = ClaudeEstimator(model="claude-opus-5-5")
    e._client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(
        create=lambda **kw: SimpleNamespace(stop_reason="refusal", content=[], usage=None))))
    r = e.run(FRAME)
    assert r.estimate is None and "declined" in r.error


def _openai_stub(seen):
    def create(**kw):
        seen.update(kw)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=REPLY, refusal=None))],
            usage=SimpleNamespace(prompt_tokens=900, completion_tokens=120),
        )
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_gpt_and_meta_adapters():
    for cls in (GPTEstimator, MetaEstimator):
        seen = {}
        e = cls(model="m")
        e._client = _openai_stub(seen)
        r = e.run(FRAME)
        assert r.estimate.point_g == 25 and r.input_tokens == 900
        part = seen["messages"][1]["content"][0]
        assert part["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_ollama_adapter(monkeypatch):
    seen = {}

    def post(url, json, timeout):
        seen["url"], seen["body"] = url, json
        return httpx.Response(200, json={"message": {"content": REPLY}, "prompt_eval_count": 700, "eval_count": 90})

    monkeypatch.setattr(httpx, "post", post)
    e = OllamaEstimator(model="qwen3-vl:8b", url="http://127.0.0.1:11434")
    r = e.run(FRAME)
    assert r.estimate.point_g == 25 and r.ran_locally and r.cost_usd == 0.0
    assert seen["url"].endswith("/api/chat") and seen["body"]["format"] == "json"
    assert seen["body"]["messages"][1]["images"]


def test_missing_keys_are_reported(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "META_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert "ANTHROPIC_API_KEY" in ClaudeEstimator().check()
    assert "OPENAI_API_KEY" in GPTEstimator().check()
    assert "META_API_KEY" in MetaEstimator().check()
