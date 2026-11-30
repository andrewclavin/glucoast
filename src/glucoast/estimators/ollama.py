"""An open vision model served by Ollama on this laptop."""

from __future__ import annotations

import os

import httpx

from .base import Estimator, EstimatorError, RawReply


class OllamaEstimator(Estimator):
    backend = "local"
    ran_locally = True

    def __init__(self, model: str | None = None, url: str | None = None, timeout_s: float = 600):
        super().__init__(model or os.environ.get("GLUCOAST_OLLAMA_MODEL", "qwen3-vl:32b"))
        self.url = (url or os.environ.get("GLUCOAST_OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.timeout_s = timeout_s

    def check(self) -> str | None:
        try:
            tags = httpx.get(f"{self.url}/api/tags", timeout=5).json()
        except httpx.HTTPError as exc:
            return f"Ollama not reachable at {self.url} ({exc}); run `ollama serve`"
        names = {m.get("name") for m in tags.get("models", [])}
        if self.model not in names and f"{self.model}:latest" not in names:
            return f"model {self.model} not pulled; run `ollama pull {self.model}`"
        return None

    def _call(self, jpeg_b64: str, system: str, user: str) -> RawReply:
        body = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user, "images": [jpeg_b64]},
            ],
        }
        resp = httpx.post(f"{self.url}/api/chat", json=body, timeout=self.timeout_s)
        if resp.status_code != 200:
            raise EstimatorError(f"Ollama HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        return RawReply(
            text=data.get("message", {}).get("content", ""),
            input_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
        )
