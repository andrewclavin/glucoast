"""Claude, through the official Anthropic SDK."""

from __future__ import annotations

import os

from .base import Estimator, EstimatorError, RawReply


class ClaudeEstimator(Estimator):
    backend = "claude"
    price_prefix = "CLAUDE"

    def __init__(self, model: str | None = None, effort: str | None = None):
        super().__init__(model or os.environ.get("GLUCOAST_CLAUDE_MODEL", "claude-opus-5-5"))
        self.effort = effort or os.environ.get("GLUCOAST_CLAUDE_EFFORT", "medium")
        self._client = None

    def check(self) -> str | None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return "ANTHROPIC_API_KEY is not set"
        return None

    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def _call(self, jpeg_b64: str, system: str, user: str) -> RawReply:
        # Server-side fallback: if a safety classifier declines, the API re-runs
        # the request on a fallback model inside the same call.
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg_b64},
                        },
                        {"type": "text", "text": user},
                    ],
                }
            ],
        )
        if response.stop_reason == "refusal":
            raise EstimatorError("model declined the request")
        text = "".join(b.text for b in response.content if b.type == "text")
        if response.stop_reason == "max_tokens":
            raise EstimatorError("hit max_tokens before finishing")
        return RawReply(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
