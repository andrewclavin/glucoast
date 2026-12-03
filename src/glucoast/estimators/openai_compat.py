"""GPT, and any OpenAI-compatible host (used for the Meta / Llama slot)."""

from __future__ import annotations

import os

from .base import Estimator, EstimatorError, RawReply


class _OpenAIStyle(Estimator):
    api_key_env = "OPENAI_API_KEY"
    base_url: str | None = None

    def __init__(self, model: str):
        super().__init__(model)
        self._client = None

    def check(self) -> str | None:
        if not os.environ.get(self.api_key_env):
            return f"{self.api_key_env} is not set"
        return None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=os.environ.get(self.api_key_env), base_url=self.base_url)
        return self._client

    def _messages(self, jpeg_b64: str, system: str, user: str) -> list[dict]:
        return [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpeg_b64}"}},
                    {"type": "text", "text": user},
                ],
            },
        ]

    def _call(self, jpeg_b64: str, system: str, user: str) -> RawReply:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self._messages(jpeg_b64, system, user),
            response_format={"type": "json_object"},
        )
        choice = response.choices[0]
        text = choice.message.content or ""
        if not text and getattr(choice.message, "refusal", None):
            raise EstimatorError(f"model declined: {choice.message.refusal}")
        usage = getattr(response, "usage", None)
        return RawReply(
            text=text,
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
        )


class GPTEstimator(_OpenAIStyle):
    backend = "gpt"
    price_prefix = "GPT"
    api_key_env = "OPENAI_API_KEY"

    def __init__(self, model: str | None = None):
        super().__init__(model or os.environ.get("GLUCOAST_GPT_MODEL", "gpt-5"))


class MetaEstimator(_OpenAIStyle):
    """A Meta Llama vision model on an OpenAI-compatible host.

    Defaults to Meta's Llama API compatibility endpoint; point
    GLUCOAST_META_BASE_URL at Together, Groq, Fireworks or similar instead.
    Swap GLUCOAST_META_MODEL to Muse Spark once its API takes photos.
    """

    backend = "meta"
    price_prefix = "META"
    api_key_env = "META_API_KEY"

    def __init__(self, model: str | None = None, base_url: str | None = None):
        super().__init__(
            model or os.environ.get("GLUCOAST_META_MODEL", "Llama-4-Maverick-17B-128E-Instruct-FP8")
        )
        self.base_url = base_url or os.environ.get(
            "GLUCOAST_META_BASE_URL", "https://api.llama.com/compat/v1/"
        )

    def _call(self, jpeg_b64: str, system: str, user: str) -> RawReply:
        # Not every host supports response_format; retry once without it.
        try:
            return super()._call(jpeg_b64, system, user)
        except Exception as exc:  # noqa: BLE001
            if "response_format" not in str(exc):
                raise
        response = self.client.chat.completions.create(
            model=self.model, messages=self._messages(jpeg_b64, system, user)
        )
        usage = getattr(response, "usage", None)
        return RawReply(
            text=response.choices[0].message.content or "",
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
        )
