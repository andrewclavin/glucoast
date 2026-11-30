"""The estimator interface: frames and the prompt in, an itemized estimate out.

Each backend implements _call(); the shared run() handles timing, parsing and
errors so every backend is measured the same way. The later iPhone app keeps
the same split: one adapter per model, one shared prompt and parser.
"""

from __future__ import annotations

import base64
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..prompt import PROMPT_VERSION, SYSTEM_PROMPT, USER_PROMPT, PromptParseError, parse_response
from ..schema import EstimatorResult, Frame


@dataclass
class RawReply:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class EstimatorError(RuntimeError):
    pass


class Estimator(ABC):
    backend: str = "base"  # stable short name stored in the database
    ran_locally: bool = False
    price_prefix: str | None = None  # GLUCOAST_PRICE_<prefix>_IN/OUT

    def __init__(self, model: str):
        self.model = model

    @abstractmethod
    def _call(self, jpeg_b64: str, system: str, user: str) -> RawReply:
        """Send one image and the prompt; return the raw text and token counts."""

    def check(self) -> str | None:
        """Return a problem description if the backend can't run, else None."""
        return None

    def run(self, frame: Frame) -> EstimatorResult:
        from ..config import cost_usd

        b64 = base64.standard_b64encode(frame.jpeg_bytes).decode("ascii")
        start = time.perf_counter()
        try:
            reply = self._call(b64, SYSTEM_PROMPT, USER_PROMPT)
        except Exception as exc:  # network, auth, refusal: logged, never fatal
            return EstimatorResult(
                backend=self.backend,
                model=self.model,
                prompt_version=PROMPT_VERSION,
                estimate=None,
                raw_text="",
                latency_ms=int((time.perf_counter() - start) * 1000),
                ran_locally=self.ran_locally,
                error=f"{type(exc).__name__}: {exc}",
            )
        latency = int((time.perf_counter() - start) * 1000)
        estimate, error = None, None
        try:
            estimate = parse_response(reply.text)
        except PromptParseError as exc:
            error = f"parse: {exc}"
        return EstimatorResult(
            backend=self.backend,
            model=self.model,
            prompt_version=PROMPT_VERSION,
            estimate=estimate,
            raw_text=reply.text,
            latency_ms=latency,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            cost_usd=cost_usd(self.price_prefix, reply.input_tokens, reply.output_tokens)
            if self.price_prefix
            else (0.0 if self.ran_locally else None),
            ran_locally=self.ran_locally,
            error=error,
        )
