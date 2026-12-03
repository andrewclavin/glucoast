"""Estimator adapters, one per backend, all behind the same interface."""

from .base import Estimator, EstimatorError, RawReply
from .claude import ClaudeEstimator
from .fake import FakeEstimator
from .ollama import OllamaEstimator
from .openai_compat import GPTEstimator, MetaEstimator

BACKENDS: dict[str, type[Estimator]] = {
    "claude": ClaudeEstimator,
    "gpt": GPTEstimator,
    "meta": MetaEstimator,
    "local": OllamaEstimator,
    "fake": FakeEstimator,
}

DEFAULT_BACKENDS = ["claude", "gpt", "meta", "local"]


def make(name: str) -> Estimator:
    try:
        return BACKENDS[name]()
    except KeyError:
        raise ValueError(f"unknown backend {name!r}; choose from {sorted(BACKENDS)}") from None


__all__ = [
    "BACKENDS",
    "DEFAULT_BACKENDS",
    "Estimator",
    "EstimatorError",
    "RawReply",
    "make",
]
