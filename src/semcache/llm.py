"""LLM client interface and a deterministic stand-in used for tests and evals.

The cache does not care what sits behind the interface. In this repo the
backend is a DeterministicLLM: canned answers keyed by normalized question
text, with a *simulated* latency recorded as a constant. The simulation is
deliberate: it keeps the eval free, offline and reproducible while still
showing the latency trade-off a cache creates. The README states this
explicitly. To wire a real model, implement LLMClient and pass it in.
"""

from __future__ import annotations

from typing import Protocol


class LLMClient(Protocol):
    #: Simulated or observed latency of one call, in milliseconds.
    call_latency_ms: float

    def complete(self, prompt: str) -> str:
        ...


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


class DeterministicLLM:
    """Answers known questions from a fixed mapping; everything else gets a
    deterministic fallback string. Latency is a recorded constant, not slept.
    """

    def __init__(self, answers: dict[str, str], call_latency_ms: float = 400.0) -> None:
        self._answers = {_normalize(k): v for k, v in answers.items()}
        self.call_latency_ms = call_latency_ms
        self.calls = 0

    def complete(self, prompt: str) -> str:
        self.calls += 1
        return self._answers.get(
            _normalize(prompt),
            "I do not have specific information about that question.",
        )
