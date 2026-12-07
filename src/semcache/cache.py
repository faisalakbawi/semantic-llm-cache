"""The semantic cache itself.

On each request:
1. embed the incoming prompt,
2. find the nearest cached prompt by cosine similarity,
3. if similarity >= threshold, serve the cached response (hit),
4. otherwise call the LLM, store prompt + embedding + response (miss).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .embedder import Embedder
from .llm import LLMClient
from .store import Store


@dataclass
class CacheResult:
    response: str
    hit: bool
    similarity: float | None       # similarity to the matched entry, None on cold cache
    matched_prompt: str | None     # the cached prompt that was matched, for inspection
    embed_latency_ms: float        # real, measured
    llm_latency_ms: float          # simulated constant on a miss, 0.0 on a hit


class SemanticCache:
    def __init__(
        self,
        llm: LLMClient,
        store_path: str = ":memory:",
        threshold: float = 0.90,
        ttl_seconds: float | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.llm = llm
        self.store = Store(store_path)
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.embedder = embedder or Embedder()
        self.hits = 0
        self.misses = 0

    def complete(self, prompt: str) -> CacheResult:
        t0 = time.perf_counter()
        vec = self.embedder.embed_one(prompt)
        embed_ms = (time.perf_counter() - t0) * 1000.0

        found = self.store.nearest(vec, ttl_seconds=self.ttl_seconds)
        if found is not None:
            entry, sim = found
            if sim >= self.threshold:
                self.hits += 1
                return CacheResult(
                    response=entry.response,
                    hit=True,
                    similarity=sim,
                    matched_prompt=entry.prompt,
                    embed_latency_ms=embed_ms,
                    llm_latency_ms=0.0,
                )

        self.misses += 1
        response = self.llm.complete(prompt)
        self.store.add(prompt, response, vec, getattr(self.embedder, "model_name", "unknown"))
        sim = found[1] if found is not None else None
        matched = found[0].prompt if found is not None else None
        return CacheResult(
            response=response,
            hit=False,
            similarity=sim,
            matched_prompt=matched,
            embed_latency_ms=embed_ms,
            llm_latency_ms=float(self.llm.call_latency_ms),
        )

    def stats(self) -> dict[str, int | float]:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "entries": self.store.count(),
            "hit_rate": (self.hits / total) if total else 0.0,
        }

    def close(self) -> None:
        self.store.close()
