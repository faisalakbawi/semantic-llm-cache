"""Cache behavior tests. The embedder is faked so these run in milliseconds
and never touch the network or a model file; the real embedding path is
covered by the eval and by test_embedder_integration (skipped without the
model)."""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from semcache import DeterministicLLM, SemanticCache  # noqa: E402


class FakeEmbedder:
    """Keyword-based embeddings: a prompt's vector is the one-hot sum of the
    keywords it contains. Prompts sharing a keyword are similar; prompts that
    do not share one are orthogonal."""

    model_name = "fake"

    def __init__(self):
        self.keywords = ["stock", "bond", "etf"]

    def embed_one(self, text: str) -> np.ndarray:
        words = set(text.lower().split())
        vec = np.array([1.0 if k in words else 0.0 for k in self.keywords], dtype=np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec


def make_cache(threshold=0.90, **kwargs):
    llm = DeterministicLLM({"what is a stock": "A stock is ownership in a company."})
    return SemanticCache(llm=llm, threshold=threshold, embedder=FakeEmbedder(), **kwargs)


def test_cold_cache_is_a_miss_and_stores():
    cache = make_cache()
    r = cache.complete("What is a stock")
    assert r.hit is False
    assert r.similarity is None
    assert r.response == "A stock is ownership in a company."
    assert cache.stats()["entries"] == 1


def test_same_meaning_hits_and_skips_llm():
    cache = make_cache()
    cache.complete("What is a stock")
    r = cache.complete("Tell me about a stock")
    assert r.hit is True
    assert r.matched_prompt == "What is a stock"
    assert cache.llm.calls == 1  # second call did not reach the LLM


def test_unrelated_prompt_misses():
    cache = make_cache()
    cache.complete("What is a stock")
    r = cache.complete("Tell me about an etf")  # orthogonal in the fake space
    assert r.hit is False
    assert cache.llm.calls == 2


def test_threshold_boundary():
    cache = make_cache(threshold=0.71)
    cache.complete("stock bond")  # normalized (1,1,0)/sqrt(2)
    # "stock etf" has cosine 0.5 with the cached entry: below 0.71 -> miss
    assert cache.complete("stock etf").hit is False
    # identical text has cosine 1.0 -> hit
    assert cache.complete("stock bond").hit is True


def test_ttl_expires_entries():
    cache = make_cache(ttl_seconds=0.05)
    cache.complete("What is a stock")
    time.sleep(0.1)
    r = cache.complete("What is a stock")
    assert r.hit is False  # entry expired, so it missed and re-cached


def test_invalid_threshold_rejected():
    with pytest.raises(ValueError):
        make_cache(threshold=1.5)


def test_persistence_across_reopens(tmp_path):
    db = str(tmp_path / "cache.db")
    cache = make_cache(store_path=db)
    cache.complete("What is a stock")
    cache.close()
    cache2 = make_cache(store_path=db)
    r = cache2.complete("What is a stock")
    assert r.hit is True
