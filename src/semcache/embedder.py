"""Embedding backend for the semantic cache.

Uses intfloat/multilingual-e5-small (~118M parameters, runs on CPU) through
sentence-transformers. E5 models expect a task prefix; because this cache
compares short prompts with other short prompts (symmetric similarity), every
text gets the "query: " prefix, as recommended for symmetric retrieval.
"""

from __future__ import annotations

import numpy as np

MODEL_NAME = "intfloat/multilingual-e5-small"
QUERY_PREFIX = "query: "


class Embedder:
    """Lazy-loaded E5-small embedder returning L2-normalized vectors."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = None

    def _load(self) -> None:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalized embeddings."""
        self._load()
        prefixed = [QUERY_PREFIX + t for t in texts]
        vecs = self._model.encode(
            prefixed,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vecs.astype(np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
