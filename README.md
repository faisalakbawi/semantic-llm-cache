# semantic-llm-cache

A semantic cache for LLM calls: if a new prompt means the same thing as one already answered, serve the cached answer instead of calling the model again. Embeddings come from `intfloat/multilingual-e5-small` (~118M parameters, runs on CPU), the store is SQLite with numpy cosine search, and the eval measures the actual trade-off: how many paraphrases hit versus how many similar-but-different questions get a wrong cached answer.

## How it works

1. Embed the incoming prompt (E5-small, L2-normalized).
2. Find the nearest cached prompt by cosine similarity.
3. Similarity >= threshold: serve the cached response (hit). Otherwise call the LLM, store prompt + embedding + response (miss).

Optional TTL expires stale entries. The LLM sits behind a small `LLMClient` protocol, so any real client (OpenAI, Anthropic, a local server) can replace the deterministic stand-in used here.

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest tests/          # 15 tests, no model download needed
python eval/run_eval.py          # downloads e5-small once, writes results/eval_results.json
```

```python
from semcache import SemanticCache, DeterministicLLM

llm = DeterministicLLM({"What is an ETF?": "An ETF is an exchange-traded fund..."})
cache = SemanticCache(llm=llm, threshold=0.93)

cache.complete("What is an ETF?")          # miss, calls the LLM
r = cache.complete("What does ETF mean?")  # hit, served from cache
print(r.hit, r.similarity, r.matched_prompt)
```

## Measured results

Eval set (in `data/questions.json`): 25 questions with 2 paraphrases each (50 should-hit queries) plus 12 near-miss prompts that share vocabulary but ask something different (must not hit). Full sweep in `results/eval_results.json`; every third threshold below:

| threshold | paraphrase hit rate | near-miss false-hit rate |
|-----------|--------------------:|-------------------------:|
| 0.70 | 0.980 | 1.000 |
| 0.79 | 0.980 | 1.000 |
| 0.85 | 0.980 | 1.000 |
| 0.88 | 0.940 | 0.667 |
| 0.91 | 0.880 | 0.417 |
| 0.94 | 0.660 | 0.167 |
| 0.97 | 0.380 | 0.000 |

Operating point **tau = 0.93**: paraphrase hit rate **0.740**, near-miss false-hit rate **0.167** (2 of 12). Replayed end-to-end through the real `SemanticCache`, the live run reproduces the sweep exactly (0.740, 2/12). CI replays this eval with a gate of hit >= 0.70 and false-hit <= 0.20.

What the sweep shows: below ~0.88 the cache catches almost every paraphrase but also serves wrong answers to most near-misses; above ~0.96 it is safe but nearly useless. The usable band is narrow, which is the honest finding of this project: a small embedding model can separate "same question" from "similar topic" only up to a point.

Latency on the 2-core / 2 GB machine this was built on: embedding costs ~0.6 s per query, more than the 400 ms simulated LLM call, so on this hardware the cache saves nothing. The trade inverts in a real deployment, where an API call typically costs 1-10 s and embedding runs beside the app on a faster CPU. The simulated latency is a recorded constant, not a measurement; the README says so because the number should not be quoted as a benchmark.

## Honest limits

- The eval set is hand-written and self-authored, so it is not an independent benchmark. 37 prompts is enough to show the mechanism and the trade-off curve, not to estimate production hit rates.
- The store is O(n) per lookup (all rows, numpy dot product). Fine at demo scale; a real deployment would use pgvector, FAISS or Qdrant behind the same `Store` API.
- No semantic cache can detect a false hit at runtime. The false-hit rate can only be measured offline, which is why threshold choice belongs in an eval, not in a guess.
- E5-small is a small model; a stronger embedder would widen the usable band at higher cost.

## Layout

- `src/semcache/embedder.py` - E5-small wrapper (normalized embeddings)
- `src/semcache/store.py` - SQLite store + numpy cosine search, TTL
- `src/semcache/cache.py` - hit/miss logic and stats
- `src/semcache/llm.py` - `LLMClient` protocol + deterministic stand-in
- `eval/run_eval.py` - threshold sweep + live replay, writes `results/`
- `data/questions.json` - hand-written eval set with paraphrases and near-misses
- `tests/` - 15 tests (fake embedder; no model download)

Built with AI assistance.
