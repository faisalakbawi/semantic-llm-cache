"""Threshold-sweep eval for the semantic cache.

Method: embed every canonical question and every candidate query (paraphrases
and near-misses) once, then compute cosine similarities with numpy. That is
exactly what SemanticCache.store.nearest computes at runtime, so the sweep
matches live behavior without paying for repeated runs.

- Paraphrase hit: a paraphrase whose max similarity to its own canonical is
  >= threshold and whose nearest canonical overall is its own question.
  (A paraphrase that lands on a *different* question's answer counts as a
  false hit: the user would get a wrong cached answer.)
- False hit: a near-miss prompt (similar wording, different question) whose
  max similarity to any canonical is >= threshold.

Then the sweep's operating point is replayed end-to-end through the real
SemanticCache to confirm the offline numbers match live behavior.

Usage: python eval/run_eval.py [--gate HIT_MIN FALSE_MAX]
Writes results/eval_results.json and prints a table.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from semcache import DeterministicLLM, SemanticCache  # noqa: E402
from semcache.embedder import Embedder  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "questions.json"
OUT = Path(__file__).resolve().parents[1] / "results" / "eval_results.json"

THRESHOLDS = [round(0.70 + 0.01 * i, 2) for i in range(28)]  # 0.70 .. 0.97


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", nargs=2, type=float, metavar=("HIT_MIN", "FALSE_MAX"))
    args = parser.parse_args()

    data = json.loads(DATA.read_text())
    questions = data["questions"]
    near_misses = data["near_misses"]

    canonicals = [q["canonical"] for q in questions]
    paraphrases = [(q["id"], p) for q in questions for p in q["paraphrases"]]
    nm_prompts = [n["prompt"] for n in near_misses]

    embedder = Embedder()

    t0 = time.perf_counter()
    cmat = embedder.embed(canonicals)
    embed_ms_c = (time.perf_counter() - t0) * 1000.0 / len(canonicals)

    query_texts = [p for _, p in paraphrases] + nm_prompts
    t0 = time.perf_counter()
    qmat = embedder.embed(query_texts)
    embed_ms_q = (time.perf_counter() - t0) * 1000.0 / len(query_texts)

    sims = qmat @ cmat.T  # (n_queries, n_canonicals)
    qid_to_idx = {q["id"]: i for i, q in enumerate(questions)}

    sweep = []
    for tau in THRESHOLDS:
        hits = 0
        para_false = 0
        for row, (qid, _) in zip(sims[: len(paraphrases)], paraphrases):
            best = int(np.argmax(row))
            if row[best] >= tau:
                if best == qid_to_idx[qid]:
                    hits += 1
                else:
                    para_false += 1
        nm_false = int(np.sum(np.max(sims[len(paraphrases):], axis=1) >= tau))
        sweep.append(
            {
                "threshold": tau,
                "paraphrase_hit_rate": round(hits / len(paraphrases), 4),
                "paraphrase_false_hits": para_false,
                "near_miss_false_hit_rate": round(nm_false / len(nm_prompts), 4),
            }
        )

    # Operating point: highest paraphrase hit rate among thresholds whose
    # near-miss false-hit rate is <= 0.25; ties broken toward the stricter
    # (higher) threshold.
    candidates = [s for s in sweep if s["near_miss_false_hit_rate"] <= 0.25]
    chosen = max(candidates, key=lambda s: (s["paraphrase_hit_rate"], s["threshold"]))

    # Replay the operating point end-to-end through the real cache.
    llm = DeterministicLLM({q["canonical"]: q["answer"] for q in questions})
    cache = SemanticCache(llm=llm, threshold=chosen["threshold"], embedder=embedder)
    for q in questions:
        cache.complete(q["canonical"])  # cold misses, fills the cache
    live_hits = live_false = 0
    for q in questions:
        own_idx = qid_to_idx[q["id"]]
        for p in q["paraphrases"]:
            r = cache.complete(p)
            if r.hit:
                if r.matched_prompt == canonicals[own_idx]:
                    live_hits += 1
                else:
                    live_false += 1
    live_nm_false = sum(1 for n in near_misses if cache.complete(n["prompt"]).hit)

    llm_latency = llm.call_latency_ms
    embed_p50 = float(np.median([embed_ms_c, embed_ms_q]))
    report = {
        "model": embedder.model_name,
        "n_questions": len(questions),
        "n_paraphrases": len(paraphrases),
        "n_near_misses": len(near_misses),
        "sweep": sweep,
        "operating_point": {
            **chosen,
            "live_paraphrase_hit_rate": round(live_hits / len(paraphrases), 4),
            "live_paraphrase_false_hits": live_false,
            "live_near_miss_false_hits": live_nm_false,
        },
        "latency": {
            "llm_call_ms_simulated": llm_latency,
            "embed_ms_per_query_measured": round(embed_p50, 1),
            "latency_saved_per_hit_ms": round(llm_latency - embed_p50, 1),
        },
    }
    OUT.write_text(json.dumps(report, indent=2))

    print(f"model: {embedder.model_name}")
    print("threshold  paraphrase_hit  near_miss_false_hit  paraphrase_false_hits")
    for s in sweep[::3]:
        print(
            f"  {s['threshold']:.2f}        {s['paraphrase_hit_rate']:.3f}            "
            f"{s['near_miss_false_hit_rate']:.3f}               {s['paraphrase_false_hits']}"
        )
    print(
        f"\noperating point tau={chosen['threshold']}: paraphrase hit "
        f"{chosen['paraphrase_hit_rate']:.3f}, near-miss false-hit "
        f"{chosen['near_miss_false_hit_rate']:.3f}"
    )
    print(
        f"live check: paraphrase hit {report['operating_point']['live_paraphrase_hit_rate']:.3f}, "
        f"near-miss false hits {live_nm_false}/{len(nm_prompts)}"
    )
    print(
        f"latency: embed {embed_p50:.1f} ms/query (measured) vs "
        f"{llm_latency:.0f} ms/call (simulated LLM) -> ~{llm_latency - embed_p50:.0f} ms saved per hit"
    )

    if args.gate:
        hit_min, false_max = args.gate
        ok = (
            chosen["paraphrase_hit_rate"] >= hit_min
            and chosen["near_miss_false_hit_rate"] <= false_max
        )
        print(f"gate: hit>={hit_min} false<={false_max} -> {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
