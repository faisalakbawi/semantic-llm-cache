"""Eval dataset sanity: shape, uniqueness and internal consistency."""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "questions.json"


def load():
    return json.loads(DATA.read_text())


def test_shape():
    data = load()
    assert len(data["questions"]) == 25
    assert len(data["near_misses"]) == 12
    for q in data["questions"]:
        assert len(q["paraphrases"]) == 2, q["id"]
        assert q["canonical"] and q["answer"]


def test_ids_unique_and_near_misses_reference_real_questions():
    data = load()
    qids = [q["id"] for q in data["questions"]]
    assert len(set(qids)) == len(qids)
    for n in data["near_misses"]:
        assert n["similar_to"] in qids, n["id"]
        assert n["why_different"]


def test_no_exact_duplicate_prompts():
    data = load()
    prompts = [q["canonical"] for q in data["questions"]]
    prompts += [p for q in data["questions"] for p in q["paraphrases"]]
    prompts += [n["prompt"] for n in data["near_misses"]]
    lowered = [p.lower() for p in prompts]
    assert len(set(lowered)) == len(lowered)
