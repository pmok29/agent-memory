"""Raw outputs + judgments -> metrics. No API calls.

Per system: judge accuracy (overall, per type, bootstrap 95% CI), paired exact McNemar vs `ours`,
session-level citation precision/recall against answer_session_ids, turn-level recall against has_answer turns,
invalid-citation rate, unsupported-claim rate, answer-time tokens / latency / $, and ingestion cost.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from memory.data import is_abstention, iter_turns, read_jsonl

REFERENCE = "ours"


def bootstrap_ci(values: list[int], n: int = 10000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    arr = np.array(values, dtype=float)
    means = arr[rng.integers(0, len(arr), (n, len(arr)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """Two-sided exact McNemar on paired outcomes. only_a = a right & b wrong."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n)
    return {"only_ref_correct": only_a, "only_other_correct": only_b, "p_value": p}


def percentile(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else float("nan")


def citation_scores(rec: dict, item: dict) -> dict:
    """Citation metrics for one answerable question."""
    gold_sessions = set(item["answer_session_ids"])
    gold_turns = {t.turn_id for t in iter_turns(item) if t.has_answer}
    cited = set(rec["cited_sessions"])
    return {
        "precision": len(cited & gold_sessions) / len(cited) if cited else None,
        "recall": len(cited & gold_sessions) / len(gold_sessions) if gold_sessions else None,
        "turn_recall": len(set(rec["cited_turns"]) & gold_turns) / len(gold_turns) if gold_turns else None,
    }


def mean(xs) -> float:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def compute(run_dir: Path, items: dict[str, dict]) -> dict:
    judgments = {(j["system"], j["question_id"]): j["correct"] for j in read_jsonl(run_dir / "judgments.jsonl")}
    systems = {p.stem: read_jsonl(p) for p in sorted(run_dir.glob("*.jsonl")) if p.name != "judgments.jsonl"}
    out: dict = {"systems": {}, "n_questions": {}}
    correct_by: dict[str, dict[str, bool]] = {}

    for name, recs in systems.items():
        recs = [r for r in recs if (name, r["question_id"]) in judgments]
        correct = {r["question_id"]: judgments[(name, r["question_id"])] for r in recs}
        correct_by[name] = correct
        by_type = defaultdict(list)
        for r in recs:
            by_type[r["question_type"]].append(int(correct[r["question_id"]]))
        answerable = [r for r in recs if not is_abstention(r["question_id"])]
        cites = [citation_scores(r, items[r["question_id"]]) for r in answerable]
        n_raw = sum(r.get("n_raw_claims", 0) for r in recs)
        acc = [int(correct[r["question_id"]]) for r in recs]
        out["systems"][name] = {
            "n": len(recs),
            "accuracy": mean(acc),
            "accuracy_ci95": bootstrap_ci(acc),
            "accuracy_by_type": {t: {"accuracy": mean(v), "n": len(v)} for t, v in sorted(by_type.items())},
            "abstention_accuracy": mean([int(correct[r["question_id"]]) for r in recs if is_abstention(r["question_id"])]),
            "citation_precision_session": mean(c["precision"] for c in cites),
            "citation_recall_session": mean(c["recall"] for c in cites),
            # session-level provenance (Mem0) cannot be scored at turn level
            "citation_turn_recall": mean(c["turn_recall"] for r, c in zip(answerable, cites)
                                         if r.get("provenance") != "session"),
            "answers_with_citations": mean([int(bool(r["cited_sessions"])) for r in answerable]),
            "invalid_citation_rate": mean([len(r["invalid_citations"]) / max(1, len(r["invalid_citations"]) + len(r["cited_turns"]))
                                           for r in recs]),
            "unsupported_claim_rate": sum(len(r.get("dropped_claims", [])) for r in recs) / n_raw if n_raw else None,
            "tokens_per_query": mean([r["input_tokens"] + r["output_tokens"] for r in recs]),
            "input_tokens_per_query": mean([r["input_tokens"] for r in recs]),
            "latency_p50_s": percentile([r["latency_s"] for r in recs], 50),
            "latency_p95_s": percentile([r["latency_s"] for r in recs], 95),
            "cost_per_query_usd": mean([r["cost_usd"] for r in recs]),
            "ingest_tokens_per_question": mean([r["ingest"]["input_tokens"] + r["ingest"]["output_tokens"]
                                                for r in recs if "ingest" in r]) if any("ingest" in r for r in recs) else None,
            "ingest_cost_per_question_usd": mean([r["ingest"]["cost_usd"] for r in recs if "ingest" in r])
            if any("ingest" in r for r in recs) else None,
            "extract_failed_sessions": sum(r["ingest"].get("extract_failed", 0) for r in recs if "ingest" in r),
        }

    if REFERENCE in correct_by:
        ref = correct_by[REFERENCE]
        for name, other in correct_by.items():
            if name == REFERENCE:
                continue
            common = sorted(set(ref) & set(other))
            out["systems"][name]["mcnemar_vs_ours"] = {
                "n_paired": len(common),
                # both systems' accuracy on the shared questions: the fair comparison when one ran on a slice
                "ref_accuracy_paired": mean([int(ref[q]) for q in common]),
                "other_accuracy_paired": mean([int(other[q]) for q in common]),
                **mcnemar_exact([ref[q] for q in common], [other[q] for q in common])}
    return out
