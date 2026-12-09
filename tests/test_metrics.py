import json

from eval.metrics import compute, mcnemar_exact
from eval.report import render
from tests.test_day1 import ITEM


def rec(system, cited_sessions, cited_turns, **kw):
    return {"question_id": "q1", "question_type": "knowledge-update", "system": system, "answer": "x",
            "cited_sessions": cited_sessions, "cited_turns": cited_turns, "invalid_citations": [],
            "input_tokens": 100, "output_tokens": 10, "latency_s": 1.0, "cost_usd": 0.01, **kw}


def test_compute_and_render(tmp_path):
    item = {**ITEM, "answer_session_ids": ["late"]}
    (tmp_path / "ours.jsonl").write_text(json.dumps(rec("ours", ["late"], ["S1:T0"], n_raw_claims=2,
        dropped_claims=[{}], ingest={"input_tokens": 50, "output_tokens": 5, "cost_usd": 0.001})) + "\n")
    (tmp_path / "fc.jsonl").write_text(json.dumps(rec("fc", ["early", "late"], ["S0:T0"])) + "\n")
    (tmp_path / "judgments.jsonl").write_text(
        json.dumps({"system": "ours", "question_id": "q1", "correct": True}) + "\n"
        + json.dumps({"system": "fc", "question_id": "q1", "correct": False}) + "\n")
    m = compute(tmp_path, {"q1": item})
    ours, fc = m["systems"]["ours"], m["systems"]["fc"]
    assert ours["accuracy"] == 1 and fc["accuracy"] == 0
    assert ours["citation_precision_session"] == 1 and fc["citation_precision_session"] == 0.5
    assert ours["citation_turn_recall"] == 1 and fc["citation_turn_recall"] == 0  # has_answer turn is S1:T0
    assert ours["unsupported_claim_rate"] == 0.5 and ours["ingest_tokens_per_question"] == 55
    assert fc["mcnemar_vs_ours"]["only_ref_correct"] == 1
    cfg = {"run_id": "t", "dataset": {"repo": "r", "revision": "0123456789abc"}, "subset": "s",
           "models": {"answer": "a", "judge": "j"}, "embedder": "e", "retrieval": {"budget_tokens": 3000}}
    md = render(m, cfg)
    assert "| fc |" in md.split("| ours |")[0]  # baselines listed before ours


def test_mcnemar():
    assert mcnemar_exact([True] * 10, [False] * 10)["p_value"] < 0.01
    assert mcnemar_exact([True, False], [False, True])["p_value"] == 1.0


def test_judge_audit_scoring_reweights_by_verdict_share():
    from eval.judge_audit import score_rows
    key = {"population": {"judged_correct": 80, "judged_incorrect": 20},
           "rows": [{"row": i, "system": "s", "question_id": str(i), "judge_correct": i <= 4} for i in range(1, 9)]}
    # judged correct (rows 1-4): human agrees on 3; judged incorrect (rows 5-8): human agrees on 2
    labels = {1: True, 2: True, 3: True, 4: False, 5: False, 6: False, 7: True, 8: True}
    r = score_rows(key, labels)
    assert r["by_judge_verdict"]["judged_correct"]["agreement"] == 0.75
    assert r["by_judge_verdict"]["judged_incorrect"]["agreement"] == 0.5
    assert abs(r["overall_agreement_reweighted"] - (0.8 * 0.75 + 0.2 * 0.5)) < 1e-9
    assert len(r["disagreements"]) == 3
