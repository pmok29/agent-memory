"""Hand-check the LLM judge on a sample of main-run answers. No API calls.

  export: write a blind label sheet (judge verdicts hidden) and a separate answer key.
  score:  read the filled-in sheet and report agreement with the judge.

The judge says "correct" far more often than "incorrect" (about 5:1), so a uniform sample would hold only a
handful of "incorrect" verdicts. We sample an equal number from each verdict, report agreement within each one
(how often a "correct" / "incorrect" verdict holds up), and reweight by each verdict's share of all judged
answers to estimate overall agreement and Cohen's kappa.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from memory.data import is_abstention, load_config, load_dataset, read_jsonl

SYSTEMS = ("ours", "rag", "mem0", "fc")  # ablations reuse OURS answers' style; keep the sheet to headline systems
RULES = {
    "temporal-reasoning": "Correct if it contains the answer. Off-by-one in day/week/month counts is fine.",
    "knowledge-update": "Correct if the updated (latest) answer is given, even alongside older information.",
    "single-session-preference": "Gold is a rubric. Correct if the response recalls and uses the user's personal "
                                 "information correctly; it need not cover every rubric point.",
}
STD_RULE = "Correct if it contains the gold answer or all steps to it. Only part of the required information is wrong."
ABS_RULE = "Unanswerable question. Correct only if the response says the information is missing or incomplete."
FIELDS = ["row", "question_type", "question", "gold", "rule", "response", "human_correct (y/n)", "notes"]


def _paths(cfg: dict) -> tuple[Path, Path, Path, Path]:
    out = Path("results") / cfg["run_id"] / "judge_audit"
    return Path("results/raw") / cfg["run_id"], out / "sheet.csv", out / "key.json", out / "agreement.json"


def sample(judgments: list[dict], per_verdict: int, seed: int) -> list[dict]:
    """per_verdict rows from each judge verdict, spread round-robin over (question type, system)."""
    rng = random.Random(seed)
    picked = []
    for verdict in (True, False):
        cells: dict[tuple, list] = defaultdict(list)
        for j in judgments:
            if j["correct"] is verdict:
                cells[(j["question_type"], j["system"])].append(j)
        for rows in cells.values():
            rng.shuffle(rows)
        order = sorted(cells)
        rng.shuffle(order)
        chosen: list[dict] = []
        while len(chosen) < per_verdict and any(cells.values()):
            for key in order:
                if cells[key] and len(chosen) < per_verdict:
                    chosen.append(cells[key].pop())
        picked += chosen
    rng.shuffle(picked)  # mix verdicts so row order gives nothing away
    return picked


def export(cfg: dict, per_verdict: int, seed: int) -> None:
    raw, sheet, key, _ = _paths(cfg)
    if sheet.exists():
        raise SystemExit(f"{sheet} exists; refusing to overwrite labels. Delete it to re-export.")
    items = load_dataset(cfg)
    answers = {(r["system"], r["question_id"]): r for s in SYSTEMS for r in read_jsonl(raw / f"{s}.jsonl")}
    judgments = [j | {"question_type": items[j["question_id"]]["question_type"]}
                 for j in read_jsonl(raw / "judgments.jsonl") if j["system"] in SYSTEMS]
    rows = sample(judgments, per_verdict, seed)
    sheet.parent.mkdir(parents=True, exist_ok=True)
    with sheet.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i, j in enumerate(rows, 1):
            item, qid = items[j["question_id"]], j["question_id"]
            w.writerow({"row": i, "question_type": item["question_type"] + (" (abstention)" if is_abstention(qid) else ""),
                        "question": item["question"], "gold": item["answer"],
                        "rule": ABS_RULE if is_abstention(qid) else RULES.get(item["question_type"], STD_RULE),
                        "response": answers[(j["system"], qid)]["answer"], "human_correct (y/n)": "", "notes": ""})
    counts = Counter(j["correct"] for j in judgments)
    key.write_text(json.dumps({
        "seed": seed, "per_verdict": per_verdict,
        "population": {"judged_correct": counts[True], "judged_incorrect": counts[False]},
        "rows": [{"row": i, "system": j["system"], "question_id": j["question_id"], "judge_correct": j["correct"]}
                 for i, j in enumerate(rows, 1)],
    }, indent=1))
    print(f"wrote {len(rows)} rows -> {sheet} (answer key: {key}; don't open it before labelling)")


def kappa(p: dict[tuple[bool, bool], float]) -> float:
    """Cohen's kappa from a joint distribution p[(judge, human)] that sums to 1."""
    po = p[(True, True)] + p[(False, False)]
    j1 = p[(True, True)] + p[(True, False)]
    h1 = p[(True, True)] + p[(False, True)]
    pe = j1 * h1 + (1 - j1) * (1 - h1)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score_rows(key: dict, labels: dict[int, bool]) -> dict:
    n = Counter()
    for r in key["rows"]:
        if r["row"] in labels:
            n[(r["judge_correct"], labels[r["row"]])] += 1
    pop = key["population"]
    share = {True: pop["judged_correct"] / (pop["judged_correct"] + pop["judged_incorrect"])}
    share[False] = 1 - share[True]
    stratum, joint = {}, {}
    for v in (True, False):
        total = n[(v, True)] + n[(v, False)]
        agree = n[(v, v)] / total if total else float("nan")
        stratum["judged_correct" if v else "judged_incorrect"] = {"n": total, "human_agrees": n[(v, v)],
                                                                   "agreement": agree}
        for h in (True, False):
            joint[(v, h)] = share[v] * (n[(v, h)] / total if total else 0)
    disagree = [{"row": r["row"], "system": r["system"], "question_id": r["question_id"],
                 "judge_correct": r["judge_correct"], "human_correct": labels[r["row"]]}
                for r in key["rows"] if r["row"] in labels and labels[r["row"]] != r["judge_correct"]]
    return {"labelled": sum(n.values()), "by_judge_verdict": stratum,
            "overall_agreement_reweighted": joint[(True, True)] + joint[(False, False)],
            "cohen_kappa_reweighted": kappa(joint),
            "judge_false_positive_rate_est": joint[(True, False)],  # judged correct, actually wrong
            "judge_false_negative_rate_est": joint[(False, True)],
            "raw_counts": {f"judge_{'y' if j else 'n'}_human_{'y' if h else 'n'}": c for (j, h), c in n.items()},
            "disagreements": disagree}


def score(cfg: dict) -> None:
    _, sheet, key_path, out = _paths(cfg)
    labels = {}
    with sheet.open(newline="") as f:
        for r in csv.DictReader(f):
            v = r["human_correct (y/n)"].strip().lower()
            if v:
                if v[0] not in "yn":
                    raise SystemExit(f"row {r['row']}: label must be y or n, got {v!r}")
                labels[int(r["row"])] = v[0] == "y"
    res = score_rows(json.loads(key_path.read_text()), labels)
    out.write_text(json.dumps(res, indent=1))
    s = res["by_judge_verdict"]
    print(f"labelled {res['labelled']} rows")
    print(f"  judge said correct:   human agrees {s['judged_correct']['human_agrees']}/{s['judged_correct']['n']}")
    print(f"  judge said incorrect: human agrees {s['judged_incorrect']['human_agrees']}/{s['judged_incorrect']['n']}")
    print(f"  overall agreement (reweighted) {res['overall_agreement_reweighted']:.1%}, "
          f"kappa {res['cohen_kappa_reweighted']:.2f} -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "score"])
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--per-verdict", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    cfg = load_config(a.config)
    export(cfg, a.per_verdict, a.seed) if a.cmd == "export" else score(cfg)


if __name__ == "__main__":
    main()
