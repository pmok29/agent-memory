"""Rebuild every table from committed raw outputs, with no API calls:
results/raw/<run_id>/*.jsonl -> results/<run_id>/metrics.json + report.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.metrics import compute
from memory.data import load_config, load_dataset

ORDER = ["none", "fc", "rag", "mem0", "ours"]


def pct(x) -> str:
    return "—" if x is None or x != x else f"{100 * x:.1f}"


def num(x, fmt="{:,.0f}") -> str:
    return "—" if x is None or x != x else fmt.format(x)


def render(m: dict, cfg: dict) -> str:
    names = sorted(m["systems"], key=lambda s: (ORDER.index(s) if s in ORDER else len(ORDER), s))
    S = m["systems"]
    lines = [
        f"# Results: {cfg['run_id']}",
        "",
        f"Dataset `{cfg['dataset']['repo']}` @ `{cfg['dataset']['revision'][:10]}`, subset `{cfg['subset']}`. "
        f"Answer model `{cfg['models']['answer']}`, judge `{cfg['models']['judge']}`, embedder `{cfg['embedder']}`. "
        f"Retrieval budget {cfg['retrieval']['budget_tokens']} tokens.",
        "",
        "## Accuracy, cost and provenance",
        "",
        "| system | n | accuracy % (95% CI) | McNemar p vs ours | cite P (session) | cite R (session) | turn R "
        "| tokens/query | $/query | p50 / p95 latency s | ingest tokens/question | paired acc % this / ours (n) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in names:
        r = S[s]
        lo, hi = r["accuracy_ci95"]
        mc = r.get("mcnemar_vs_ours")
        paired = (f"{pct(mc['other_accuracy_paired'])} / {pct(mc['ref_accuracy_paired'])} ({mc['n_paired']})"
                  if mc else "—")
        lines.append(
            f"| {s} | {r['n']} | {pct(r['accuracy'])} ({pct(lo)}–{pct(hi)}) | {num(mc['p_value'], '{:.3f}') if mc else '—'} "
            f"| {pct(r['citation_precision_session'])} | {pct(r['citation_recall_session'])} | {pct(r['citation_turn_recall'])} "
            f"| {num(r['tokens_per_query'])} | {num(r['cost_per_query_usd'], '{:.4f}')} "
            f"| {num(r['latency_p50_s'], '{:.1f}')} / {num(r['latency_p95_s'], '{:.1f}')} | {num(r['ingest_tokens_per_question'])} "
            f"| {paired} |")
    failed = {s: S[s]["extract_failed_sessions"] for s in names if S[s].get("extract_failed_sessions")}
    if failed:
        lines += ["", "Sessions whose fact extraction was truncated or refused (raw turns still retrievable): "
                  + ", ".join(f"{s} {n}" for s, n in failed.items()) + "."]
    types = sorted({t for r in S.values() for t in r["accuracy_by_type"]})
    lines += ["", "## Accuracy by question type (%)", "",
              "| system | " + " | ".join(types) + " | abstention |", "|---" * (len(types) + 2) + "|"]
    for s in names:
        bt = S[s]["accuracy_by_type"]
        cells = [f"{pct(bt[t]['accuracy'])} (n={bt[t]['n']})" if t in bt else "—" for t in types]
        lines.append(f"| {s} | " + " | ".join(cells) + f" | {pct(S[s]['abstention_accuracy'])} |")
    lines += ["", "## Citation hygiene", "", "| system | answers with ≥1 citation % | invalid citation % | unsupported claims dropped % |",
              "|---|---|---|---|"]
    for s in names:
        r = S[s]
        lines.append(f"| {s} | {pct(r['answers_with_citations'])} | {pct(r['invalid_citation_rate'])} | {pct(r['unsupported_claim_rate'])} |")
    lines += ["", "Citation metrics exclude abstention questions. Precision averages over answers that cite at least one "
              "session; recall counts an uncited answer as 0. Ingestion is a one-time cost per haystack, reported separately.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", help="override the config's run_id")
    a = ap.parse_args()
    cfg = load_config(a.config, a.run_id)
    m = compute(Path("results/raw") / cfg["run_id"], load_dataset(cfg))
    out_dir = Path("results") / cfg["run_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=1) + "\n")
    (out_dir / "report.md").write_text(render(m, cfg))
    print(f"wrote {out_dir}/report.md")


if __name__ == "__main__":
    main()
