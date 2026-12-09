"""Run one system over a subset: results/raw/<run_id>/<system>.jsonl (one record per question, resumable)."""
from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
from pathlib import Path

from memory.data import alias_map, load_config, load_dataset, load_subset, read_jsonl, session_of
from memory.llm import usage
from memory.system import Ctx

SYSTEMS = {
    "fc": "baselines.full_context",
    "rag": "baselines.rag",
    "ours": "memory.system",
    "mem0": "baselines.mem0_adapter",
}


def make_record(item: dict, system: str, out: dict, prices: dict) -> dict:
    """Common fields plus everything else the system returned (answer, claims, diagnostics...).
    Token, latency, cost and `cached` fields cover answer time only; ingestion is in the separate `ingest` field."""
    out = dict(out)
    calls = out.pop("llm")
    aliases = alias_map(item)
    cited_sessions = {aliases.get(session_of(t)) for t in out["cited_turns"]}
    u = usage(calls, prices)
    return {
        "question_id": item["question_id"],
        "question_type": item["question_type"],
        "system": system,
        **out,
        "cited_sessions": sorted(s for s in cited_sessions if s),
        "input_tokens": u["input_tokens"],
        "output_tokens": u["output_tokens"],
        "latency_s": u["latency_s"],
        "cost_usd": u["cost_usd"],
        "cached": all(c.cached for c in calls),
    }


def take_per_type(qids: list[str], items: dict, n: int) -> list[str]:
    """First n questions of each type, in subset order: a stratified slice for budget-limited runs."""
    seen: dict[str, int] = {}
    out = []
    for q in qids:
        t = items[q]["question_type"]
        if seen.get(t, 0) < n:
            seen[t] = seen.get(t, 0) + 1
            out.append(q)
    return out


async def run(cfg: dict, system: str, limit: int | None, per_type: int | None = None) -> Path:
    """Output is named after the system, or cfg['name'] for ablation configs."""
    items = load_dataset(cfg, verify=True)
    qids = load_subset(cfg)
    if per_type:
        qids = take_per_type(qids, items, per_type)
    qids = qids[:limit]
    name = cfg.get("name", system)
    out_path = Path("results/raw") / cfg["run_id"] / f"{name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["question_id"] for r in read_jsonl(out_path)}
    todo = [q for q in qids if q not in done]
    print(f"{name}: {len(done)} done, {len(todo)} to run -> {out_path}")

    ctx = Ctx(cfg)
    fn = importlib.import_module(SYSTEMS[system]).run
    questions = asyncio.Semaphore(2 * cfg["concurrency"])  # bound in-flight questions so records flush steadily

    async def one(qid: str):
        async with questions:
            try:
                return make_record(items[qid], name, await fn(items[qid], ctx), cfg["prices"])
            except Exception as e:  # keep going; a failed question is retried on the next run
                print(f"  FAILED {qid}: {type(e).__name__}: {e}", file=sys.stderr)

    failed = 0
    with out_path.open("a") as f:
        if out_path.stat().st_size and not out_path.read_bytes().endswith(b"\n"):
            f.write("\n")  # a killed run may have left a partial last line
        for coro in asyncio.as_completed([one(q) for q in todo]):
            rec = await coro
            if rec is None:
                failed += 1
                continue
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  {rec['question_id']} in={rec['input_tokens']} out={rec['output_tokens']} ${rec['cost_usd']:.4f}")
    if failed:
        print(f"{failed} questions failed; rerun to retry them", file=sys.stderr)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    ap.add_argument("--limit", type=int, help="only the first N subset questions (smoke tests)")
    ap.add_argument("--run-id", help="override the config's run_id (results/raw/<run_id>/)")
    ap.add_argument("--per-type", type=int, help="only the first N questions of each type (budget-limited runs)")
    args = ap.parse_args()
    asyncio.run(run(load_config(args.config, args.run_id), args.system, args.limit, args.per_type))


if __name__ == "__main__":
    main()
