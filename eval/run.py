"""Run one system over a subset: results/raw/<run_id>/<system>.jsonl (one record per question, resumable)."""
from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from memory.data import alias_map, load_config, load_dataset, load_subset, read_jsonl
from memory.llm import LLM, cost_usd

SYSTEMS = {
    "fc": "baselines.full_context",
    "rag": "baselines.rag",
    "ours": "memory.system",
}
EXTRA_FIELDS = ("raw_answer", "dropped_claims", "n_raw_claims", "context_tokens", "ingest")


@dataclass
class Ctx:
    cfg: dict
    llm: LLM

    @cached_property
    def store(self):
        from memory.store import Store
        return Store(self.cfg["store_path"])

    @cached_property
    def embedder(self):
        from memory.embed import Embedder
        return Embedder(self.cfg["embedder"])


def make_record(item: dict, system: str, out: dict, prices: dict) -> dict:
    aliases = alias_map(item)
    calls = out["llm"]
    cited_sessions = {aliases.get(t.split(":")[0]) for t in out["cited_turns"]}
    return {
        "question_id": item["question_id"],
        "question_type": item["question_type"],
        "system": system,
        "answer": out["answer"],
        "abstain": out["abstain"],
        "claims": out["claims"],
        "cited_turns": out["cited_turns"],
        "invalid_citations": out["invalid_citations"],
        "cited_sessions": sorted(s for s in cited_sessions if s),
        "input_tokens": sum(c.input_tokens for c in calls),
        "output_tokens": sum(c.output_tokens for c in calls),
        "latency_s": sum(c.latency_s for c in calls),
        "cost_usd": sum(cost_usd(prices, c.model, c.input_tokens, c.output_tokens) for c in calls),
        "cached": all(c.cached for c in calls),
        **{k: out[k] for k in EXTRA_FIELDS if k in out},
    }


async def run(cfg: dict, system: str, limit: int | None) -> Path:
    """Output is named after the system, or cfg['name'] for ablation configs."""
    items = load_dataset(cfg, verify=True)
    qids = load_subset(cfg)[:limit]
    name = cfg.get("name", system)
    out_path = Path("results/raw") / cfg["run_id"] / f"{name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["question_id"] for r in read_jsonl(out_path)}
    todo = [q for q in qids if q not in done]
    print(f"{name}: {len(done)} done, {len(todo)} to run -> {out_path}")

    ctx = Ctx(cfg, LLM(concurrency=cfg["concurrency"]))
    fn = importlib.import_module(SYSTEMS[system]).run

    async def one(qid: str):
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
    args = ap.parse_args()
    asyncio.run(run(load_config(args.config), args.system, args.limit))


if __name__ == "__main__":
    main()
