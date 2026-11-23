"""mem: ingest sessions, ask cited questions, inspect provenance, list facts. State lives in one SQLite file.

  mem ingest --ns demo --file sessions.json        # [{"session_id", "date", "turns": [{"role","content"}]}]
  mem ingest --ns demo --session-text "user: I moved to Pune" --date "2024/03/01 (Fri) 10:00"
  mem ask --ns demo "Where do I live?"
  mem inspect <answer_id>
  mem facts --ns demo [--all]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from datetime import datetime
from pathlib import Path

from memory.data import Turn, load_config


def parse_session_text(text: str) -> list[dict]:
    turns = []
    for line in text.strip().splitlines():
        role, _, content = line.partition(":")
        if role.strip().lower() in ("user", "assistant") and content.strip():
            turns.append({"role": role.strip().lower(), "content": content.strip()})
        elif turns:
            turns[-1]["content"] += "\n" + line
    return turns


def to_turns(store, ns: str, sessions: list[dict]) -> list[Turn]:
    start = store.session_count(ns)
    out = []
    for i, s in enumerate(sorted(sessions, key=lambda s: s["date"])):
        alias = f"S{start + i}"
        for j, t in enumerate(s["turns"]):
            out.append(Turn(f"{alias}:T{j}", alias, s.get("session_id", alias), s["date"], j, t["role"], t["content"], False))
    return out


def ctx_for(args):
    from eval.run import Ctx
    from memory.llm import LLM
    cfg = load_config(args.config) | {"store_path": args.db}
    return Ctx(cfg, LLM(concurrency=cfg["concurrency"]))


async def cmd_ingest(args) -> None:
    from memory.ingest import ingest
    ctx = ctx_for(args)
    if args.file:
        sessions = json.loads(Path(args.file).read_text())
    else:
        date = args.date or datetime.now().strftime("%Y/%m/%d (%a) %H:%M")
        sessions = [{"date": date, "turns": parse_session_text(args.session_text)}]
    usage = await ingest(ctx.store, ctx.llm, ctx.embedder, args.ns, to_turns(ctx.store, args.ns, sessions), ctx.cfg)
    print(f"ingested {len(sessions)} session(s) into '{args.ns}': {usage['n_facts']} facts, "
          f"{usage['input_tokens'] + usage['output_tokens']} tokens, ${usage['cost_usd']:.4f}")


async def cmd_ask(args) -> None:
    from memory.system import answer_question
    ctx = ctx_for(args)
    date = args.date or datetime.now().strftime("%Y/%m/%d (%a) %H:%M")
    out = await answer_question(ctx, args.ns, args.question, date)
    answer_id = uuid.uuid4().hex[:8]
    ctx.store.save_answer(answer_id, args.ns, args.question, out)
    print(out["answer"])
    for c in out["claims"]:
        print(f"  - {c['text']}  [{', '.join(c['citations'])}]")
    if out["dropped_claims"]:
        print(f"  ({len(out['dropped_claims'])} unsupported claim(s) dropped)")
    print(f"answer id: {answer_id}   (mem inspect {answer_id})")


def cmd_inspect(args) -> None:
    from memory.store import Store
    store = Store(args.db)
    ns, question, out = store.get_answer(args.answer_id)
    facts = {f["fact_id"]: f for f in store.get_facts(ns)}
    turns = {t.turn_id: t for t in store.get_turns(ns)}
    print(f"Q: {question}\nA: {out['answer']}\n")
    for c in out["claims"]:
        print(f"claim: {c['text']}")
        for cid in c["citations"]:
            if cid in facts:
                print(f"  [{cid}] fact ({facts[cid]['valid_from']}): {facts[cid]['text']}")
                tids = facts[cid]["source_turns"]
            else:
                tids = [cid]
            for tid in tids:
                t = turns[tid]
                print(f"    [{tid}] session {t.session_id} ({t.session_date}) {t.role}: {t.content}")
        print()
    for c in out["dropped_claims"]:
        print(f"DROPPED (no valid citation): {c['text']}  cited {c['citations']}")


def cmd_facts(args) -> None:
    from memory.store import Store
    for f in Store(args.db).get_facts(args.ns):
        if f["superseded_by"] and not args.all:
            continue
        tag = f"  [superseded {f['superseded_at']} by {f['superseded_by']}]" if f["superseded_by"] else ""
        print(f"{f['fact_id']:>5} {f['valid_from']}  {f['text']}{tag}  <- {', '.join(f['source_turns'])}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="mem", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="memory.db")
    ap.add_argument("--config", default="configs/main.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest")
    p.add_argument("--ns", required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--file")
    src.add_argument("--session-text")
    p.add_argument("--date")
    p = sub.add_parser("ask")
    p.add_argument("--ns", required=True)
    p.add_argument("question")
    p.add_argument("--date", help="question date (default: now)")
    p = sub.add_parser("inspect")
    p.add_argument("answer_id")
    p = sub.add_parser("facts")
    p.add_argument("--ns", required=True)
    p.add_argument("--all", action="store_true", help="include superseded facts")
    args = ap.parse_args()
    {"ingest": lambda: asyncio.run(cmd_ingest(args)), "ask": lambda: asyncio.run(cmd_ask(args)),
     "inspect": lambda: cmd_inspect(args), "facts": lambda: cmd_facts(args)}[args.cmd]()


if __name__ == "__main__":
    main()
