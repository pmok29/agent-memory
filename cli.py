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
import hashlib
import json
import uuid
from pathlib import Path

from memory.answer import format_fact
from memory.data import load_config, make_turns, now_date
from memory.store import Store


def parse_session_text(text: str) -> list[dict]:
    turns = []
    for line in text.strip().splitlines():
        role, _, content = line.partition(":")
        if role.strip().lower() in ("user", "assistant") and content.strip():
            turns.append({"role": role.strip().lower(), "content": content.strip()})
        elif turns:
            turns[-1]["content"] += "\n" + line
    return turns


def session_rows(sessions: list[dict], known: set[str]) -> list[tuple[str, str, list[dict]]]:
    """(session_id, date, turns) for sessions not stored yet, chronological. Sessions without an id get a
    content hash, so ingesting the same file twice is a no-op."""
    rows = []
    for s in sessions:
        sid = s.get("session_id") or hashlib.sha256(json.dumps([s["date"], s["turns"]]).encode()).hexdigest()[:12]
        if sid not in known:
            rows.append((sid, s["date"], s["turns"]))
            known.add(sid)
    return sorted(rows, key=lambda r: r[1])


def ctx_for(args):
    from memory.system import Ctx
    return Ctx(load_config(args.config) | {"store_path": args.db})


async def cmd_ingest(args) -> None:
    from memory.ingest import ingest
    ctx = ctx_for(args)
    if args.file:
        sessions = json.loads(Path(args.file).read_text())
    else:
        sessions = [{"date": args.date, "turns": parse_session_text(args.session_text)}]
    rows = session_rows(sessions, ctx.store.known_session_ids(args.ns))
    if any(not turns for _, _, turns in rows):
        raise SystemExit("a session has no turns; write lines as 'user: ...' / 'assistant: ...'")
    latest = ctx.store.latest_session_date(args.ns)
    if latest and rows and rows[0][1] < latest:
        # Session order is chronology for supersession; inserting into the past would let old facts win.
        raise SystemExit(f"session dated {rows[0][1]} is older than the newest stored session ({latest}); "
                         "sessions must be ingested in date order")
    turns = make_turns(rows, start=ctx.store.session_count(args.ns))
    u = await ingest(ctx.store, ctx.llm, ctx.embedder, args.ns, turns, ctx.cfg)
    print(f"ingested {len(rows)} new session(s) into '{args.ns}' ({len(sessions) - len(rows)} already stored): "
          f"{u['n_facts']} facts, {u['input_tokens'] + u['output_tokens']} tokens, ${u['cost_usd']:.4f}")


async def cmd_ask(args) -> None:
    from memory.system import answer_question
    ctx = ctx_for(args)
    out, _ = await answer_question(ctx, args.ns, args.question, args.date)
    answer_id = uuid.uuid4().hex[:8]
    ctx.store.save_answer(answer_id, args.ns, args.question, out)
    print(out["answer"])
    for c in out["claims"]:
        print(f"  - {c['text']}  [{', '.join(c['citations'])}]")
    if out["dropped_claims"]:
        print(f"  ({len(out['dropped_claims'])} unsupported claim(s) dropped)")
    print(f"answer id: {answer_id}   (mem inspect {answer_id})")


def cmd_inspect(args) -> None:
    store = Store(args.db)
    ns, question, out = store.get_answer(args.answer_id)
    facts = {f["fact_id"]: f for f in store.get_facts(ns)}
    turns = {t.turn_id: t for t in store.get_turns(ns)}
    print(f"Q: {question}\nA: {out['answer']}\n")
    for c in out["claims"]:
        print(f"claim: {c['text']}")
        for cid in c["citations"]:
            if cid in facts:
                print(f"  fact {format_fact(facts[cid])}")
            for tid in facts[cid]["source_turns"] if cid in facts else [cid]:
                t = turns.get(tid)
                if t is None:
                    print(f"    [{tid}] unknown id (not in this namespace)")
                else:
                    print(f"    [{tid}] session {t.session_id} ({t.session_date}) {t.role}: {t.content}")
        print()
    for c in out["dropped_claims"]:
        print(f"DROPPED (no valid citation): {c['text']}  cited {c['citations']}")


def cmd_facts(args) -> None:
    for f in Store(args.db).get_facts(args.ns):
        if args.all or not f["superseded_by"]:
            print(f"{format_fact(f)}  <- {', '.join(f['source_turns'])}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="mem", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="memory.db")
    ap.add_argument("--config", default="configs/main.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest")
    p.set_defaults(func=cmd_ingest)
    p.add_argument("--ns", required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--file")
    src.add_argument("--session-text")
    p.add_argument("--date", default=now_date(), help="session date for --session-text (default: now)")

    p = sub.add_parser("ask")
    p.set_defaults(func=cmd_ask)
    p.add_argument("--ns", required=True)
    p.add_argument("question")
    p.add_argument("--date", default=now_date(), help="question date (default: now)")

    p = sub.add_parser("inspect")
    p.set_defaults(func=cmd_inspect)
    p.add_argument("answer_id")

    p = sub.add_parser("facts")
    p.set_defaults(func=cmd_facts)
    p.add_argument("--ns", required=True)
    p.add_argument("--all", action="store_true", help="include superseded facts")

    args = ap.parse_args()
    result = args.func(args)
    if asyncio.iscoroutine(result):
        asyncio.run(result)


if __name__ == "__main__":
    main()
