"""MEM0 baseline: Mem0 open source (mem0ai), configured with OUR answer/extraction model and embedder.

Each session is added in chronological order under user_id = question_id; at question time we search Mem0,
pack its memories into the same token budget as RAG/OURS and answer with the shared cited-answer prompt.

Controlled-comparison details:
- Mem0's LLM calls go through our cached, budget-guarded LLM client (same model as OURS extraction, same
  4K output cap), so they are costed, never paid twice, and cannot overrun budget_usd.
- Embeddings use our embedder model (bge-small) through Mem0's own HuggingFace embedder.
- The OSS release stamps every extraction prompt with today's date (its `timestamp` argument is platform-only).
  That would break temporal questions and change the prompt daily, so we pass each session's real date as both
  the observation and current date.
- Mem0 memories carry no turn-level provenance; each memory maps to its source session (from add-time metadata).
  Session citation metrics are comparable; turn recall is not, and the report omits it (provenance="session").
- Telemetry is disabled.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from itertools import groupby
from pathlib import Path

os.environ.setdefault("MEM0_TELEMETRY", "False")
# Mem0's NLP extras use multiprocessing; a fork after the HF tokenizers thread pool has started deadlocks the next
# encode() (seen: every worker blocked on the embedder lock at 0% CPU). Single-threaded tokenization avoids it.
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("MEM0_DIR", str(Path("cache/mem0-home").resolve()))

import mem0.memory.main as mem0_main  # noqa: E402
from mem0 import Memory  # noqa: E402

from memory.answer import answer, cited_turn_ids  # noqa: E402
from memory.data import Turn, iter_turns  # noqa: E402
from memory.llm import LLMError, usage  # noqa: E402
from memory.retrieve import est_tokens  # noqa: E402

MAX_TOKENS = 4096  # same value as memory.extract.MAX_TOKENS, kept separate so tuning ours never changes Mem0
EMBED_DIMS = 384  # bge-small-en-v1.5

# Session date of the add() running on this thread. Mem0 builds the extraction prompt itself, so the date reaches
# the patched prompt builder this way; everything else per question lives on that question's CachedLLM.
_local = threading.local()
_orig_prompt = mem0_main.generate_additive_extraction_prompt


def _dated_prompt(*args, **kwargs):
    date = getattr(_local, "date", None)
    if date is not None:
        kwargs["current_date"] = kwargs["timestamp"] = date
    return _orig_prompt(*args, **kwargs)


mem0_main.generate_additive_extraction_prompt = _dated_prompt


class CachedLLM:
    """Mem0 LLM interface (generate_response) backed by our async cached client running on the event loop.
    One per question; collects that question's ingestion calls for costing."""

    def __init__(self, ctx, loop: asyncio.AbstractEventLoop):
        self.ctx, self.loop = ctx, loop
        self.results, self.failed = [], 0

    def generate_response(self, messages, response_format=None, tools=None, tool_choice="auto", **kwargs):
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system") or None
        prompt = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
        models = self.ctx.cfg["models"]
        coro = self.ctx.llm.complete(models["extract"], prompt, system=system, max_tokens=MAX_TOKENS,
                                     thinking=models["thinking"])
        try:
            res = asyncio.run_coroutine_threadsafe(coro, self.loop).result()
        except LLMError as e:  # truncated/refused: still costed; Mem0 stores nothing for this session
            self.results.append(e.result)
            self.failed += 1
            return ""
        self.results.append(res)
        return res.text


_embedder = None
_embed_lock = threading.Lock()


class _SharedEmbedder:
    """One loaded embedding model shared by every per-question Mem0 instance."""

    def __init__(self, inner):
        self.inner, self.config = inner, inner.config

    def embed(self, text, memory_action=None):
        with _embed_lock:
            return self.inner.embed(text, memory_action)

    def embed_batch(self, texts, memory_action=None):
        with _embed_lock:
            return [self.inner.embed(t, memory_action) for t in texts]


def ingest_hash(cfg: dict) -> str:
    key = [version("mem0ai"), cfg["models"]["extract"], cfg["models"]["thinking"], cfg["embedder"], MAX_TOKENS]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:10]


def _memory(cfg: dict, path: Path, llm: CachedLLM) -> Memory:
    global _embedder
    config = {
        "vector_store": {"provider": "qdrant", "config": {"path": str(path / "qdrant"), "collection_name": "mem0",
                                                          "embedding_model_dims": EMBED_DIMS, "on_disk": True}},
        "embedder": {"provider": "huggingface", "config": {"model": cfg["embedder"], "embedding_dims": EMBED_DIMS}},
        "llm": {"provider": "anthropic", "config": {"model": cfg["models"]["extract"]}},  # replaced below
        "history_db_path": str(path / "history.db"),
    }
    orig_embed, orig_llm = mem0_main.EmbedderFactory.create, mem0_main.LlmFactory.create
    with _embed_lock:
        if _embedder is None:
            _embedder = _SharedEmbedder(orig_embed("huggingface", config["embedder"]["config"], config["vector_store"]["config"]))
    try:
        mem0_main.EmbedderFactory.create = staticmethod(lambda *a, **k: _embedder)
        mem0_main.LlmFactory.create = staticmethod(lambda *a, **k: llm)
        return Memory.from_config(config)
    finally:
        mem0_main.EmbedderFactory.create, mem0_main.LlmFactory.create = orig_embed, orig_llm


_build_lock = threading.Lock()  # factory patching above is process-global


def _ingest_and_search(item: dict, sessions: dict[str, list[Turn]], ctx, loop) -> tuple[list[dict], dict]:
    cfg, qid = ctx.cfg, item["question_id"]
    path = Path("cache") / f"mem0-{ingest_hash(cfg)}" / qid
    done = path / "ingest.json"
    llm = CachedLLM(ctx, loop)
    if not done.exists() and path.exists():
        shutil.rmtree(path)  # a crashed ingest: rebuild from scratch (every finished LLM call is cached)
    path.mkdir(parents=True, exist_ok=True)
    with _build_lock:
        mem = _memory(cfg, path, llm)
    try:
        if not done.exists():
            for alias, ts in sessions.items():  # chronological: aliases are minted in date order
                _local.date = ts[0].session_date
                try:
                    mem.add([{"role": t.role, "content": t.content} for t in ts], user_id=qid,
                            metadata={"session": alias, "session_date": ts[0].session_date})
                finally:
                    _local.date = None
            ing = usage(llm.results, cfg["prices"]) | {"extract_failed": llm.failed}
            done.write_text(json.dumps(ing))
        ing = json.loads(done.read_text())
        hits = mem.search(item["question"], top_k=cfg["retrieval"]["k"], filters={"user_id": qid})["results"]
        return hits, ing
    finally:
        mem.vector_store.client.close()


def pack_memories(hits: list[dict], budget: int) -> tuple[str, dict[str, str], int]:
    """Mem0's ranked memories -> context lines '[M3] (date) text' within the token budget."""
    lines, sources, used = [], {}, 0
    for i, h in enumerate(hits):
        md = h.get("metadata") or {}
        line = f"[M{i}] ({md.get('session_date', 'unknown date')}) {h['memory']}"
        cost = est_tokens(line) + 4
        if used + cost > budget:
            break
        lines.append(line)
        sources[f"M{i}"] = md.get("session", "")
        used += cost
    return "\n".join(lines), sources, used


# Mem0 is synchronous and each worker blocks on LLM calls that run on the event loop. Those calls need asyncio's
# default executor for DNS (getaddrinfo), so Mem0 must not occupy it: with asyncio.to_thread, 12 in-flight questions
# filled the 12-thread default pool and every request waited forever for a DNS thread (deadlock at 0% CPU).
_POOL = ThreadPoolExecutor(max_workers=32, thread_name_prefix="mem0")


async def run(item: dict, ctx) -> dict:
    loop = asyncio.get_running_loop()
    turns = iter_turns(item)
    sessions = {alias: list(ts) for alias, ts in groupby(turns, key=lambda t: t.session_alias)}
    hits, ing = await loop.run_in_executor(_POOL, _ingest_and_search, item, sessions, ctx, loop)
    context, mem_session, tokens = pack_memories(hits, ctx.cfg["retrieval"]["budget_tokens"])
    out, res = await answer(ctx.llm, ctx.cfg["models"], item["question"], item["question_date"], context)
    fact_sources = {mid: [t.turn_id for t in sessions.get(s, [])] for mid, s in mem_session.items()}
    valid, invalid = cited_turn_ids(out["claims"], {t.turn_id for t in turns}, fact_sources)
    return {**out, "cited_turns": valid, "invalid_citations": invalid, "llm": [res], "context_tokens": tokens,
            "ingest": ing, "provenance": "session", "n_memories": len(hits)}
