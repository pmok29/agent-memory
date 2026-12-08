"""Async Claude client where every call goes through a SQLite cache.

The cache key is the sha256 of the full request body, so a rerun with identical inputs costs nothing and
returns identical output. Concurrent identical requests share one API call. The original latency is stored
with the response so reruns still report real latency.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import anthropic

DEFAULT_CACHE = Path("cache/llm_cache.sqlite")
OK_STOPS = ("end_turn", "stop_sequence")
OPENROUTER_PREFIX = "openrouter/"  # e.g. "openrouter/qwen/qwen3-30b-a3b-instruct-2507" (hosted open models)
OLLAMA_PREFIX = "ollama/"  # e.g. "ollama/qwen3:4b" routes to a local Ollama server
OLLAMA_NUM_CTX = 12288  # fits a 4B model's KV cache in 8 GB RAM


class BudgetExceeded(RuntimeError):
    """A paid Anthropic call was refused because it could push total spend past the configured budget."""


class LLMError(RuntimeError):
    """A response that stopped abnormally (truncated, refused). .result keeps its usage so it is still costed."""

    def __init__(self, msg: str, result: "LLMResult"):
        super().__init__(msg)
        self.result = result


def connect(path: str | Path) -> sqlite3.Connection:
    """SQLite connection tuned for many small writes from one process."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, check_same_thread=False)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    return db


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cached: bool
    cache_read_tokens: int = 0  # prompt-cache reads/writes, included in input_tokens (Anthropic only)
    cache_write_tokens: int = 0

    def json(self) -> dict | list:
        return json.loads(self.text)


class LLM:
    def __init__(self, cache_path: Path = DEFAULT_CACHE, concurrency: int = 6, client=None,
                 prices: dict | None = None, budget_usd: float | None = None):
        self.db = connect(cache_path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, request TEXT, response TEXT, usage_json TEXT)"
        )
        # Hard cap on Anthropic spend across all runs. Every paid call is in the cache table, so total spend is
        # recomputed from it at startup. Before each call we reserve a worst-case cost (generous prompt-token
        # estimate + full max_tokens); a call that could cross the budget raises BudgetExceeded instead of running.
        self.prices, self.budget_usd = prices or {}, budget_usd
        self.spent_usd = self._anthropic_spend() if budget_usd is not None else 0.0
        self.reserved_usd = 0.0
        self._client = client  # Anthropic client, built on first Claude call (local-only runs need no key)
        self._ollama = None
        self._openrouter = None
        self.sem = asyncio.Semaphore(concurrency)
        self.inflight: dict[str, asyncio.Future] = {}

    def _anthropic_spend(self) -> float:
        total = 0.0
        for req, usage in self.db.execute("SELECT request, usage_json FROM llm_cache"):
            model = json.loads(req)["model"]
            if not is_paid_anthropic(model):
                continue
            u = json.loads(usage)
            tiers = self.prices.get(model)
            if tiers is None:  # unknown Claude model in the cache: price it at the dearest configured rate
                tiers = [max((t for ts in self.prices.values() for t in ts), key=lambda t: t["output"])]
            total += cost_usd({model: tiers}, model, u["input_tokens"], u["output_tokens"],
                              u.get("cache_read_tokens", 0), u.get("cache_write_tokens", 0))
        return total

    def _worst_case_usd(self, req: dict) -> float:
        est_input = len(json.dumps(req)) // 3 + 100  # ~3 chars/token over-estimates English prompts
        tiers = self.prices.get(req["model"])
        if tiers is None:
            raise BudgetExceeded(f"no price configured for {req['model']}; refusing to make an uncosted paid call")
        return cost_usd({req["model"]: tiers}, req["model"], est_input, req["max_tokens"])

    async def complete(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        schema: dict | None = None,
        max_tokens: int = 16000,
        thinking: str = "disabled",
    ) -> LLMResult:
        """One cached call. Truncated or refused responses are cached too (so they are never paid for twice)
        and raise LLMError on every attempt; change the request (e.g. max_tokens) to retry."""
        req: dict = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "thinking": {"type": thinking},
        }
        if system:
            req["system"] = system
        if schema:
            req["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        key = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()

        row = self.db.execute("SELECT response, usage_json FROM llm_cache WHERE key = ?", (key,)).fetchone()
        if row:
            text, usage, cached = row[0], json.loads(row[1]), True
        else:
            shared = key in self.inflight  # an identical request is already running: reuse its result
            if not shared:
                fut = asyncio.ensure_future(self._call(key, req, schema is not None))
                fut.add_done_callback(lambda _: self.inflight.pop(key, None))
                self.inflight[key] = fut
            text, usage = await asyncio.shield(self.inflight[key])
            cached = shared
        res = LLMResult(text, model, usage["input_tokens"], usage["output_tokens"], usage["latency_s"], cached,
                        usage.get("cache_read_tokens", 0), usage.get("cache_write_tokens", 0))
        if usage.get("stop_reason", "end_turn") not in OK_STOPS:
            raise LLMError(f"{model} stopped with {usage['stop_reason']} (request {usage.get('request_id')})", res)
        return res

    async def _call(self, key: str, req: dict, expect_json: bool) -> tuple[str, dict]:
        model = req["model"]
        backend = (self._call_ollama if model.startswith(OLLAMA_PREFIX)
                   else self._call_openrouter if model.startswith(OPENROUTER_PREFIX) else self._call_anthropic)
        guarded = self.budget_usd is not None and is_paid_anthropic(model)
        async with self.sem:
            reserve = 0.0
            if guarded:
                reserve = self._worst_case_usd(req)
                if self.spent_usd + self.reserved_usd + reserve > self.budget_usd:
                    raise BudgetExceeded(f"budget ${self.budget_usd:.2f}: spent ${self.spent_usd:.4f}, "
                                         f"in flight ${self.reserved_usd:.4f}, this call up to ${reserve:.4f}")
                self.reserved_usd += reserve
            try:
                t0 = time.perf_counter()
                text, usage = await backend(req)
                usage["latency_s"] = time.perf_counter() - t0
            finally:
                self.reserved_usd -= reserve
            if guarded:
                self.spent_usd += cost_usd(self.prices, model, usage["input_tokens"], usage["output_tokens"],
                                           usage.get("cache_read_tokens", 0), usage.get("cache_write_tokens", 0))
        if usage["stop_reason"] in OK_STOPS and expect_json:
            json.loads(text)  # malformed JSON raises here and is not cached, so a rerun retries it
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, ?)",
                            (key, json.dumps(req), text, json.dumps(usage)))
        return text, usage

    async def _call_anthropic(self, req: dict) -> tuple[str, dict]:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(max_retries=8)
        body = dict(req)
        if "system" in body:  # cache the fixed system prompt; billing only, so it stays out of the cache key
            body["system"] = [{"type": "text", "text": body["system"], "cache_control": {"type": "ephemeral"}}]
        resp = await self._client.messages.create(**body)
        text = next((b.text for b in resp.content if b.type == "text"), "")
        read = getattr(resp.usage, "cache_read_input_tokens", None) or 0
        write = getattr(resp.usage, "cache_creation_input_tokens", None) or 0
        # usage.input_tokens excludes cached tokens; record the full prompt size and the cached parts separately
        return text, {"input_tokens": resp.usage.input_tokens + read + write, "output_tokens": resp.usage.output_tokens,
                      "cache_read_tokens": read, "cache_write_tokens": write,
                      "stop_reason": resp.stop_reason, "request_id": resp._request_id}

    async def _call_openrouter(self, req: dict) -> tuple[str, dict]:
        """Hosted open-weight model via OpenRouter's OpenAI-compatible API. Needs OPENROUTER_API_KEY."""
        if self._openrouter is None:
            import os
            import openai
            self._openrouter = openai.AsyncOpenAI(base_url="https://openrouter.ai/api/v1",
                                                  api_key=os.environ["OPENROUTER_API_KEY"], max_retries=8)
        messages = ([{"role": "system", "content": req["system"]}] if "system" in req else []) + req["messages"]
        kwargs: dict = {}
        schema = req.get("output_config", {}).get("format", {}).get("schema")
        if schema:
            kwargs["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": "output", "strict": True, "schema": schema}}
        resp = await self._openrouter.chat.completions.create(
            model=req["model"][len(OPENROUTER_PREFIX):], messages=messages, max_tokens=req["max_tokens"],
            temperature=0, **kwargs,
            # Only route to hosts that honour the schema; never let a host silently ignore it.
            extra_body={"provider": {"require_parameters": True}},
        )
        choice = resp.choices[0]
        stop = {"stop": "end_turn", "length": "max_tokens"}.get(choice.finish_reason, choice.finish_reason)
        return choice.message.content or "", {"input_tokens": resp.usage.prompt_tokens,
                                              "output_tokens": resp.usage.completion_tokens,
                                              "stop_reason": stop, "request_id": resp.id}

    async def _call_ollama(self, req: dict) -> tuple[str, dict]:
        """Local open-source model via Ollama, for cheap dry runs. Same request shape, mapped to Ollama's API."""
        if self._ollama is None:
            import ollama
            self._ollama = ollama.AsyncClient()
        messages = ([{"role": "system", "content": req["system"]}] if "system" in req else []) + req["messages"]
        fmt = req.get("output_config", {}).get("format", {}).get("schema")
        resp = await self._ollama.chat(
            model=req["model"][len(OLLAMA_PREFIX):], messages=messages, format=fmt,
            think=req["thinking"]["type"] != "disabled",
            options={"temperature": 0, "num_ctx": OLLAMA_NUM_CTX, "num_predict": req["max_tokens"]},
        )
        stop = {"stop": "end_turn", "length": "max_tokens"}.get(resp.done_reason, resp.done_reason)
        if resp.prompt_eval_count >= OLLAMA_NUM_CTX - 16:  # Ollama silently drops the start of over-long prompts
            stop = "context_overflow"
        return resp.message.content, {"input_tokens": resp.prompt_eval_count, "output_tokens": resp.eval_count,
                                      "stop_reason": stop, "request_id": None}


def is_paid_anthropic(model: str) -> bool:
    return not model.startswith((OLLAMA_PREFIX, OPENROUTER_PREFIX))


CACHE_WRITE_MULT, CACHE_READ_MULT = 1.25, 0.1  # Anthropic 5-minute prompt cache, relative to the input price


def cost_usd(prices: dict, model: str, input_tokens: int, output_tokens: int,
             cache_read: int = 0, cache_write: int = 0) -> float:
    """Price a call using the first tier whose max_input covers the prompt size. input_tokens is the full prompt;
    cache_read/cache_write are the parts served from / written to the prompt cache. Local models are free."""
    if model.startswith(OLLAMA_PREFIX):
        return 0.0
    for tier in prices[model]:
        if tier["max_input"] is None or input_tokens <= tier["max_input"]:
            fresh = input_tokens - cache_read - cache_write
            billed_in = fresh + cache_write * CACHE_WRITE_MULT + cache_read * CACHE_READ_MULT
            return (billed_in * tier["input"] + output_tokens * tier["output"]) / 1e6
    raise ValueError(f"no price tier for {model}")


def usage(results: list[LLMResult], prices: dict) -> dict:
    """Aggregate token, latency and dollar usage over calls.

    Cached and shared calls count at their original cost on purpose: each question is costed as if the system
    had run on it alone, independent of our cache. Actual spend is the sum over the cache table."""
    return {
        "calls": len(results),
        "input_tokens": sum(r.input_tokens for r in results),
        "output_tokens": sum(r.output_tokens for r in results),
        "latency_s": sum(r.latency_s for r in results),
        "cost_usd": sum(cost_usd(prices, r.model, r.input_tokens, r.output_tokens, r.cache_read_tokens,
                                 r.cache_write_tokens) for r in results),
        "cache_read_tokens": sum(r.cache_read_tokens for r in results),
    }
