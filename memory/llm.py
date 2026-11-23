"""Async Claude client where every call goes through a SQLite cache.

The cache key is the sha256 of the full request body, so a rerun with identical
inputs costs nothing and returns identical output. The original latency is
stored with the response so reruns still report real latency.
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


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cached: bool

    def json(self) -> dict | list:
        return json.loads(self.text)


class LLM:
    def __init__(self, cache_path: Path = DEFAULT_CACHE, concurrency: int = 6, client=None, thinking: str = "disabled"):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache_path, check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, request TEXT, response TEXT, usage_json TEXT)"
        )
        self.client = client or anthropic.AsyncAnthropic(max_retries=8)
        self.sem = asyncio.Semaphore(concurrency)
        self.thinking = thinking

    async def complete(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        schema: dict | None = None,
        max_tokens: int = 4096,
    ) -> LLMResult:
        req: dict = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "thinking": {"type": self.thinking},
        }
        if system:
            req["system"] = system
        if schema:
            req["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        key = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()

        row = self.db.execute("SELECT response, usage_json FROM llm_cache WHERE key = ?", (key,)).fetchone()
        if row:
            u = json.loads(row[1])
            return LLMResult(row[0], model, u["input_tokens"], u["output_tokens"], u["latency_s"], cached=True)

        async with self.sem:
            t0 = time.perf_counter()
            resp = await self.client.messages.create(**req)
            latency = time.perf_counter() - t0
        if resp.stop_reason not in ("end_turn", "stop_sequence"):
            raise RuntimeError(f"{model} stopped with {resp.stop_reason} (request {resp._request_id})")
        text = next(b.text for b in resp.content if b.type == "text")
        usage = {
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "latency_s": latency,
        }
        self.db.execute(
            "INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, ?)",
            (key, json.dumps(req), text, json.dumps(usage)),
        )
        self.db.commit()
        return LLMResult(text, model, usage["input_tokens"], usage["output_tokens"], latency, cached=False)


def cost_usd(prices: dict, model: str, input_tokens: int, output_tokens: int) -> float:
    """Price a call using the first tier whose max_input covers the prompt size."""
    for tier in prices[model]:
        if tier["max_input"] is None or input_tokens <= tier["max_input"]:
            return (input_tokens * tier["input"] + output_tokens * tier["output"]) / 1e6
    raise ValueError(f"no price tier for {model}")
