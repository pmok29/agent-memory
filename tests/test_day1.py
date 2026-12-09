import asyncio
import json
import sqlite3
from types import SimpleNamespace

import pytest

from eval.select_subset import select
from memory.answer import cited_turn_ids, format_turns
from memory.data import alias_map, iter_turns
from memory.llm import LLM, cost_usd
from memory.store import Store

ITEM = {
    "question_id": "q1",
    "question_type": "knowledge-update",
    "question": "Where do I live?",
    "question_date": "2023/06/01 (Thu) 10:00",
    "haystack_session_ids": ["late", "early"],
    "haystack_dates": ["2023/05/20 (Sat) 10:00", "2023/05/01 (Mon) 09:00"],
    "haystack_sessions": [
        [{"role": "user", "content": "I moved to Pune.", "has_answer": True}, {"role": "assistant", "content": "Nice!"}],
        [{"role": "user", "content": "I live in Delhi."}],
    ],
}


def test_turn_ids_are_chronological():
    turns = list(iter_turns(ITEM))
    assert [t.turn_id for t in turns] == ["S0:T0", "S1:T0", "S1:T1"]
    assert turns[0].session_id == "early" and turns[1].has_answer
    assert alias_map(ITEM) == {"S0": "early", "S1": "late"}


def test_store_roundtrip_and_persistence(tmp_path):
    import numpy as np
    from memory.llm import usage
    db = tmp_path / "m.db"
    turns = iter_turns(ITEM)
    Store(db).commit_ingest("q1", turns, [], np.zeros((3, 4), np.float32), np.zeros((0, 4)), [], usage([], {}))
    Store(db).commit_ingest("other", turns, [], np.zeros((3, 4), np.float32), np.zeros((0, 4)), [], usage([], {}))
    s = Store(db)  # fresh connection, like a new process
    assert s.new_turns("q1", turns) == []
    assert [t.turn_id for t in s.get_turns("q1")] == ["S0:T0", "S1:T0", "S1:T1"]
    assert s.get_turns("q1")[0] == turns[0].__class__(**{**turns[0].__dict__, "has_answer": False})
    assert {t.session_alias: t.session_id for t in s.get_turns("q1")} == {"S0": "early", "S1": "late"}
    assert s.bm25("q1", "turn", "Where did I move? Pune", 5) == ["S1:T0"]  # scoped to the namespace
    assert s.bm25("q1", "turn", "what is the", 5) == []  # stopwords only


def test_format_and_citations():
    text = format_turns(list(iter_turns(ITEM)))
    assert "### Session S0 (2023/05/01 (Mon) 09:00)\n[S0:T0] user: I live in Delhi." in text
    claims = [{"text": "a", "citations": ["[S1:T0], S9:T9", "F3"]}, {"text": "b", "citations": ["S1:T0"]}]
    valid = {"S0:T0", "S1:T0", "S1:T1"}
    assert cited_turn_ids(claims, valid, {"F3": ["S0:T0"]}) == (["S1:T0", "S0:T0"], ["S9:T9"])


def test_cost_tiers():
    prices = {"m": [{"max_input": 100, "input": 1.0, "output": 2.0}, {"max_input": None, "input": 5.0, "output": 10.0}]}
    assert cost_usd(prices, "m", 100, 10) == (100 * 1 + 10 * 2) / 1e6
    assert cost_usd(prices, "m", 101, 10) == (101 * 5 + 10 * 10) / 1e6


def test_llm_cache_hits_skip_api(tmp_path):
    calls = []

    class FakeMessages:
        async def create(self, **req):
            calls.append(req)
            return SimpleNamespace(
                stop_reason="end_turn", _request_id="r",
                content=[SimpleNamespace(type="text", text=json.dumps({"ok": True}))],
                usage=SimpleNamespace(input_tokens=10, output_tokens=2),
            )

    llm = LLM(tmp_path / "c.sqlite", client=SimpleNamespace(messages=FakeMessages()))
    r1 = asyncio.run(llm.complete("m", "hi", schema={"type": "object"}))
    r2 = asyncio.run(llm.complete("m", "hi", schema={"type": "object"}))
    assert len(calls) == 1 and not r1.cached and r2.cached and r2.latency_s >= 0 and r2.json() == {"ok": True}
    assert calls[0]["output_config"]["format"]["type"] == "json_schema"


def test_llm_truncation_cached_and_raises(tmp_path):
    import pytest
    from memory.llm import LLMError
    calls = []

    class FakeMessages:
        async def create(self, **req):
            calls.append(req)
            return SimpleNamespace(stop_reason="max_tokens", _request_id="r",
                                   content=[SimpleNamespace(type="text", text='{"a":')],
                                   usage=SimpleNamespace(input_tokens=10, output_tokens=2))

    llm = LLM(tmp_path / "c.sqlite", client=SimpleNamespace(messages=FakeMessages()))
    for _ in range(2):
        with pytest.raises(LLMError):
            asyncio.run(llm.complete("m", "hi", schema={"type": "object"}))
    assert len(calls) == 1  # the paid failure is not re-sent


def test_read_jsonl_skips_partial_line(tmp_path):
    from memory.data import read_jsonl
    p = tmp_path / "x.jsonl"
    p.write_text('{"question_id": "a"}\n{"question_id": "b", "qu')
    assert read_jsonl(p) == [{"question_id": "a"}]


def test_subset_disjoint_and_stratified():
    items = {}
    for t in ("a", "b"):
        for i in range(40):
            items[f"{t}{i}"] = {"question_type": t}
        items[f"{t}x_abs"] = {"question_type": t}
    main, pilot = select(items, per_type_main=10, per_type_pilot=3, seed=1)
    assert len(main) == 20 and len(pilot) == 6 and not set(main) & set(pilot)
    assert sum(q.endswith("_abs") for q in pilot) == 2  # pilot forces one per type
    assert select(items, 10, 3, 1) == (main, pilot)


def test_llm_concurrent_identical_calls_share_one_request(tmp_path):
    calls = []

    class SlowMessages:
        async def create(self, **req):
            calls.append(req)
            await asyncio.sleep(0.01)
            return SimpleNamespace(stop_reason="end_turn", _request_id="r",
                                   content=[SimpleNamespace(type="text", text="{}")],
                                   usage=SimpleNamespace(input_tokens=1, output_tokens=1))

    llm = LLM(tmp_path / "c.sqlite", client=SimpleNamespace(messages=SlowMessages()))

    async def both():
        return await asyncio.gather(llm.complete("m", "x"), llm.complete("m", "x"))
    asyncio.run(both())
    assert len(calls) == 1


def test_budget_guard_refuses_calls_past_cap_and_persists_spend(tmp_path):
    import pytest
    from memory.llm import BudgetExceeded

    calls = []

    class FakeMessages:
        async def create(self, **req):
            calls.append(req)
            return SimpleNamespace(stop_reason="end_turn", _request_id="r",
                                   content=[SimpleNamespace(type="text", text="ok")],
                                   usage=SimpleNamespace(input_tokens=1_000_000, output_tokens=0))

    prices = {"claude-x": [{"max_input": None, "input": 1.0, "output": 1.0}]}
    path = tmp_path / "c.sqlite"
    client = SimpleNamespace(messages=FakeMessages())
    llm = LLM(path, client=client, prices=prices, budget_usd=1.5)
    asyncio.run(llm.complete("claude-x", "a", max_tokens=10))  # costs $1.00
    assert llm.spent_usd == pytest.approx(1.0)
    with pytest.raises(BudgetExceeded):  # worst case ~$1 + max_tokens would cross $1.50
        asyncio.run(llm.complete("claude-x", "b", max_tokens=600_000))
    assert len(calls) == 1
    # cached call is still free and allowed
    assert asyncio.run(llm.complete("claude-x", "a", max_tokens=10)).cached
    # a fresh client sees the spend already recorded in the cache
    llm2 = LLM(path, client=client, prices=prices, budget_usd=1.5)
    assert llm2.spent_usd == pytest.approx(1.0)
    # unpriced paid model is refused outright; open models are never guarded
    with pytest.raises(BudgetExceeded):
        asyncio.run(llm2.complete("claude-unknown", "c", max_tokens=10))
    assert len(calls) == 1


def test_prompt_cache_pricing_and_request(tmp_path):
    import pytest
    seen = []

    class FakeMessages:
        async def create(self, **req):
            seen.append(req)
            return SimpleNamespace(stop_reason="end_turn", _request_id="r",
                                   content=[SimpleNamespace(type="text", text="ok")],
                                   usage=SimpleNamespace(input_tokens=1000, output_tokens=10,
                                                         cache_read_input_tokens=8000, cache_creation_input_tokens=0))

    prices = {"claude-x": [{"max_input": None, "input": 1.0, "output": 2.0}]}
    llm = LLM(tmp_path / "c.sqlite", client=SimpleNamespace(messages=FakeMessages()), prices=prices, budget_usd=1.0)
    r = asyncio.run(llm.complete("claude-x", "hi", system="SYS", max_tokens=10))
    assert seen[0]["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert r.input_tokens == 9000 and r.cache_read_tokens == 8000
    expected = (1000 + 8000 * 0.1) * 1.0 / 1e6 + 10 * 2.0 / 1e6
    assert llm.spent_usd == pytest.approx(expected)
    assert cost_usd(prices, "claude-x", 9000, 10, 0, 8000) == pytest.approx((1000 + 8000 * 1.25 + 20) / 1e6)
    # cache key ignores cache_control: same request is a local cache hit, and spend survives a restart
    assert asyncio.run(llm.complete("claude-x", "hi", system="SYS", max_tokens=10)).cached
    assert LLM(tmp_path / "c.sqlite", prices=prices, budget_usd=1.0).spent_usd == pytest.approx(expected)


def test_spend_counts_rows_written_by_older_code(tmp_path):
    """Older checkouts insert into the 4-column llm_cache without an llm_model row; spend still prices them."""
    prices = {"claude-x": [{"max_input": None, "input": 1.0, "output": 2.0}]}
    path = tmp_path / "c.sqlite"
    LLM(path, prices=prices, budget_usd=1.0)  # creates both tables
    old = sqlite3.connect(path)
    with old:
        old.execute("INSERT INTO llm_cache VALUES (?, ?, ?, ?)",
                    ("k", json.dumps({"model": "claude-x"}), "ok", json.dumps({"input_tokens": 1000, "output_tokens": 10})))
    assert LLM(path, prices=prices, budget_usd=1.0).spent_usd == pytest.approx((1000 + 20) / 1e6)
