"""End-to-end OURS pipeline with a scripted fake LLM and a bag-of-words fake embedder (no network, no model)."""
import asyncio
import hashlib
import json
from types import SimpleNamespace

import numpy as np

from memory import extract, supersede
from memory.answer import SYSTEM as ANSWER_SYSTEM
from memory.data import ABSTAIN_ANSWER, load_config
from memory.llm import LLM
from memory.retrieve import rrf
from memory.store import Store
from memory.system import Ctx, run
from memory.validate import validate
from tests.test_day1 import ITEM


class FakeEmbedder:
    dim = 64

    async def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().replace(".", "").split():
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def scripted_client():
    """Answers by system prompt: extraction, supersession, answering."""
    def reply(req):
        system, prompt = req.get("system", ""), req["messages"][0]["content"]
        if isinstance(system, list):  # cacheable system block, as sent to the Anthropic API
            assert system[0]["cache_control"] == {"type": "ephemeral"}
            system = system[0]["text"]
        if system == extract.SYSTEM:
            if "Delhi" in prompt:
                return {"facts": [{"text": "The user lives in Delhi.", "entity": "user", "attribute": "home_city",
                                   "value": "Delhi", "source_turns": [0, 7]}]}
            return {"facts": [{"text": "The user moved to Pune.", "entity": "user", "attribute": "home city",
                               "value": "Pune", "source_turns": [0]}]}
        if system == supersede.SYSTEM:
            assert "NEW F1" in prompt and "OLD F0" in prompt
            return {"updates": [{"new": "F1", "old": ["F0", "F99"]}]}
        if system == ANSWER_SYSTEM:
            assert "[F0]" in prompt and "SUPERSEDED" in prompt and "[S1:T0]" in prompt
            return {"answer": "You live in Pune.", "abstain": False, "claims": [
                {"text": "The user moved to Pune.", "citations": ["F1"]},
                {"text": "Unsupported aside.", "citations": ["S7:T7"]}]}
        raise AssertionError(system[:40])

    async def create(**req):
        return SimpleNamespace(stop_reason="end_turn", _request_id="r",
                               content=[SimpleNamespace(type="text", text=json.dumps(reply(req)))],
                               usage=SimpleNamespace(input_tokens=100, output_tokens=10))
    return SimpleNamespace(messages=SimpleNamespace(create=create))


def test_ours_end_to_end(tmp_path):
    cfg = load_config("configs/pilot.yaml")
    llm = LLM(tmp_path / "c.sqlite", client=scripted_client())
    ctx = Ctx(cfg, llm, store=Store(tmp_path / "m.db"), embedder=FakeEmbedder())
    out = asyncio.run(run(ITEM, ctx))

    facts = {f["fact_id"]: f for f in ctx.store.get_facts("q1")}
    assert facts["F0"]["source_turns"] == ["S0:T0"]  # out-of-range turn index 7 dropped
    assert facts["F0"]["superseded_by"] == "F1" and facts["F0"]["superseded_at"] == "2023/05/20 (Sat) 10:00"
    assert facts["F1"]["superseded_by"] is None  # hallucinated F99 ignored

    assert out["answer"] == "You live in Pune."  # model's answer kept; only the unsupported claim is dropped
    assert [c["text"] for c in out["claims"]] == ["The user moved to Pune."]
    assert [c["text"] for c in out["dropped_claims"]] == ["Unsupported aside."]
    assert out["cited_turns"] == ["S1:T0"]  # F1 expanded to its source turn
    assert out["ingest"]["calls"] == 3

    # Persistence: a fresh Store on the same file sees the namespace and does not re-ingest.
    ctx = Ctx(cfg, llm, store=Store(tmp_path / "m.db"), embedder=FakeEmbedder())
    out2 = asyncio.run(run(ITEM, ctx))
    assert out2["ingest"]["calls"] == 3 and out2["answer"] == out["answer"]


def test_validator_abstains_when_nothing_supported():
    out, dropped = validate({"answer": "x", "abstain": False, "claims": [{"text": "x", "citations": ["F9"]}]}, {"F1"})
    assert out == {"answer": ABSTAIN_ANSWER, "claims": [], "abstain": True} and len(dropped) == 1


def test_rrf_rewards_agreement():
    assert rrf([["a", "b", "c"], ["b", "a"], ["b"]], k=60)[0] == "b"


def test_cli_flow_persists_across_processes(tmp_path, monkeypatch, capsys):
    """ingest -> (new process) ask -> inspect, using the real CLI functions with fakes injected."""
    import cli
    client = scripted_client()
    def fake_ctx(args):
        cfg = load_config(args.config) | {"store_path": args.db}
        return Ctx(cfg, LLM(tmp_path / "c.sqlite", client=client), embedder=FakeEmbedder())
    monkeypatch.setattr(cli, "ctx_for", fake_ctx)
    db = str(tmp_path / "m.db")
    sessions = [{"session_id": sid, "date": d, "turns": s} for sid, d, s in
                zip(ITEM["haystack_session_ids"], ITEM["haystack_dates"], ITEM["haystack_sessions"])]
    (tmp_path / "s.json").write_text(json.dumps(sessions))

    def main(*argv):
        monkeypatch.setattr("sys.argv", ["mem", "--db", db, "--config", "configs/pilot.yaml", *argv])
        cli.main()

    main("ingest", "--ns", "demo", "--file", str(tmp_path / "s.json"))
    main("ingest", "--ns", "demo", "--file", str(tmp_path / "s.json"))  # same file again: no-op
    assert "ingested 0 new session(s) into 'demo' (2 already stored)" in capsys.readouterr().out
    assert Store(db).session_count("demo") == 2
    main("ask", "--ns", "demo", "Where do I live?", "--date", "2023/06/01 (Thu) 10:00")
    answer_id = capsys.readouterr().out.split("answer id: ")[1].split()[0]
    main("inspect", answer_id)
    shown = capsys.readouterr().out
    assert "fact [F1] (2023/05/20 (Sat) 10:00) The user moved to Pune." in shown
    assert "session late (2023/05/20 (Sat) 10:00) user: I moved to Pune." in shown
    assert "DROPPED (no valid citation): Unsupported aside." in shown
    main("facts", "--ns", "demo", "--all")
    assert "[SUPERSEDED on 2023/05/20 (Sat) 10:00 by F1]" in capsys.readouterr().out


def test_cli_rejects_out_of_order_and_empty_sessions(tmp_path, monkeypatch):
    import pytest
    import cli
    client = scripted_client()
    monkeypatch.setattr(cli, "ctx_for", lambda args: Ctx(load_config(args.config) | {"store_path": args.db},
                                                          LLM(tmp_path / "c.sqlite", client=client), embedder=FakeEmbedder()))
    db = str(tmp_path / "m.db")

    def main(*argv):
        monkeypatch.setattr("sys.argv", ["mem", "--db", db, "--config", "configs/pilot.yaml", *argv])
        cli.main()

    main("ingest", "--ns", "d", "--session-text", "user: I moved to Pune.", "--date", "2023/05/20 (Sat) 10:00")
    with pytest.raises(SystemExit, match="older than the newest"):
        main("ingest", "--ns", "d", "--session-text", "user: I live in Delhi.", "--date", "2023/05/01 (Mon) 09:00")
    with pytest.raises(SystemExit, match="no turns"):
        main("ingest", "--ns", "d", "--session-text", "User - hello", "--date", "2023/06/01 (Thu) 09:00")


def test_store_path_changes_with_ingest_settings():
    from memory.system import ingest_hash
    cfg = load_config("configs/pilot.yaml")
    assert "{ingest_hash}" in cfg["store_path"]
    assert ingest_hash(cfg) != ingest_hash({**cfg, "supersede": {"threshold": 0.7}})
    assert ingest_hash(cfg) == ingest_hash(load_config("configs/ablations/no_bm25.yaml"))  # retrieval-only ablation shares memory


def test_truncated_extraction_keeps_turns_and_is_counted(tmp_path):
    """A session whose extraction is cut off (e.g. a repetition loop) still stores its turns; only its facts are lost."""
    from memory.data import iter_turns
    from memory.ingest import ingest
    base = scripted_client().messages.create

    async def create(**req):
        resp = await base(**req)
        if "Pune" in req["messages"][0]["content"]:
            resp.stop_reason = "max_tokens"
        return resp

    cfg = load_config("configs/pilot.yaml")
    llm = LLM(tmp_path / "c.sqlite", client=SimpleNamespace(messages=SimpleNamespace(create=create)))
    store = Store(tmp_path / "m.db")
    u = asyncio.run(ingest(store, llm, FakeEmbedder(), "q1", iter_turns(ITEM), cfg))
    assert u["extract_failed"] == 1 and u["n_facts"] == 1 and u["calls"] == 2  # truncated call still costed
    assert len(store.get_turns("q1")) == len(iter_turns(ITEM))
    assert store.ingest_usage("q1")["extract_failed"] == 1


def test_supersession_accepts_ids_or_fact_text():
    from memory.supersede import parse_updates
    by_id = {"F0": {"text": "The user moved to Pune."}, "F1": {"text": "The user has a cat."},
             "F2": {"text": "The user relocated to Mumbai."}}
    cands = {"F2": ["F0", "F1"]}
    as_ids = [{"new": "F2", "old": ["F0"]}]
    as_text = [{"new": "The user relocated to Mumbai.", "old": ["The user moved to Pune."]}]
    not_offered = [{"new": "F2", "old": ["F9", "Some other fact."]}, {"new": "F0", "old": ["F1"]}]
    assert parse_updates(as_ids, ["F2"], cands, by_id) == [("F0", "F2")]
    assert parse_updates(as_text, ["F2"], cands, by_id) == [("F0", "F2")]
    assert parse_updates(not_offered, ["F2"], cands, by_id) == []
