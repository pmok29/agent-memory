"""Config and LongMemEval loading, plus the canonical turn-id scheme shared by every system."""
from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import yaml

ABSTAIN_ANSWER = "The information is not mentioned in our past conversations."
DATE_FMT = "%Y/%m/%d (%a) %H:%M"  # LongMemEval date format, e.g. "2023/05/20 (Sat) 02:21"


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_env(path: str | Path = ".env") -> None:
    """Load KEY=VALUE lines from a git-ignored .env into the environment (existing variables win)."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def load_config(path: str | Path) -> dict:
    """Load YAML. A config with `extends: <path>` (relative to this file) is deep-merged over that base.
    Also loads API keys from .env."""
    load_env()
    cfg = yaml.safe_load(Path(path).read_text())
    base = cfg.pop("extends", None)
    return _merge(load_config(Path(path).parent / base), cfg) if base else cfg


@lru_cache(maxsize=2)
def _load_json(path: str) -> list[dict]:
    return json.loads(Path(path).read_bytes())


def trim_haystack(item: dict, max_sessions: int) -> dict:
    """Keep the gold sessions plus seeded random distractors, up to max_sessions, in original order.
    Only for local dry runs on small-context models; real runs use the full haystack."""
    ids = item["haystack_session_ids"]
    answer_ids = set(item["answer_session_ids"])
    gold = [i for i, sid in enumerate(ids) if sid in answer_ids]
    others = [i for i in range(len(ids)) if i not in set(gold)]
    rng = random.Random(item["question_id"])
    keep = set(gold) | set(rng.sample(others, max(0, min(len(others), max_sessions - len(gold)))))
    pick = lambda xs: [x for i, x in enumerate(xs) if i in keep]
    return {**item, **{k: pick(item[k]) for k in ("haystack_session_ids", "haystack_dates", "haystack_sessions")}}


def load_dataset(cfg: dict, verify: bool = False) -> dict[str, dict]:
    """Return {question_id: item}. With verify=True, check the file hash pinned in config.
    If cfg sets haystack.max_sessions, every haystack is trimmed (dry runs only)."""
    ds = cfg["dataset"]
    path = ds["local_path"]
    if verify:  # always from disk, so a replaced file is caught; parses the same bytes it hashed
        raw = Path(path).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != ds["sha256"]:
            raise ValueError(f"{path} sha256 {digest} != pinned {ds['sha256']}")
        data = json.loads(raw)
    else:
        data = _load_json(path)
    items = {q["question_id"]: q for q in data}
    max_sessions = cfg.get("haystack", {}).get("max_sessions")
    if max_sessions:
        items = {qid: trim_haystack(q, max_sessions) for qid, q in items.items()}
    return items


def read_jsonl(path: Path) -> list[dict]:
    """Parse a jsonl file, skipping a partial line left by an interrupted write."""
    if not Path(path).exists():
        return []
    rows = []
    for line in Path(path).read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def add_config_args(ap, default: str | None = None) -> None:
    """--config, plus --run-id to write/read results/raw/<run_id>/ without a separate config file
    (e.g. main-v2 and its ablations: --config configs/ablations/no_bm25.yaml --run-id main-v2)."""
    ap.add_argument("--config", default=default, required=default is None)
    ap.add_argument("--run-id", help="override the config's run_id")


def config_from_args(args) -> dict:
    cfg = load_config(args.config)
    return cfg | {"run_id": args.run_id} if args.run_id else cfg


def run_dir(cfg: dict) -> Path:
    return Path("results/raw") / cfg["run_id"]


def system_outputs(run: Path) -> dict[str, list[dict]]:
    """{system name: records} for every system output file in a run directory (everything but judgments)."""
    return {p.stem: read_jsonl(p) for p in sorted(run.glob("*.jsonl")) if p.name != "judgments.jsonl"}


def load_subset(cfg: dict) -> list[str]:
    return json.loads(Path(cfg["subset"]).read_text())


def is_abstention(question_id: str) -> bool:
    return question_id.endswith("_abs")


@dataclass(frozen=True)
class Turn:
    turn_id: str  # "S{i}:T{j}": a citation label only, never parsed back
    session_alias: str  # "S{i}"
    session_idx: int  # i = chronological session index within the namespace
    session_id: str  # original session id
    session_date: str
    idx: int  # j = turn index within the session
    role: str
    content: str
    has_answer: bool = False


def session_of(turn_id: str) -> str:
    """'S3:T4' -> 'S3'."""
    return turn_id.split(":")[0]


def now_date() -> str:
    return datetime.now().strftime(DATE_FMT)


def make_turns(sessions: list[tuple[str, str, list[dict]]], start: int = 0) -> list[Turn]:
    """The one place turn ids are minted. sessions = [(session_id, date, turns)], already in chronological order."""
    out = []
    for i, (sid, date, turns) in enumerate(sessions, start):
        for j, t in enumerate(turns):
            out.append(Turn(f"S{i}:T{j}", f"S{i}", i, sid, date, j, t["role"], t["content"], bool(t.get("has_answer"))))
    return out


def sessions_chronological(item: dict) -> list[tuple[str, str, list[dict]]]:
    """(session_id, date, turns) sorted by date (stable for ties). DATE_FMT sorts correctly as a string."""
    rows = zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"])
    return sorted(rows, key=lambda r: r[1])


def alias_map(item: dict) -> dict[str, str]:
    """session alias ("S3") -> original session id."""
    return {f"S{i}": sid for i, (sid, _, _) in enumerate(sessions_chronological(item))}


def iter_turns(item: dict) -> list[Turn]:
    return make_turns(sessions_chronological(item))
