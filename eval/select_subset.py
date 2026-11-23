"""Seeded, stratified subset selection. Pilot and main are disjoint so tuning never touches the test set.

Within each question type, abstention questions are drawn at that type's natural rate. The pilot
takes at least one per type that has any, so the abstention path is exercised during tuning.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from memory.data import is_abstention, load_config, load_dataset


def draw(pool: list[str], n: int, rng: random.Random, min_abs: int = 0) -> list[str]:
    """Draw n ids from pool, keeping the abstention share of the pool (at least min_abs if available)."""
    abs_ids = sorted(q for q in pool if is_abstention(q))
    reg_ids = sorted(q for q in pool if not is_abstention(q))
    n_abs = min(len(abs_ids), max(min_abs, round(n * len(abs_ids) / len(pool))))
    return rng.sample(abs_ids, n_abs) + rng.sample(reg_ids, n - n_abs)


def select(items: dict[str, dict], per_type_main: int, per_type_pilot: int, seed: int) -> tuple[list[str], list[str]]:
    by_type: dict[str, list[str]] = defaultdict(list)
    for qid, q in items.items():
        by_type[q["question_type"]].append(qid)
    rng = random.Random(seed)
    main, pilot = [], []
    for qtype in sorted(by_type):
        pool = by_type[qtype]
        if len(pool) < per_type_main + per_type_pilot:
            raise ValueError(f"{qtype} has {len(pool)} questions, need {per_type_main + per_type_pilot}")
        chosen = draw(pool, per_type_main, rng)
        main += chosen
        rest = [q for q in pool if q not in set(chosen)]
        pilot += draw(rest, per_type_pilot, rng, min_abs=1)
    return sorted(main), sorted(pilot)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--per-type", type=int, default=25)
    ap.add_argument("--pilot-per-type", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    items = load_dataset(load_config(args.config), verify=True)
    main_ids, pilot_ids = select(items, args.per_type, args.pilot_per_type, args.seed)
    for name, ids in (("main", main_ids), ("pilot", pilot_ids)):
        out = Path(f"data/subset_{name}.json")
        out.write_text(json.dumps(ids, indent=1) + "\n")
        n_abs = sum(map(is_abstention, ids))
        print(f"{out}: {len(ids)} questions ({n_abs} abstention)")


if __name__ == "__main__":
    main()
