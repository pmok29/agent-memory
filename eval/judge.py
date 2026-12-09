"""LLM judge using the official LongMemEval answer-check prompts, copied verbatim from
src/evaluation/evaluate_qa.py at xiaowu0162/LongMemEval@9e0b455f4ef0e2ab8f2e582289761153549043fc.

Writes results/raw/<run_id>/judgments.jsonl with one row per (system, question_id). Resumable.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from memory.data import is_abstention, load_config, load_dataset
from memory.llm import LLM

_STD = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
_TEMPORAL = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
_KU = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
_PREF = "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
_ABS = "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."

TEMPLATES = {
    "single-session-user": _STD,
    "single-session-assistant": _STD,
    "multi-session": _STD,
    "temporal-reasoning": _TEMPORAL,
    "knowledge-update": _KU,
    "single-session-preference": _PREF,
}


def judge_prompt(item: dict, response: str) -> str:
    template = _ABS if is_abstention(item["question_id"]) else TEMPLATES[item["question_type"]]
    return template.format(item["question"], item["answer"], response)


def parse_verdict(text: str) -> bool:
    return "yes" in text.lower()  # same rule as the official script


async def judge_run(cfg: dict) -> Path:
    run_dir = Path("results/raw") / cfg["run_id"]
    out_path = run_dir / "judgments.jsonl"
    done = set()
    if out_path.exists():
        done = {(r["system"], r["question_id"]) for r in map(json.loads, out_path.open())}
    items = load_dataset(cfg)
    records = [
        r for p in sorted(run_dir.glob("*.jsonl")) if p.name != "judgments.jsonl"
        for r in map(json.loads, p.open()) if (r["system"], r["question_id"]) not in done
    ]
    model = cfg["models"]["judge"]
    llm = LLM(concurrency=cfg["concurrency"], prices=cfg["prices"], budget_usd=cfg.get("budget_usd"))

    async def one(r: dict) -> dict:
        res = await llm.complete(model, judge_prompt(items[r["question_id"]], r["answer"]), thinking="adaptive", max_tokens=2048)
        return {"system": r["system"], "question_id": r["question_id"], "judge_model": model,
                "raw": res.text, "correct": parse_verdict(res.text)}

    with out_path.open("a") as f:
        for coro in asyncio.as_completed([one(r) for r in records]):
            f.write(json.dumps(await coro) + "\n")
    print(f"judged {len(records)} new answers -> {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", help="override the config's run_id")
    a = ap.parse_args()
    asyncio.run(judge_run(load_config(a.config, a.run_id)))


if __name__ == "__main__":
    main()
