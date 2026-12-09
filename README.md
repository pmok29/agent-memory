# agent-memory

A persistent memory layer for LLM agents. It extracts timestamped facts from past conversations, marks old facts as superseded when they change, and answers with claim-level citations that point back to the exact session and turn.

It is evaluated on a reproducible 150-question subset of **LongMemEval-S** against three baselines: full context, top-k RAG and Mem0. Every system uses the same answer model, the same embedder and the same answer prompt, so the only thing that differs is the memory.

The point of the repo is the comparison, not a leaderboard number. The headline result is a loss, and it is reported as one.

## Results (main run, 150 questions)

Answer and extraction model: Claude Haiku 5.5. Judge: Claude Sonnet 5.5. Embedder: `BAAI/bge-small-en-v1.5`. Each retrieval system gets 3,000 tokens of memory context.

| System | n | Accuracy (95% CI) | Session citation precision | Tokens / query | Ingest tokens / question |
|---|---|---|---|---|---|
| Full context | 60 | 91.7% (83.3–98.3) | 92.5% | 171,996 | none |
| Top-k RAG | 150 | 84.7% (78.7–90.0) | 94.0% | 5,548 | none |
| Mem0 (OSS 2.2.1) | 150 | 81.3% (74.7–87.3) | 84.2% | 4,047 | 850,298 |
| **This system** | 150 | 80.7% (74.0–86.7) | 94.7% | 5,650 | 267,290 |
| This system, raw turns only (ablation) | 150 | 86.7% (81.3–92.0) | 93.2% | 5,590 | 267,290 |

What the numbers say:

- **No retrieval system beats another with statistical significance.** McNemar p-values against this system are 0.29 for RAG and 1.00 for Mem0. On the 60 questions full context also ran, it scored 91.7% to this system's 83.3% (p = 0.18).
- **Full context is the accuracy ceiling** at about 30x the tokens per query of any retrieval system.
- **Against Mem0, accuracy is the same but ingestion is cheaper and citations are cleaner.** This system reads 3.2x fewer tokens to build its memory (267K vs 850K per question), and its session citation precision is 94.7% vs 84.2%.
- **Extracted facts did not pay off on this benchmark.** The raw-turns-only ablation is the most accurate retrieval variant (86.7%, p = 0.078 vs the full system). Its gains are on knowledge-update, multi-session and preference questions. [EVAL.md](EVAL.md#why-extracted-facts-hurt) walks through the failures.

- **A supersession bug was found after the run and fixed.** The parser had been dropping 63% of detected updates. Fixing it didn't change accuracy (80.7% before and after). [EVAL.md](EVAL.md#the-supersession-bug) has both runs.

Full tables, per-type accuracy and ablations: [results/main-v2/report.md](results/main-v2/report.md) (the first run, before the fix, is in `results/main/`). Method, controls and caveats: [EVAL.md](EVAL.md). Architecture: [DESIGN.md](DESIGN.md).

**Judge check:** 50 answers (25 the judge passed, 25 it failed) were labelled by hand without seeing the judge's verdicts. Agreement: _pending, see [EVAL.md](EVAL.md#judge-validation)_.

## Quickstart

```bash
make setup                       # venv, dependencies, spaCy model for Mem0
cp .env.example .env             # add ANTHROPIC_API_KEY
make data subset                 # pinned LongMemEval-S download (sha256 checked), seeded subsets
make test                        # 22 offline tests
```

### Use it as a memory

```bash
mem ingest --ns demo --session-text "user: I just moved to Pune for a new job" --date "2024/03/01 (Fri) 10:00"
mem ingest --ns demo --session-text "user: Work is going well. Also, I relocated to Mumbai last week" --date "2024/06/10 (Mon) 09:00"
mem ask --ns demo "Where do I live?"      # "You live in Mumbai...", each claim citing a fact id and a turn like S1:T0
mem inspect <answer_id>                   # each claim -> fact -> source session and turn text
mem facts --ns demo --all                 # includes "[F0] ... moved to Pune ... [SUPERSEDED on 2024/06/10 by F2]"
```

State lives in one SQLite file, so killing the process and asking again gives the same answer.

### Reproduce the evaluation

```bash
make spend                                          # Claude spend so far vs the hard cap in configs/main.yaml
make run SYSTEM=ours CONFIG=configs/main.yaml       # also: rag, mem0, fc (add PER_TYPE=10 for the 60-question FC slice)
make judge report CONFIG=configs/main.yaml          # judge every answer, then rebuild the tables
scripts/run_main.sh                                 # the whole main run, stopping if a stage overspends
# --run-id <name> on eval.run / eval.judge / eval.report writes a separate run (main-v2 was made this way)
```

Every LLM call is cached in SQLite by request hash. Rerunning anything already run costs nothing, and `make report` rebuilds every table from the committed raw outputs in `results/raw/` with no API calls.

The whole project, including the pilot, the debugging runs and the judge, cost **$22.75** in Claude API spend. The main run accounts for about $18 of that.

## Repository layout

```
memory/        the memory layer: store, extraction, supersession, retrieval, answer prompt, validator, LLM client
baselines/     full_context.py, rag.py, mem0_adapter.py
eval/          run.py (systems), judge.py, metrics.py, report.py, judge_audit.py, select_subset.py
configs/       main.yaml (models, prices, budget cap), pilot.yaml, ablations/*.yaml
results/       raw/<run>/*.jsonl (every answer and judgment), <run>/report.md and metrics.json
cli.py         the `mem` command
SPEC.md        the original build spec
```

## Limitations

- 150 questions gives wide confidence intervals (about ±6 points). Differences of 2 to 4 points between retrieval systems are noise at this size.
- Full context ran on 60 of the 150 questions to save money. Comparisons with it use only the questions both systems answered.
- One answer model (Haiku 5.5). A stronger reader might use extracted facts better, or need them less.
- Mem0 is the open-source release running with this repo's model and embedder, not the hosted platform. Its published numbers use a different setup and are not comparable.
