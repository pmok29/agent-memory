# agent-memory

**Persistent memory for LLM agents, with claim-level provenance, evaluated honestly on LongMemEval-S.**

The memory layer extracts timestamped facts from past conversations, marks old facts as superseded when they change, and answers with citations that resolve to the exact session and turn. The citations are checked in code. It is compared against full context, top-k RAG and Mem0 on 150 LongMemEval-S questions. Every system uses the same answer model, embedder, answer prompt and token budget, so the only thing that varies is the memory.

The repo's value is the controlled comparison, not a leaderboard number. The headline result for the full system is a tie with Mem0 and a loss to plain RAG, and it's reported as one.

<p align="center"><img src="docs/frontier.svg" alt="Accuracy vs tokens per query: full context 91.7% at 172K tokens; raw-turns-only 86.7%, RAG 84.7%, Mem0 81.3% and this system 80.7%, all at 4K to 6K tokens" width="720"></p>

## Results

150 LongMemEval-S questions (25 per type). Reader and extractor: Claude Haiku 5.5. Judge: Claude Sonnet 5.5, using the official LongMemEval prompts. Embedder: `bge-small-en-v1.5`. Memory budget: 3,000 tokens per question.

| System | n | Accuracy (95% CI) | Session citation precision | Tokens / query | Ingest tokens / question |
|---|---|---|---|---|---|
| Full context | 60 | 91.7% (83.3–98.3) | 92.5% | 171,996 | none |
| Top-k RAG | 150 | 84.7% (78.7–90.0) | 94.0% | 5,548 | none |
| Mem0 (OSS 2.2.1) | 150 | 81.3% (74.7–87.3) | 84.2% | 4,047 | 850,298 |
| **This system** | 150 | **80.7%** (74.0–86.7) | **94.7%** | 5,644 | **267,290** |
| This system, raw turns only (ablation) | 150 | 86.7% (81.3–92.0) | 93.2% | 5,587 | 267,290 |

**What holds up**

- **Full context is the ceiling.** It costs about 30x the tokens per query. On the 60 questions it ran, it beat this system 91.7% to 83.3%, though that isn't significant (McNemar p = 0.18).
- **No retrieval system significantly beats another.** Against this system, p = 0.29 for RAG and 1.00 for Mem0. With 150 questions, gaps of 2 to 4 points are noise.
- **This system ties Mem0 on accuracy, with cheaper ingestion and cleaner citations.** It reads 3.2x fewer tokens to build its memory, and 94.7% vs 84.2% of its citations point to the right conversation. No system made up a single citation id.

**What didn't work**

- **Extracted facts hurt.** The same retriever over raw turns only scored 86.7% (p = 0.078). [EVAL.md](EVAL.md#why-extracted-facts-hurt) traces four causes:
  - facts crowd the token budget
  - increments ("added a coin") can't supersede counts ("37 coins")
  - a superseded fact gets shown without the fact that replaced it
  - updates are rarely detected at all
- **A supersession bug was found after the run.** The parser dropped 63% of detected updates. It's fixed, and both runs are kept. Fixing it changed nothing (80.7% before and after); see [EVAL.md](EVAL.md#the-supersession-bug).

**Judge check:** a second grader (Claude Opus 5.5), blind to the verdicts, relabelled 50 answers: 25 the judge passed and 25 it failed. It agreed with all 25 passes and 19 of 25 fails, which is **96% agreement (kappa 0.84)** once reweighted to the real 5:1 mix. The judge never passed a wrong answer. It leans strict, mostly on preference questions, so accuracies are, if anything, understated. Details are in [EVAL.md](EVAL.md#judge-validation).

Full tables, per-type accuracy and ablations are in [results/main-v2/report.md](results/main-v2/report.md). Method and caveats are in [EVAL.md](EVAL.md), and the architecture is in [DESIGN.md](DESIGN.md).

## How it works

```
 ingest, once per session                                    ask, once per question
 turns ─► extract facts ─► supersession check ─► SQLite      question ─► BM25 + dense over facts and turns
          (1 LLM call)     (1 LLM call when       turns,                 ─► reciprocal rank fusion
                            candidates exist)     facts,                 ─► pack facts + source turns into 3K tokens
                                                  FTS5,                  ─► cited answer (1 LLM call)
                                                  vectors                ─► validator drops claims citing unseen ids
```

- **Facts** are atomic and self-contained (pronouns resolved), stamped with the session date, and linked to their source turns.
- **Supersession** marks a fact as replaced instead of deleting it, so history stays queryable and a wrong update can be undone.
- **Answers** are a list of claims, each citing ids like `F12` (a fact) or `S3:T4` (session 3, turn 4). Plain code drops any claim that cites an id the model was never shown. `mem inspect` walks claim → fact → original turn.
- **The LLM client** caches every call by request hash, so reruns cost nothing. It enforces a hard spend cap and prices prompt caching exactly.

## Try it

```bash
make setup                  # venv, dependencies, spaCy model for the Mem0 baseline
cp .env.example .env        # add ANTHROPIC_API_KEY
make test                   # 23 offline tests, no API key needed
```

```console
$ mem ingest --ns demo --session-text "user: I just moved to Pune for a new job" --date "2024/03/01 (Fri) 10:00"
$ mem ingest --ns demo --session-text "user: Work is going well. Also, I relocated to Mumbai last week" --date "2024/06/10 (Mon) 09:00"
$ mem ask --ns demo "Where do I live?"
You live in Mumbai. You relocated there in early June 2024, which replaced your earlier residence in Pune.
  - The user relocated to Mumbai (said on 2024/06/10).  [F2, S1:T0]
  - The earlier Pune residence (2024/03/01) was superseded by the later move to Mumbai.  [F0, F2]
$ mem facts --ns demo --all
[F0] (2024/03/01 (Fri) 10:00) The user recently moved to Pune for a new job. [SUPERSEDED on 2024/06/10 (Mon) 09:00 by F2]  <- S0:T0
[F1] (2024/03/01 (Fri) 10:00) The user recently started a new job in Pune.  <- S0:T0
[F2] (2024/06/10 (Mon) 09:00) The user relocated to Mumbai last week.  <- S1:T0
[F3] (2024/06/10 (Mon) 09:00) The user said work is going well.  <- S1:T0
```

Memory lives in one SQLite file, so it survives restarts.

## Reproduce the evaluation

```bash
make data subset                                    # pinned LongMemEval-S download (sha256 checked), seeded subsets
make report CONFIG=configs/main.yaml                # rebuild every table from the committed raw outputs, no API calls
scripts/run_main.sh                                 # the full main run; each stage stops if it overspends its estimate
make run SYSTEM=ours CONFIG=configs/main.yaml       # or one system: ours, rag, mem0, fc (PER_TYPE=10 for the FC slice)
make spend                                          # Anthropic spend so far vs the cap in configs/main.yaml
```

Every answer and every judgment is committed under `results/raw/`. Pass `--run-id <name>` to `eval.run`, `eval.judge` or `eval.report` to write a separate run (that's how `main-v2` was made).

## Repository layout

```
memory/        the memory layer: store, extraction, supersession, retrieval, answer prompt, validator, LLM client
baselines/     full_context.py, rag.py, mem0_adapter.py
eval/          run.py, judge.py, metrics.py, report.py, judge_audit.py, select_subset.py
configs/       main.yaml (models, prices, budget cap), pilot.yaml, ablations/
results/       raw/<run>/*.jsonl (every answer and judgment); <run>/report.md and metrics.json
scripts/       run_main.sh (the main run), plot_frontier.py (the chart above)
cli.py         the `mem` command
```

## Limitations

- **Sample size.** 150 questions gives confidence intervals of about ±6 points, and per-type numbers move 4 points per question.
- **Full context ran on a 60-question slice** to save money. Comparisons with it use only the questions both systems answered.
- **One reader model.** A stronger answer model might make better use of extracted facts, or need them less.
- **Mem0 setup.** Mem0 is the open-source release running with this repo's model and embedder. Its own published numbers use a different setup and aren't comparable.

## License

MIT. See [LICENSE](LICENSE).
