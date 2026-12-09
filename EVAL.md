# Evaluation

How the memory layer was evaluated, what came out, and what went wrong along the way. Architecture is in [DESIGN.md](DESIGN.md). The generated tables are in [results/main-v2/report.md](results/main-v2/report.md).

## Setup

**Benchmark.** LongMemEval-S (`xiaowu0162/longmemeval-cleaned`, revision `98d7416c24`, file sha256 pinned in `configs/main.yaml` and checked on download). Each question comes with a haystack of about 50 chat sessions, around 170K tokens. The answer is buried in one or a few of them.

**Subsets.** `make subset` picks, with seed 42, a 150-question main subset (25 per question type) and a separate 30-question pilot subset (5 per type). They don't overlap. The pilot was used to fix bugs and one prompt rule; the main subset was run once per system, after the pilot. Seven main questions are abstention questions, where the right answer is that the information was never mentioned.

**Controls.** Every system uses:

- the same answer model: Claude Haiku 5.5, thinking off
- the same extraction model where a system extracts (this one and Mem0): Haiku 5.5, with a 4,096-token output cap
- the same embedder: `BAAI/bge-small-en-v1.5`
- the same answer prompt and output schema (`memory/answer.py`); only the memory block differs
- the same 3,000-token memory budget for every retrieval system

The MemDelta paper found that swapping only the embedder can flip "Mem0 beats RAG", so these are held fixed on purpose.

**Systems.**

| System | Memory given to the answerer |
|---|---|
| Full context (FC) | The whole haystack, every turn labelled with its id |
| Top-k RAG | Dense top-30 raw turns, packed into the budget |
| Mem0 | mem0ai 2.2.1 (open source), local Qdrant, spaCy entity linking, BM25 keyword search. Its top-30 memories are packed into the budget |
| This system | Hybrid BM25 + dense over facts and turns, RRF-fused, packed with source turns (see DESIGN.md) |

Mem0 adapter details (`baselines/mem0_adapter.py`): its LLM calls go through this repo's cached, spend-capped client. Out of the box the open-source release stamps every extraction prompt with today's date, so the adapter passes each session's real date instead. Mem0 keeps provenance at session level only, so its turn-level recall isn't reported.

FC ran on a stratified 60-question slice (10 per type) to save money, at about $0.086 per question. Comparisons with FC use only the questions both systems answered.

**Judge.** Claude Sonnet 5.5, using LongMemEval's official per-type judge prompts copied verbatim (`eval/judge.py`, from `evaluate_qa.py` at `9e0b455`). Verdicts are parsed the same way as the official script. See [Judge validation](#judge-validation).

## Metrics

- **Accuracy**, with 95% bootstrap confidence intervals.
- **McNemar exact test** against this system, on paired questions. Only questions where the two systems disagree count.
- **Session citation precision and recall**, scored against LongMemEval's evidence-session labels. Precision is averaged over answers that cite at least one session. For recall, an answer with no citations counts as 0. Abstention questions are excluded.
- **Turn recall**: the share of gold evidence turns that were cited. Not reported for Mem0.
- **Tokens, dollars and latency per query.** Ingestion is a one-time cost per haystack, reported separately.
- **Citation hygiene**: answers with at least one citation, made-up citation ids, and claims dropped by the validator.

## Results

Main run, 150 questions. This is the run after the supersession fix below ("v2"). FC, RAG and Mem0 don't use this system's store, so their outputs are the same as in the first run.

| System | n | Accuracy (95% CI) | Questions only it got right / only OURS got right | McNemar p | Cite P | Cite R | Tokens / query | $ / query |
|---|---|---|---|---|---|---|---|---|
| FC | 60 | 91.7% (83.3–98.3) | 7 / 2 | 0.180 | 92.5 | 90.6 | 171,996 | 0.0864 |
| RAG | 150 | 84.7% (78.7–90.0) | 14 / 8 | 0.286 | 94.0 | 93.4 | 5,548 | 0.0006 |
| Mem0 | 150 | 81.3% (74.7–87.3) | 23 / 22 | 1.000 | 84.2 | 89.1 | 4,047 | 0.0005 |
| **OURS** | 150 | 80.7% (74.0–86.7) | | | 94.7 | 89.7 | 5,644 | 0.0006 |

On the 60 questions FC answered, OURS scored 83.3%.

**Accuracy by question type (%)**, n = 25 per type (10 for FC):

| System | Knowledge update | Multi-session | Single-session assistant | Preference | Single-session user | Temporal | Abstention (n=7) |
|---|---|---|---|---|---|---|---|
| FC | 100 | 80 | 100 | 90 | 100 | 80 | 100 |
| RAG | 80 | 68 | 96 | 92 | 92 | 80 | 42.9 |
| Mem0 | 88 | 72 | 44 | 96 | 92 | 96 | 85.7 |
| OURS | 76 | 56 | 100 | 72 | 100 | 80 | 71.4 |
| OURS, turns only | 92 | 64 | 96 | 88 | 96 | 84 | 85.7 |

**Ingestion.** Per question, OURS made 66 LLM calls and read 267K tokens, for $0.039. Mem0 made 48 calls and read 850K tokens, for $0.042. Both had prompt caching. Mem0 sends a roughly 12K-token fixed prompt on every call, which is why it reads 3.2x the tokens for about the same cost once caching is on.

**Citations.** Made-up citation ids were 0% for every system. The validator dropped 0.3% of OURS's claims.

### What this supports

- **FC is the ceiling.** It used about 30x the tokens per query of any retrieval system, and on its 60 questions it beat OURS 7 to 2 on the disagreements. That isn't significant at this size (p = 0.18).
- **Among the retrieval systems, nothing is significantly better than anything else.** With about ±6-point confidence intervals, 150 questions can't separate 80.7% from 84.7%.
- **OURS and Mem0 tie on accuracy** (23 vs 22 questions only one got right). OURS reads 3.2x fewer tokens to ingest and has higher session citation precision (94.7% vs 84.2%).
- **The systems fail in different places.** Mem0 got 44% on questions about what the assistant said, because its extractor mostly stores facts about the user. RAG got 42.9% on abstention: with raw turns, it more often found something that looked like an answer. OURS was weakest on multi-session and preference questions.

### What it doesn't support

- Any claim that OURS beats RAG, Mem0 or FC on accuracy.
- Any claim that extracted facts or supersession help. Both ablations point the other way, though neither is significant.

## Ablations

Each switches off one part of OURS (`configs/ablations/`):

| Variant | Accuracy | McNemar p vs OURS |
|---|---|---|
| OURS | 80.7% | |
| No BM25 (dense only) | 82.7% | 0.648 |
| No supersession tags in the context | 82.7% | 0.375 |
| No citation validator | 81.3% | 1.000 |
| **Raw turns only (no extracted facts)** | **86.7%** | **0.078** |

The turns-only variant uses the same hybrid retriever and the same budget, just without facts. It got 15 questions right that OURS missed, and OURS got 6 it missed (p = 0.078). That is the closest any comparison came to significance, and it goes against the main design idea.

## Why extracted facts hurt

Going through the questions where turns-only was right and OURS was wrong turns up four mechanisms. These come from reading individual cases. None has been tested as a separate experiment.

1. **Facts crowd the budget.** Each packed fact brings its source turn and one neighbour on each side. At 3,000 tokens, a handful of facts uses up space that would otherwise hold more distinct turns. On multi-session counting questions ("how many model kits have I bought?"), OURS listed 4 of 5 kits and turns-only listed all 5.
2. **Increments don't supersede counts.** In 69fee5aa, the user has "37 pre-1920 coins" and later "added a 1915-S Barber quarter". That is an update to the count but not a replacement of the fact, so supersession, which only marks facts as replaced, never fires. The model answered 37; the expected answer was 38. Turns-only showed both raw turns and the model added them up.
3. **A superseded tag without its replacement.** In 184da446, the fix below correctly marked "on page 200" as superseded by a later fact. But that later fact didn't make it into the context, so the model saw only `[SUPERSEDED ... by F331]` and answered page 200 anyway. A fix would pull the replacing fact in alongside any superseded fact that gets shown.
4. **Supersession rarely fires.** Even after the fix, 294 of 58,474 facts (0.5%) are marked superseded across the 150 haystacks. Of 3,226 supersession calls, 2,871 found no update among the candidates. Knowledge-update questions depend on exactly these updates, and OURS scored 76% on them against 92% for turns-only.

A follow-up worth running: show the replacing fact next to any superseded one, and let facts rank but not consume the budget, so they only steer which turns get picked.

## The supersession bug

Found while writing these docs, after the main run was finished.

The supersession prompt shows facts as `NEW F12 (date): text`, and the output schema has `new` and `old` fields without saying whether they hold ids or text. The parser only accepted ids. Of the 355 cached supersession calls that reported an update, 224 (63%) answered with fact text, and those updates were silently dropped. In the first main run, only 117 of 58,474 facts in the 150 main haystacks were marked superseded.

**Fix:** `memory/supersede.py:parse_updates` accepts either form and still keeps only pairs that were offered as candidates (covered by a test). The prompt wasn't changed, so the model's earlier decisions were replayed from the cache at no LLM cost. The rebuilt store has 294 superseded facts. A store-format version (`memory/system.py:STORE_VERSION`) is part of the store hash, so the fixed pipeline builds a new store and the first run's store and results are left as they were.

| | v1 (bug) | v2 (fixed) |
|---|---|---|
| Superseded facts, 150 main haystacks | 117 | 294 |
| OURS accuracy | 80.7% | 80.7% |
| OURS knowledge-update accuracy | 76% | 76% |
| OURS session citation precision / recall | 94.1 / 91.0 | 94.7 / 89.7 |
| No-supersession ablation | 82.0% | 82.7% |

Fixing the bug didn't move accuracy: two questions flipped, one each way. The other bottlenecks above matter more. The v1 results are kept in `results/main/` and the v2 results are in `results/main-v2/`.

**Rebuild noise.** Rebuilding the store changed the packed context for 9 of 150 questions even in the turns-only ablation, which reads nothing the fix touched. The most likely cause is tie order in ranking depending on insertion order, but that hasn't been confirmed. Two turns-only verdicts flipped as a result, one each way. So a difference of 1 to 2 questions between runs is within noise, even apart from sampling.

## Judge validation

LLM judges are known to accept wrong answers; an audit of LoCoMo found error rates up to 63%. So the judge's verdicts were checked against a second, independent grader.

`make audit-export` drew 50 answers from the four headline systems in the first main run: 25 the judge marked correct and 25 it marked incorrect, spread across question types and systems. It wrote them to a sheet with the judge's verdicts hidden. `make audit-score` reports agreement for each verdict separately, then reweights to the real mix of verdicts (425 correct to 85 incorrect) to give overall agreement and Cohen's kappa.

**Who labelled them:** Claude Opus 5.5, reading each question, gold answer or rubric, grading rule and response, without the judge's verdict. The answer key was opened only after all 50 labels were written. This is a second-model check, not a human one. The labels, with notes on the three borderline rows, are in `results/main/judge_audit/sheet.csv`. Anyone can relabel the sheet and rerun `make audit-score`.

**Result:**

| Judge verdict | Second grader agrees |
|---|---|
| Correct | 25 / 25 |
| Incorrect | 19 / 25 |
| Overall, reweighted to the real verdict mix | **96.0%**, Cohen's kappa **0.84** |

- **The judge never passed a wrong answer** in this sample. That is the failure LLM judges are usually criticised for.
- **It is strict instead.** Six answers it failed look correct. Five are preference questions, where the rubric asks for a response that "recalls and utilizes the user's personal information" and the judge wanted closer coverage of specific rubric points. The sixth (row 22) gives exactly the expected 21 days.
- **What this means for the results.** About 4% of all verdicts are estimated to be false negatives, so every system's accuracy is probably understated by a few points. Preference accuracy is the most affected. The disagreements are spread across systems (OURS 2, RAG 2, Mem0 1, FC 1), so there's no sign the strictness favours one system, though 50 rows can't rule it out.
- **Borderline calls.** Row 20 leads with an 8:00 "desired" wake-up time and gives the expected 7:30 only as a detail; row 39 names Trader Joe's while saying the brand isn't stated. Both were labelled incorrect, agreeing with the judge.

Already known from the pilot: the judge marked a correct RAG abstention as wrong (`eeda8a6d_abs`).

## Pilot

The 30-question pilot came first, and two things changed because of it:

1. Smoke-test and extraction fixes (a fact budget, the 4K output cap, tolerating truncated sessions).
2. One answer-prompt rule: requests for recommendations are answered from remembered preferences instead of abstaining. It applies to every system equally, since they share the prompt.

The pilot's results are in `results/pilot/`. They were higher across the board (OURS 93.3%, RAG 93.3%, FC 100% on 12 questions), which shows how noisy 30 questions are.

## Cost per question

Measured from token usage at Anthropic list prices (November 2026), with prompt caching on:

| System | Ingestion (once per haystack) | Per query |
|---|---|---|
| OURS | $0.039 | $0.0006 |
| Mem0 | $0.042 | $0.0005 |
| Top-k RAG | none | $0.0006 |
| Full context | none | $0.086 |
| Judge (Sonnet 5.5) | | about $0.001 per answer |

Every call goes through the budget-guarded client: a hard cap in `configs/main.yaml` refuses any call that could push total spend past it, and `make spend` reports the running total from the cache.

## Reproducing

```bash
make setup data subset
scripts/run_main.sh                     # v1 run, stops if any stage spends more than 1.5x its estimate
.venv/bin/python -m eval.run --config configs/main.yaml --system ours --run-id main-v2   # v2; ablations: --config configs/ablations/<name>.yaml --run-id main-v2
make report CONFIG=configs/main.yaml    # tables from committed raw outputs, no API calls
```

Every LLM call is cached locally by request hash, so a rerun on the same machine is free. The raw outputs are committed, so `make report` needs no API key at all.

## Threats to validity

- **Sample size.** 150 questions, 25 per type. Per-type numbers move 4 points per question.
- **One reader model.** A stronger answer model might use facts better, or need them less.
- **Mem0 setup.** This is the open-source release with this repo's model and embedder, not Mem0's platform or their published configuration. Their reported numbers aren't comparable.
- **Judge.** Checked against a second model on 50 answers (96% agreement, kappa 0.84), not against human labels. It leans strict, mostly on preference questions. Every system is judged by the same judge with the same prompts, so a judge bias affects all of them, though not necessarily equally.
- **Decisions after seeing results.** The supersession fix came after the main run. It is reported as a bug fix, with both runs kept, and it didn't change the headline number.
