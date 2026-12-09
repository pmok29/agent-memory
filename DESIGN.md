# Design

This document covers how the memory layer works and why it is built this way. For how it was evaluated, see [EVAL.md](EVAL.md).

## Goals

1. **Provenance you can check.** Every claim in an answer cites ids that resolve to a stored fact and then to the exact turn it came from. Citations are validated in code, not trusted from the model.
2. **Facts that change over time.** When a user says "I moved to Mumbai" after "I moved to Pune", the old fact is marked superseded, not deleted. History stays queryable.
3. **Cheap at question time.** A question reads a few thousand tokens of memory, not the whole history.
4. **Reproducible.** Same inputs give the same stored memory and the same answers, and every model call is costed.

Non-goals: multi-user serving, access control, streaming ingestion at scale. One SQLite file is the whole store.

## Overview

```
              ingest (once per session)                              ask (per question)
 session ──► extract facts ──► supersession check ──► SQLite    question ──► hybrid retrieval ──► pack into budget
 turns       (1 LLM call)      (1 LLM call if any     turns            BM25 + dense over facts   facts + source turns
                               candidate pairs)       facts            and turns, fused (RRF)          │
                                                      FTS5 + vectors                                   ▼
                                                                         validator ◄── cited answer (1 LLM call)
                                                                         drops claims citing ids not shown
```

Code map: `memory/extract.py`, `supersede.py`, `ingest.py`, `store.py`, `retrieve.py`, `answer.py`, `validate.py`, `llm.py`, and `system.py`, which ties them together. The `mem` CLI (`cli.py`) and the evaluation harness call the same functions.

## Data model

One SQLite file, partitioned by namespace (`ns`). A namespace is one user's memory; in the evaluation it is one LongMemEval question's haystack.

| Table | Holds |
|---|---|
| `sessions` | alias (`S0`, `S1`, ...), original id, date, order |
| `turns` | `S3:T4`-style id, role, content |
| `facts` | `F12`-style id, text, entity, attribute, value, `valid_from` (session date), `superseded_by`, `superseded_at` |
| `fact_sources` | fact id → the turn ids it was extracted from |
| `ingest_log` | which sessions are already stored, so re-ingesting is a no-op |
| FTS5 tables | BM25 indexes over turns and facts |
| embeddings | one vector per turn and per fact |
| `answers` | every CLI answer with its claims, so `mem inspect` works after a restart |

Ids are short and meaningful on purpose. The model has to copy them into citations, and `S3:T4` is easier to copy correctly than a UUID.

## Ingestion

**Extraction** (`extract.py`): one LLM call per session, with structured output. It returns atomic, self-contained facts (pronouns resolved, exact names kept), each with an entity, an attribute, a value and the local turn indexes it came from. Things the assistant told the user ("the assistant recommended trails A, B and C") are kept too, capped at three per assistant turn.

The prompt contains only the session's own turns, numbered from `T0`. No date, namespace or session alias goes in. LongMemEval reuses the same sessions across many haystacks, so this makes every repeat a cache hit. Dates and global turn ids are attached afterwards in code.

Output is capped at 4,096 tokens. Real extractions stay under about 2,500, so a model stuck repeating itself fails fast. A truncated session keeps its raw turns, which are still retrievable, and the failure is counted.

**Supersession** (`supersede.py`): each new fact is paired with up to five older candidate facts. A candidate either has the same normalised (entity, attribute) key or a cosine similarity of at least 0.8. One LLM call per session then decides which pairs are real updates: "moved to Mumbai" replaces "lives in Pune", but "has a cat" does not replace "has a dog". Only pairs that were offered as candidates are accepted. A superseded fact keeps its text and gains `superseded_by` and `superseded_at`.

> **Bug found after the main run.** The model answered with the fact *text* about two-thirds of the time, while the parser only accepted *ids*, so most updates were silently dropped. The parser now accepts either (`parse_updates`, with a test). Results before and after the fix are in [EVAL.md](EVAL.md#the-supersession-bug).

**Atomic writes** (`ingest.py`): all LLM calls for a batch finish before one write transaction. A crash leaves the namespace untouched, and a rerun replays the finished calls from cache for free. Ingestion is incremental: a new session is checked against every fact already stored.

**Store keyed by settings** (`system.py:ingest_hash`): the store file name hashes the extraction model, embedder, supersession threshold, both prompts and both schemas. Change any of them and you get a fresh store, so a tuning run never silently reuses facts built under other settings.

## Retrieval

`retrieve.py`, for each question:

1. Four ranked lists of up to 30 items each: BM25 over facts, BM25 over turns, dense over facts and dense over turns.
2. Fused with Reciprocal Rank Fusion (k = 60). RRF needs no score calibration between BM25 and cosine.
3. Packed greedily into a 3,000-token budget. A fact brings its source turn and one neighbouring turn on each side with it, so the answerer sees the original wording, not just the paraphrase. Long turns are clipped to 2,000 characters so one pasted essay can't eat the budget.

Superseded facts are shown with a `[SUPERSEDED on <date> by F31]` tag rather than hidden. Some questions ask about the past ("where did I live before?"), and the answer prompt already says to prefer the newest memory unless the question asks otherwise.

The same packer serves the RAG baseline, which uses dense top-30 over turns only. That keeps the comparison about what gets retrieved, not how it is formatted.

## Answering and citations

`answer.py` holds one answer prompt shared by every system: full context, RAG, Mem0 and this one. Only the memory block differs. The output schema is filled in this order: `reasoning`, then `claims` (each with citations), then `answer`, then `abstain`. Order matters under constrained decoding. With `answer` first, a small model copied the abstention phrase without reading the memory.

Recommendation questions ("any tips for my commute?") are a special case. The prompt treats them as advice built from remembered preferences, not as lookups that should abstain when the exact topic is missing.

**Validator** (`validate.py`): plain code. Each claim's citations are filtered to ids that were actually shown in the context. A claim left with no valid citation is dropped. If nothing survives and the model wasn't abstaining, the answer becomes the abstention answer. In the main run it dropped 0.3% of claims, and made-up citation ids were 0% for every system.

`mem inspect <answer_id>` walks claim → fact → source turn and prints each turn's original text, session id and date.

## LLM client

`llm.py` handles every model call (Anthropic, plus OpenRouter and Ollama for local dry runs).

- **Cache.** SQLite, keyed by the sha256 of the full request body. Paid failures (truncations, refusals) are cached too, so they are never paid for twice. Rerunning an experiment costs nothing.
- **Spend cap.** `budget_usd` in the config. Spend is recomputed from the cache at startup. Each call reserves its worst-case cost (prompt estimate plus full `max_tokens`) before it runs, and a call that could cross the cap raises `BudgetExceeded` instead. This is what made it safe to leave a multi-hour run unattended on about $30 of total credit.
- **Prompt caching.** System prompts go out as cacheable blocks. Cache writes are billed at 1.25x and reads at 0.1x, and the cost tracker prices them exactly. The cache marker is not part of the local cache key, so older cached calls still match. This roughly halved Mem0's ingestion cost, since Mem0 sends a ~12K-token fixed prompt on every call.
- **Concurrency.** A semaphore, plus de-duplication of identical in-flight requests.

## Why this design

- **SQLite, not a vector database.** At tens of thousands of facts, brute-force cosine in numpy takes milliseconds. FTS5 gives BM25 for free, and one file gives atomic writes, easy inspection and trivial persistence across restarts.
- **Facts plus turns, not facts alone.** Extraction loses detail, so the answerer gets the extracted fact for precision and the source turn for wording. Whether facts help at all is an open question here: the raw-turns-only ablation scored higher (see EVAL.md).
- **Supersede, don't delete.** Deleting loses history and makes a wrong update unrecoverable. Marking and showing keeps both.
- **Validate citations in code.** A prompt can ask for honest citations but can't enforce them. Code can.

## Known limitations

- One extraction call per session doesn't scale to very long sessions without chunking.
- Supersession only compares against the five nearest candidates, so an update phrased very differently from the original can be missed.
- Ids are per-namespace counters, so merging two namespaces would need renumbering.
- An abstention can come back with an empty answer string (the model sets `abstain: true` and leaves `answer` blank). The judge marks the blank answer wrong. Seen once in the main run. The fix belongs in `answer.py` (fill in the standard abstention text after parsing), so it covers every system, not just the ones that run the validator. It is left out so the committed runs stay reproducible.
