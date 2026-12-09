# Results: main-v2

Dataset `xiaowu0162/longmemeval-cleaned` @ `98d7416c24`, subset `data/subset_main.json`. Answer model `claude-haiku-5-5`, judge `claude-sonnet-5-5`, embedder `BAAI/bge-small-en-v1.5`. Retrieval budget 3000 tokens.

## Accuracy, cost and provenance

| system | n | accuracy % (95% CI) | McNemar p vs ours | cite P (session) | cite R (session) | turn R | tokens/query | $/query | p50 / p95 latency s | ingest tokens/question | paired acc % this / ours (n) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fc | 60 | 91.7 (83.3–98.3) | 0.180 | 92.5 | 90.6 | 86.0 | 171,996 | 0.0864 | 3.9 / 7.3 | — | 91.7 / 83.3 (60) |
| rag | 150 | 84.7 (78.7–90.0) | 0.286 | 94.0 | 93.4 | 87.9 | 5,548 | 0.0006 | 2.4 / 4.3 | — | 84.7 / 80.7 (150) |
| mem0 | 150 | 81.3 (74.7–87.3) | 1.000 | 84.2 | 89.1 | — | 4,047 | 0.0005 | 2.5 / 4.6 | 850,298 | 81.3 / 80.7 (150) |
| ours | 150 | 80.7 (74.0–86.7) | — | 94.7 | 89.7 | 83.0 | 5,644 | 0.0006 | 2.5 / 4.5 | 267,290 | — |
| ours_no_bm25 | 150 | 82.7 (76.7–88.7) | 0.648 | 94.5 | 89.3 | 83.1 | 5,644 | 0.0006 | 2.4 / 4.2 | 267,290 | 82.7 / 80.7 (150) |
| ours_no_supersession | 150 | 82.7 (76.0–88.7) | 0.375 | 94.1 | 91.2 | 84.5 | 5,651 | 0.0007 | 2.5 / 4.5 | 267,290 | 82.7 / 80.7 (150) |
| ours_no_validator | 150 | 81.3 (74.7–87.3) | 1.000 | 94.8 | 90.7 | 84.0 | 5,653 | 0.0007 | 2.5 / 4.5 | 267,290 | 81.3 / 80.7 (150) |
| ours_turns_only | 150 | 86.7 (81.3–92.0) | 0.078 | 93.2 | 93.0 | 84.9 | 5,587 | 0.0006 | 2.4 / 4.3 | 267,290 | 86.7 / 80.7 (150) |

Sessions whose fact extraction was truncated or refused (raw turns still retrievable): mem0 2.

## Accuracy by question type (%)

| system | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning | abstention |
|---|---|---|---|---|---|---|---|
| fc | 100.0 (n=10) | 80.0 (n=10) | 100.0 (n=10) | 90.0 (n=10) | 100.0 (n=10) | 80.0 (n=10) | 100.0 |
| rag | 80.0 (n=25) | 68.0 (n=25) | 96.0 (n=25) | 92.0 (n=25) | 92.0 (n=25) | 80.0 (n=25) | 42.9 |
| mem0 | 88.0 (n=25) | 72.0 (n=25) | 44.0 (n=25) | 96.0 (n=25) | 92.0 (n=25) | 96.0 (n=25) | 85.7 |
| ours | 76.0 (n=25) | 56.0 (n=25) | 100.0 (n=25) | 72.0 (n=25) | 100.0 (n=25) | 80.0 (n=25) | 71.4 |
| ours_no_bm25 | 76.0 (n=25) | 64.0 (n=25) | 100.0 (n=25) | 80.0 (n=25) | 96.0 (n=25) | 80.0 (n=25) | 100.0 |
| ours_no_supersession | 76.0 (n=25) | 60.0 (n=25) | 100.0 (n=25) | 80.0 (n=25) | 96.0 (n=25) | 84.0 (n=25) | 71.4 |
| ours_no_validator | 76.0 (n=25) | 56.0 (n=25) | 100.0 (n=25) | 80.0 (n=25) | 96.0 (n=25) | 80.0 (n=25) | 71.4 |
| ours_turns_only | 92.0 (n=25) | 64.0 (n=25) | 96.0 (n=25) | 88.0 (n=25) | 96.0 (n=25) | 84.0 (n=25) | 85.7 |

## Citation hygiene

| system | answers with ≥1 citation % | invalid citation % | unsupported claims dropped % |
|---|---|---|---|
| fc | 98.2 | 0.0 | — |
| rag | 100.0 | 0.0 | — |
| mem0 | 93.7 | 0.0 | — |
| ours | 96.5 | 0.0 | 0.3 |
| ours_no_bm25 | 95.8 | 0.0 | 0.0 |
| ours_no_supersession | 97.9 | 0.0 | 0.3 |
| ours_no_validator | 97.2 | 0.0 | 0.0 |
| ours_turns_only | 96.5 | 0.0 | 0.6 |

Citation metrics exclude abstention questions. Precision averages over answers that cite at least one session; recall counts an uncited answer as 0. Ingestion is a one-time cost per haystack, reported separately.
