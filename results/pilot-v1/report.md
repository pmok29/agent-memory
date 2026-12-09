# Results: pilot-v1

Dataset `xiaowu0162/longmemeval-cleaned` @ `98d7416c24`, subset `data/subset_pilot.json`. Answer model `claude-haiku-5-5`, judge `claude-sonnet-5-5`, embedder `BAAI/bge-small-en-v1.5`. Retrieval budget 3000 tokens.

## Accuracy, cost and provenance

| system | n | accuracy % (95% CI) | McNemar p vs ours | cite P (session) | cite R (session) | turn R | tokens/query | $/query | p50 / p95 latency s | ingest tokens/question | paired acc % this / ours (n) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fc | 12 | 91.7 (75.0–100.0) | 1.000 | 100.0 | 88.9 | 79.6 | 172,507 | 0.0871 | 4.2 / 6.1 | — | 91.7 / 91.7 (12) |
| rag | 30 | 90.0 (80.0–100.0) | 1.000 | 100.0 | 96.2 | 83.3 | 5,300 | 0.0007 | 2.5 / 4.4 | — | 90.0 / 90.0 (30) |
| ours | 30 | 90.0 (80.0–100.0) | — | 97.8 | 86.5 | 79.5 | 5,398 | 0.0007 | 2.6 / 4.7 | 267,918 | — |

## Accuracy by question type (%)

| system | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning | abstention |
|---|---|---|---|---|---|---|---|
| fc | 100.0 (n=2) | 100.0 (n=2) | 100.0 (n=2) | 50.0 (n=2) | 100.0 (n=2) | 100.0 (n=2) | 100.0 |
| rag | 100.0 (n=5) | 80.0 (n=5) | 100.0 (n=5) | 60.0 (n=5) | 100.0 (n=5) | 100.0 (n=5) | 100.0 |
| ours | 100.0 (n=5) | 80.0 (n=5) | 100.0 (n=5) | 60.0 (n=5) | 100.0 (n=5) | 100.0 (n=5) | 100.0 |

## Citation hygiene

| system | answers with ≥1 citation % | invalid citation % | unsupported claims dropped % |
|---|---|---|---|
| fc | 88.9 | 0.0 | — |
| rag | 96.2 | 0.0 | — |
| ours | 88.5 | 0.0 | 1.6 |

Citation metrics exclude abstention questions. Precision averages over answers that cite at least one session; recall counts an uncited answer as 0. Ingestion is a one-time cost per haystack, reported separately.
