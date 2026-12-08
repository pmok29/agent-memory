# Results: pilot

Dataset `xiaowu0162/longmemeval-cleaned` @ `98d7416c24`, subset `data/subset_pilot.json`. Answer model `claude-haiku-5-5`, judge `claude-sonnet-5-5`, embedder `BAAI/bge-small-en-v1.5`. Retrieval budget 3000 tokens.

## Accuracy, cost and provenance

| system | n | accuracy % (95% CI) | McNemar p vs ours | cite P (session) | cite R (session) | turn R | tokens/query | $/query | p50 / p95 latency s | ingest tokens/question | paired acc % this / ours (n) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fc | 12 | 100.0 (100.0–100.0) | 1.000 | 94.4 | 100.0 | 94.4 | 172,646 | 0.0871 | 3.8 / 5.4 | — | 100.0 / 100.0 (12) |
| rag | 30 | 93.3 (83.3–100.0) | 1.000 | 98.1 | 96.2 | 83.3 | 5,458 | 0.0007 | 2.7 / 3.9 | — | 93.3 / 93.3 (30) |
| mem0 | 12 | 91.7 (75.0–100.0) | 1.000 | 81.2 | 88.9 | — | 3,906 | 0.0005 | 2.5 / 4.1 | 857,097 | 91.7 / 100.0 (12) |
| ours | 30 | 93.3 (83.3–100.0) | — | 94.2 | 96.2 | 85.3 | 5,566 | 0.0007 | 2.4 / 3.9 | 267,918 | — |

## Accuracy by question type (%)

| system | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning | abstention |
|---|---|---|---|---|---|---|---|
| fc | 100.0 (n=2) | 100.0 (n=2) | 100.0 (n=2) | 100.0 (n=2) | 100.0 (n=2) | 100.0 (n=2) | 100.0 |
| rag | 100.0 (n=5) | 60.0 (n=5) | 100.0 (n=5) | 100.0 (n=5) | 100.0 (n=5) | 100.0 (n=5) | 75.0 |
| mem0 | 100.0 (n=2) | 100.0 (n=2) | 50.0 (n=2) | 100.0 (n=2) | 100.0 (n=2) | 100.0 (n=2) | 100.0 |
| ours | 100.0 (n=5) | 80.0 (n=5) | 100.0 (n=5) | 80.0 (n=5) | 100.0 (n=5) | 100.0 (n=5) | 100.0 |

## Citation hygiene

| system | answers with ≥1 citation % | invalid citation % | unsupported claims dropped % |
|---|---|---|---|
| fc | 100.0 | 0.0 | — |
| rag | 100.0 | 0.0 | — |
| mem0 | 88.9 | 0.0 | — |
| ours | 100.0 | 0.0 | 0.0 |

Citation metrics exclude abstention questions. Precision averages over answers that cite at least one session; recall counts an uncited answer as 0. Ingestion is a one-time cost per haystack, reported separately.
