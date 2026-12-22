# Threat-Knowledge RAG: Retrieval Evaluation

Evaluating a TF-IDF baseline retriever against a manually curated gold set of 15 queries.

## 1. Evaluation Setup & Baseline Results

### Gold set

15 queries across three categories:

| Category | Queries | Purpose |
|---|---:|---|
| Direct match | 5 | Test retrieval when query wording closely matches the record |
| Semantic match | 5 | Test retrieval when the same threat is described differently |
| No match | 5 | Test how the retriever behaves when no relevant record exists |

Each query has manually assigned relevant threat IDs. No-match queries have an empty expected result.

### Baseline results

Evaluated with `K = 5`.

| Metric | Direct | Semantic | Overall* |
|---|---:|---:|---:|
| Precision@5 | 0.20 | 0.16 | 0.18 |
| Recall@5 | 1.00 | 0.80 | 0.90 |
| Hit Rate@5 | 1.00 | 0.80 | 0.90 |
| MRR | 1.00 | 0.53 | 0.77 |

*Overall metrics are calculated across the 10 queries with relevant records.

**No-match results:**
- 5/5 queries still returned results.
- False-positive query rate: **100%**
- Average top-1 similarity: **0.1919**

### Interesting cases

| Query | Expected | Result |
|---|---|---|
| Q06: Offline password cracking | T-027 | Not retrieved in top 5 |
| Q08: Cross-tenant data access | T-025 | Retrieved at rank 3 |
| Q10: Cross-site request forgery | T-020 | Retrieved at rank 3 |
| Q12: Path traversal | No match | Retrieved unrelated records |

