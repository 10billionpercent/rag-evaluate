# Threat-Knowledge RAG: Retrieval Evaluation

Evaluating a TF-IDF baseline retriever and a semantic embedding retriever against a manually curated gold set of 15 queries.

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

## 2. Understanding the Results

The baseline performs well on direct-match queries, which is expected given that it uses TF-IDF and cosine similarity. When the query shares terminology with a threat record, the retriever can identify the relevant document through lexical overlap.

However, real users won't necessarily describe a threat using the same words or terminology used in the knowledge base. That's why I included semantic-match queries: to check whether the retriever can identify relevant threats even when the wording is different.

This is where the baseline struggles.

TF-IDF measures lexical similarity, not semantic meaning. It can retrieve documents that share similar words with a query without necessarily describing the same underlying threat. Conversely, it can miss relevant documents when the query describes the same concept using different terminology. Q06 is a good example: the query describes offline password cracking, but the relevant record wasn't retrieved in the top 5.

There's another important limitation: **the retriever always returns the top K results, even when none are relevant.** All five no-match queries returned documents despite having no relevant records in the corpus.

This matters in a RAG system because retrieved documents are passed as context to the LLM. Irrelevant threat records can introduce misleading information and increase the risk of unsupported or hallucinated outputs.

So, while the baseline handles lexical matches reasonably well, its semantic retrieval quality and ability to recognise queries with no relevant results are the main areas of concern.

## 3. Improvement

### Implemented Improvement: Semantic Embeddings

The baseline TF-IDF retriever relies on lexical overlap between the query and threat records. This makes it effective for direct matches but less reliable when users describe a threat differently from how it is documented.

To address this, I implemented a semantic retriever using **Sentence Transformers** with the `all-MiniLM-L6-v2` model, generating embeddings locally.

The improved retriever:
- Converts threat records and user queries into dense vector embeddings.
- Uses cosine similarity to rank records based on semantic similarity rather than relying only on shared keywords.
- Preserves the existing retrieval interface and evaluation setup.

The same 15-query gold set, relevance labels, and evaluation metrics were used for both implementations, with K = 5.

### Before vs. After

| Metric (Matched Queries) | Baseline TF-IDF | Improved |
|---|---:|---:|
| Precision@5 | 0.18 | 0.20 |
| Recall@5 | 0.90 | 1.00 |
| Hit Rate@5 | 0.90 | 1.00 |
| Precision@1 | 0.70 | 0.80 |
| MRR | 0.7667 | 0.8833 |

The improved retriever successfully retrieved the relevant record within the top 5 results for all 10 matched queries, compared to 9 out of 10 with the baseline.

The most notable improvement was on semantic queries:

- **Q06:** The relevant record (T-027, passwords hashed with unsalted MD5) was missing from the baseline's top 5. The improved retriever retrieved it at rank 3.
- **Q08:** The relevant record (T-025) improved from rank 3 to rank 1.
- **Q10:** The relevant record (T-020) improved from rank 3 to rank 1.
- **Q09:** The relevant record (T-010) moved from rank 1 to rank 2, showing that the improved retriever did not outperform the baseline on every individual query.

Semantic-query MRR improved from **0.5333 to 0.7667**, indicating that relevant records were generally ranked closer to the top.

### Remaining Limitation: No-Match Queries

Despite the improvement, both retrievers returned results for all 5 no-match queries. The improved retriever still returns the top K records even when none are relevant.

This is a limitation because irrelevant threat records could introduce misleading context into the downstream LLM and affect the quality of the generated threat model.

### Further Improvement: Similarity-Based Abstention

A possible next improvement would be to introduce a **similarity threshold**.

If the highest similarity score falls below a chosen threshold, the retriever could return an empty result (`[]`) instead of returning potentially irrelevant records.

This would allow the retrieval pipeline to distinguish between:

- **Relevant records found:** Return the retrieved results.
- **No sufficiently relevant records found:** Return an empty result.

The threshold would need to be tuned and evaluated against both matched and no-match queries to avoid rejecting valid results.