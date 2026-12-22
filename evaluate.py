
"""Evaluate threat retrievers against the same gold set."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from baseline_retriever import BaselineRetriever
from improved_retriever import ImprovedRetriever

HERE = Path(__file__).resolve().parent
GOLD_SET_PATH = HERE / "gold_set.json"


def evaluate(retriever, gold_set, k, name):
    matched, no_match = [], []

    print("\n" + "=" * 90)
    print(f"       THREAT RAG RETRIEVAL EVALUATION | {name.upper()} | TOP K = {k}")
    print("=" * 90)

    for item in gold_set:
        results = retriever.retrieve(item["query"], k=k)
        ids = [r.id for r in results]
        relevant = set(item["relevant_ids"])
        found = relevant.intersection(ids)
        top_score = results[0].score if results else 0.0

        print(f"\n{'-' * 90}")
        print(f"{item['id']} | {item['group'].upper()}")
        print(f"{'-' * 90}")
        print(f"QUERY: {item['query']}\n")
        print("RETRIEVED DOCUMENTS:")

        for rank, record in enumerate(results, 1):
            status = "[MATCH]" if record.id in relevant else "[NOT RELEVANT]"
            print(
                f"  {rank}. {record.id} | "
                f"Score: {record.score:.4f} | {record.title}"
            )
            print(f"     {status}")

        if item["group"] == "no_match":
            no_match.append({"ids": ids, "score": top_score})
            print("\nEXPECTED: No relevant documents")
            print(f"FALSE POSITIVES: {len(ids)}")
            print(f"TOP RESULT SCORE: {top_score:.4f}")
            continue

        p = len(found) / k
        r = len(found) / len(relevant) if relevant else 0.0
        p1 = float(bool(ids) and ids[0] in relevant)
        r1 = len(set(ids[:1]) & relevant) / len(relevant) if relevant else 0.0

        rr = next(
            (
                1 / rank
                for rank, doc_id in enumerate(ids, 1)
                if doc_id in relevant
            ),
            0.0,
        )

        row = {
            "group": item["group"],
            "precision": p,
            "recall": r,
            "hit": float(bool(found)),
            "precision1": p1,
            "recall1": r1,
            "mrr": rr,
        }
        matched.append(row)

        print(f"\nEXPECTED RELEVANT IDs: {sorted(relevant)}")
        print(f"RETRIEVED RELEVANT IDs: {sorted(found)}")
        print("\nQUERY METRICS:")
        print(f"  Precision@{k}: {p:.4f}")
        print(f"  Recall@{k}:    {r:.4f}")
        print(f"  Hit Rate@{k}:  {row['hit']:.4f}")
        print(f"  Precision@1:   {p1:.4f}")
        print(f"  Recall@1:      {r1:.4f}")
        print(f"  Reciprocal Rank: {rr:.4f}")

    # Summary
    print("\n\n" + "=" * 90)
    print(f"                  {name.upper()} | FINAL SUMMARY")
    print("=" * 90)

    def report(rows, label):
        if not rows:
            return

        print(f"\n{label} ({len(rows)} queries)")

        for key, title in [
            ("precision", f"Precision@{k}"),
            ("recall", f"Recall@{k}"),
            ("hit", f"Hit Rate@{k}"),
            ("precision1", "Precision@1"),
            ("recall1", "Recall@1"),
            ("mrr", "MRR"),
        ]:
            print(f"  Mean {title}: {mean(x[key] for x in rows):.4f}")

    report(matched, "MATCHED QUERIES")

    for group in ("direct", "semantic"):
        report(
            [x for x in matched if x["group"] == group],
            f"{group.upper()} QUERIES",
        )

    if no_match:
        fp = sum(bool(x["ids"]) for x in no_match)

        print("\nNO-MATCH QUERIES")
        print(f"  Total queries: {len(no_match)}")
        print(f"  Queries returning results: {fp}/{len(no_match)}")
        print(f"  False-positive query rate: {fp / len(no_match):.4f}")
        print(
            "  Average top-1 similarity: "
            f"{mean(x['score'] for x in no_match):.4f}"
        )
        print("\n  NOTE: This retriever always returns top-k results.")

    print("\n" + "=" * 90)
    print("                    EVALUATION COMPLETED")
    print("=" * 90)


def main():
    gold_set = json.loads(
        GOLD_SET_PATH.read_text(encoding="utf-8")
    )

    print("\n" + "=" * 50)
    print("       THREAT RAG RETRIEVAL EVALUATOR")
    print("=" * 50)
    print("\n  1. Evaluate baseline (TF-IDF)")
    print("  2. Evaluate improved (Semantic Embeddings)")
    print("  3. Exit")

    choice = input("\nSelect an option: ").strip()

    if choice == "1":
        retriever = BaselineRetriever()
        name = "Baseline TF-IDF"

    elif choice == "2":
        retriever = ImprovedRetriever()
        name = "Improved Semantic Retriever"

    elif choice == "3":
        print("\nExiting evaluator.")
        return

    else:
        print("\nInvalid option. Please select 1, 2, or 3.")
        return

    k_input = input("Enter K (default 5): ").strip()
    k = int(k_input) if k_input else 5

    if k < 1:
        print("K must be at least 1.")
        return

    evaluate(retriever, gold_set, k, name)


if __name__ == "__main__":
    main()
