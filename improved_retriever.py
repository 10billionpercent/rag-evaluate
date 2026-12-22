"""Semantic embedding retriever over threat_records.json.

Uses Sentence Transformers (all-MiniLM-L6-v2) + cosine similarity.
Keeps the same retrieve(query, k) interface as BaselineRetriever.

Usage:
    python improved_retriever.py "describe a threat here" --k 5

Requires:
    pip install sentence-transformers scikit-learn
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


CORPUS_PATH = Path(__file__).resolve().parent / "threat_records.json"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class ScoredRecord:
    id: str
    title: str
    category: str
    score: float


class ImprovedRetriever:
    """Embeds corpus records once, then embeds each incoming query."""

    def __init__(self, corpus_path: Path = CORPUS_PATH):
        self.records = json.loads(
            Path(corpus_path).read_text(encoding="utf-8")
        )

        self.model = SentenceTransformer(EMBEDDING_MODEL)

        # Keep indexed content identical to the baseline:
        # title + description only.
        self._texts = [
            self._doc_text(record) for record in self.records
        ]

        # Generate document embeddings once during initialization.
        self._matrix = self._embed(self._texts)

    @staticmethod
    def _doc_text(record: dict) -> str:
        return f"{record['title']} {record['description']}"

    def _embed(self, texts: list[str]):
        """Generate normalized semantic embeddings."""
        return self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def retrieve(self, query: str, k: int = 5) -> list[ScoredRecord]:
        query_embedding = self._embed([query])

        similarities = cosine_similarity(
            query_embedding, self._matrix
        )[0]

        ranked_indices = sorted(
            range(len(self.records)),
            key=lambda i: similarities[i],
            reverse=True,
        )

        return [
            ScoredRecord(
                id=self.records[i]["id"],
                title=self.records[i]["title"],
                category=self.records[i]["category"],
                score=float(similarities[i]),
            )
            for i in ranked_indices[:k]
        ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Query the semantic threat retriever."
    )
    parser.add_argument("query", help="Free-text threat description.")
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of results to return (default 5).",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=CORPUS_PATH,
        help="Path to threat_records.json.",
    )

    args = parser.parse_args()

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    retriever = ImprovedRetriever(args.corpus)

    results = retriever.retrieve(args.query, k=args.k)

    print(f"\nQuery: {args.query!r}\n")

    for rank, record in enumerate(results, start=1):
        print(
            f"{rank}. [{record.score:.3f}] "
            f"{record.id} — {record.title} ({record.category})"
        )


if __name__ == "__main__":
    main()
