"""
utils/semantic_search.py

Simple, professional semantic search wrapper for the AI Research Assistant.
Works with utils.vector_store.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

try:
    from utils.vector_store import search_documents
except ImportError:
    from vector_store import search_documents


@dataclass(slots=True)
class SearchResult:
    text: str
    score: float
    index: int
    metadata: dict[str, Any]

    @property
    def source(self) -> str:
        return str(self.metadata.get("source", "Unknown"))

    @property
    def page(self):
        return self.metadata.get("page")


def semantic_search(
    query: str,
    top_k: int = 5,
    minimum_score: float | None = None,
    filters: dict[str, Any] | None = None,
) -> list[SearchResult]:
    """Perform semantic search over indexed documents."""
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    results = search_documents(
        query=query.strip(),
        top_k=top_k,
        minimum_score=minimum_score,
        filters=filters,
    )

    return [
        SearchResult(
            text=item["text"],
            score=float(item["score"]),
            index=int(item["index"]),
            metadata=dict(item.get("metadata", {})),
        )
        for item in results
    ]


def semantic_search_dict(
    query: str,
    top_k: int = 5,
    minimum_score: float | None = None,
    filters: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return search results as dictionaries."""
    return [
        asdict(result)
        for result in semantic_search(
            query=query,
            top_k=top_k,
            minimum_score=minimum_score,
            filters=filters,
        )
    ]


def best_match(
    query: str,
    minimum_score: float | None = None,
) -> SearchResult | None:
    """Return the highest-ranked semantic match."""
    results = semantic_search(
        query=query,
        top_k=1,
        minimum_score=minimum_score,
    )
    return results[0] if results else None


def search_by_document(
    query: str,
    document_id: str,
    top_k: int = 5,
) -> list[SearchResult]:
    """Search within a specific document."""
    return semantic_search(
        query=query,
        top_k=top_k,
        filters={"document_id": document_id},
    )


def search_by_source(
    query: str,
    source: str,
    top_k: int = 5,
) -> list[SearchResult]:
    """Search within a specific source filename."""
    return semantic_search(
        query=query,
        top_k=top_k,
        filters={"source": source},
    )


def print_results(results: list[SearchResult]) -> None:
    """Pretty-print search results for debugging."""
    if not results:
        print("No matching results found.")
        return

    for i, r in enumerate(results, start=1):
        print("=" * 60)
        print(f"Result : {i}")
        print(f"Score  : {r.score:.4f}")
        print(f"Source : {r.source}")
        if r.page is not None:
            print(f"Page   : {r.page}")
        print(f"Text   : {r.text[:500]}")
        print()


if __name__ == "__main__":
    q = "What is machine learning?"
    res = semantic_search(q, top_k=3)
    print_results(res)
