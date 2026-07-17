"""
scripts/test_semantic_search.py

Test the arXiv semantic-search system.
"""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from utils.semantic_search import SemanticSearchEngine


def print_result(
    result: dict,
) -> None:
    """Display one search result."""

    print("-" * 70)

    print(
        f"Rank       : {result.get('rank', 'N/A')}"
    )

    print(
        f"Score      : "
        f"{float(result.get('score', 0.0)):.4f}"
    )

    print(
        f"Paper ID   : "
        f"{result.get('paper_id', 'N/A')}"
    )

    print(
        f"Title      : "
        f"{result.get('title', 'N/A')}"
    )

    print(
        f"Category   : "
        f"{result.get('primary_category', 'N/A')}"
    )

    text = str(
        result.get(
            "chunk_text",
            "",
        )
    )

    preview = (
        text[:500] + "..."
        if len(text) > 500
        else text
    )

    print(f"Text       : {preview}")


def main() -> None:
    """Run an interactive search test."""

    search_engine = SemanticSearchEngine()

    print()
    print("=" * 70)
    print("ARXIV SEMANTIC SEARCH")
    print("=" * 70)
    print(
        "Type a research question."
    )
    print(
        "Type 'exit' to close the program."
    )

    while True:
        print()

        query = input(
            "Enter query: "
        ).strip()

        if query.lower() in {
            "exit",
            "quit",
            "q",
        }:
            print(
                "Semantic search closed."
            )
            break

        if not query:
            print(
                "Please enter a query."
            )
            continue

        try:
            results = (
                search_engine
                .search_as_records(
                    query=query,
                    top_k=5,
                )
            )
        except Exception as error:
            print(
                f"Search failed: {error}"
            )
            continue

        if not results:
            print(
                "No matching results were found."
            )
            continue

        print()
        print(
            f"Top {len(results)} results "
            f"for: {query}"
        )

        for result in results:
            print_result(result)


if __name__ == "__main__":
    main()