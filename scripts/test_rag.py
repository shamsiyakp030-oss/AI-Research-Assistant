"""
scripts/test_rag.py

Interactive test for the complete RAG pipeline.
"""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from utils.rag import RAGSettings, ask_rag


def print_result(result: dict) -> None:
    """Display one RAG response."""

    print()
    print("=" * 75)
    print("GENERATED ANSWER")
    print("=" * 75)
    print(result["answer"])

    confidence = result["confidence"]

    print()
    print("=" * 75)
    print("RETRIEVAL CONFIDENCE")
    print("=" * 75)
    print(
        f"Confidence : {confidence['label']}"
    )
    print(
        f"Percentage : {confidence['percentage']:.2f}%"
    )
    print(
        f"Best score : "
        f"{confidence['highest_similarity']:.4f}"
    )

    print()
    print("=" * 75)
    print("SOURCES")
    print("=" * 75)

    for source in result["sources"]:
        print()
        print(
            f"{source['rank']}. {source['title']}"
        )
        print(
            f"   Paper ID : {source['paper_id']}"
        )
        print(
            f"   Category : "
            f"{source['primary_category']}"
        )
        print(
            f"   Score    : "
            f"{source['similarity_score']:.4f}"
        )

    timing = result["timing"]

    print()
    print("=" * 75)
    print("EXECUTION TIME")
    print("=" * 75)
    print(
        f"Retrieval  : "
        f"{timing['retrieval_seconds']:.3f} seconds"
    )
    print(
        f"Generation : "
        f"{timing['generation_seconds']:.3f} seconds"
    )
    print(
        f"Total      : "
        f"{timing['total_seconds']:.3f} seconds"
    )


def main() -> None:
    """Run an interactive RAG test."""

    settings = RAGSettings(
        top_k=5,
        model_name="google/flan-t5-base",
        max_input_tokens=512,
        max_new_tokens=160,
        num_beams=4,
        device="cpu",
    )

    print("=" * 75)
    print("PROFESSIONAL AI RESEARCH ASSISTANT — RAG TEST")
    print("=" * 75)
    print("Enter 'exit' to close the program.")

    while True:
        print()

        question = input(
            "Research question: "
        ).strip()

        if question.lower() in {
            "exit",
            "quit",
            "q",
        }:
            print("RAG test closed.")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            result = ask_rag(
                question=question,
                settings=settings,
            )

            print_result(result)

        except Exception as error:
            print()
            print(f"RAG failed: {error}")


if __name__ == "__main__":
    main()