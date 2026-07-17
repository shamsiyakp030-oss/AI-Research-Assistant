"""
utils/answer_generation.py

Professional answer generation utilities for the AI Research Assistant.
Uses FLAN-T5 through utils.rag and semantic retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

try:
    from utils.rag import ask_rag
except ImportError:
    from rag import ask_rag


@dataclass(slots=True)
class AnswerResult:
    question: str
    answer: str
    confidence: float
    confidence_label: str
    sources: list[dict[str, Any]]
    retrieved_chunks: list[dict[str, Any]]
    used_document_context: bool
    model_name: str
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_answer(
    question: str,
    top_k: int = 5,
    minimum_score: float | None = None,
    filters: dict[str, Any] | None = None,
    answer_style: str = "clear and concise",
    max_new_tokens: int = 300,
    allow_general_fallback: bool = False,
) -> AnswerResult:
    """
    Generate a document-grounded answer.

    Returns an AnswerResult object.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    result = ask_rag(
        question=question.strip(),
        top_k=top_k,
        minimum_score=minimum_score,
        filters=filters,
        answer_style=answer_style,
        max_new_tokens=max_new_tokens,
        allow_general_fallback=allow_general_fallback,
    )

    return AnswerResult(
        question=result["question"],
        answer=result["answer"],
        confidence=float(result["confidence"]),
        confidence_label=result["confidence_label"],
        sources=result["sources"],
        retrieved_chunks=result["retrieved_chunks"],
        used_document_context=bool(result["used_document_context"]),
        model_name=result["model_name"],
        message=result.get("message", ""),
    )


def generate_answer_dict(**kwargs) -> dict[str, Any]:
    """Return the answer as a dictionary."""
    return generate_answer(**kwargs).to_dict()


def answer_only(question: str, **kwargs) -> str:
    """Return only the generated answer text."""
    return generate_answer(question=question, **kwargs).answer


def sources_only(question: str, **kwargs) -> list[dict[str, Any]]:
    """Return only the source list."""
    return generate_answer(question=question, **kwargs).sources


def confidence_only(question: str, **kwargs) -> tuple[float, str]:
    """Return only confidence information."""
    result = generate_answer(question=question, **kwargs)
    return result.confidence, result.confidence_label


if __name__ == "__main__":
    q = "What is the objective of this research?"
    result = generate_answer(question=q, top_k=3)

    print("=" * 60)
    print("QUESTION")
    print(result.question)

    print("\nANSWER")
    print(result.answer)

    print("\nCONFIDENCE")
    print(result.confidence, result.confidence_label)

    print("\nSOURCES")
    for src in result.sources:
        print(src)
