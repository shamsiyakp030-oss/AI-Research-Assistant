"""
utils/response_formatter.py

Formatting utilities for the Professional AI Research Assistant.

This module converts raw RAG results into:

- Streamlit-friendly dictionaries
- Markdown reports
- Plain-text reports
- JSON output
- Source references
- Evidence sections
- Downloadable response content
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any


# ---------------------------------------------------------
# Constants
# ---------------------------------------------------------

DEFAULT_UNKNOWN_TITLE = "Unknown title"
DEFAULT_UNKNOWN_AUTHOR = "Unknown author"
DEFAULT_NO_ANSWER = "No answer was generated."
DEFAULT_NO_SOURCES = "No supporting sources were found."


# ---------------------------------------------------------
# Basic cleaning utilities
# ---------------------------------------------------------

def clean_text(value: Any) -> str:
    """
    Convert a value into clean text.

    Args:
        value:
            Any text-like value.

    Returns:
        Clean string without repeated whitespace.
    """

    if value is None:
        return ""

    text = str(value)

    return " ".join(
        text.split()
    ).strip()


def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:
    """
    Convert a value into a float safely.
    """

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_integer(
    value: Any,
    default: int = 0,
) -> int:
    """
    Convert a value into an integer safely.
    """

    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------
# Author formatting
# ---------------------------------------------------------

def format_authors(
    authors: Any,
) -> str:
    """
    Convert author information into readable text.

    Supported input:

    - String
    - List
    - Tuple
    - Set
    - NumPy array
    - None

    Args:
        authors:
            Author information from metadata.

    Returns:
        Formatted author string.
    """

    if authors is None:
        return DEFAULT_UNKNOWN_AUTHOR

    if hasattr(authors, "tolist"):
        authors = authors.tolist()

    if isinstance(
        authors,
        (list, tuple, set),
    ):
        cleaned_authors = [
            clean_text(author)
            for author in authors
            if clean_text(author)
        ]

        if not cleaned_authors:
            return DEFAULT_UNKNOWN_AUTHOR

        return ", ".join(cleaned_authors)

    authors_text = clean_text(authors)

    if not authors_text:
        return DEFAULT_UNKNOWN_AUTHOR

    return authors_text


# ---------------------------------------------------------
# Confidence formatting
# ---------------------------------------------------------

def format_confidence(
    confidence: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Format confidence information for the UI.

    Args:
        confidence:
            Confidence result from utils.confidence.

    Returns:
        Standardized confidence dictionary.
    """

    confidence = confidence or {}

    score = safe_float(
        confidence.get("score", 0.0)
    )

    percentage = safe_float(
        confidence.get(
            "percentage",
            score * 100,
        )
    )

    label = clean_text(
        confidence.get(
            "label",
            "No Evidence",
        )
    )

    average_similarity = safe_float(
        confidence.get(
            "average_similarity",
            0.0,
        )
    )

    highest_similarity = safe_float(
        confidence.get(
            "highest_similarity",
            0.0,
        )
    )

    lowest_similarity = safe_float(
        confidence.get(
            "lowest_similarity",
            0.0,
        )
    )

    score_spread = safe_float(
        confidence.get(
            "score_spread",
            0.0,
        )
    )

    source_count = safe_integer(
        confidence.get(
            "source_count",
            0,
        )
    )

    return {
        "score": round(score, 4),
        "percentage": round(
            percentage,
            2,
        ),
        "label": label or "No Evidence",
        "average_similarity": round(
            average_similarity,
            4,
        ),
        "highest_similarity": round(
            highest_similarity,
            4,
        ),
        "lowest_similarity": round(
            lowest_similarity,
            4,
        ),
        "score_spread": round(
            score_spread,
            4,
        ),
        "source_count": source_count,
        "display": (
            f"{label or 'No Evidence'} "
            f"({percentage:.2f}%)"
        ),
    }


# ---------------------------------------------------------
# Source formatting
# ---------------------------------------------------------

def format_source(
    source: dict[str, Any],
    fallback_rank: int = 1,
) -> dict[str, Any]:
    """
    Format one research source.

    Args:
        source:
            Source dictionary returned by the RAG pipeline.

        fallback_rank:
            Rank used when the source does not contain one.

    Returns:
        Standardized source dictionary.
    """

    rank = safe_integer(
        source.get(
            "rank",
            fallback_rank,
        ),
        fallback_rank,
    )

    title = clean_text(
        source.get(
            "title",
            DEFAULT_UNKNOWN_TITLE,
        )
    )

    if not title:
        title = DEFAULT_UNKNOWN_TITLE

    authors = format_authors(
        source.get("authors")
    )

    similarity_score = safe_float(
        source.get(
            "similarity_score",
            source.get("score", 0.0),
        )
    )

    chunk_text = clean_text(
        source.get(
            "chunk_text",
            source.get("text", ""),
        )
    )

    primary_category = clean_text(
        source.get("primary_category")
    )

    categories = source.get("categories")

    if hasattr(categories, "tolist"):
        categories = categories.tolist()

    if isinstance(
        categories,
        (list, tuple, set),
    ):
        categories = ", ".join(
            clean_text(category)
            for category in categories
            if clean_text(category)
        )
    else:
        categories = clean_text(categories)

    update_date = clean_text(
        source.get("update_date")
    )

    return {
        "rank": rank,
        "vector_id": source.get("vector_id"),
        "chunk_id": source.get("chunk_id"),
        "paper_id": source.get("paper_id"),
        "title": title,
        "authors": authors,
        "categories": categories,
        "primary_category": primary_category,
        "update_date": update_date,
        "similarity_score": round(
            similarity_score,
            4,
        ),
        "similarity_percentage": round(
            similarity_score * 100,
            2,
        ),
        "chunk_text": chunk_text,
        "chunk_word_count": source.get(
            "chunk_word_count"
        ),
    }


def format_sources(
    sources: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """
    Format all research sources.
    """

    if not sources:
        return []

    return [
        format_source(
            source=source,
            fallback_rank=rank,
        )
        for rank, source in enumerate(
            sources,
            start=1,
        )
    ]


# ---------------------------------------------------------
# Evidence formatting
# ---------------------------------------------------------

def format_evidence(
    evidence: list[dict[str, Any]] | None,
    maximum_characters: int = 600,
) -> list[dict[str, Any]]:
    """
    Format evidence snippets for display.

    Args:
        evidence:
            Evidence list returned by the RAG pipeline.

        maximum_characters:
            Maximum number of characters in each evidence snippet.

    Returns:
        Standardized evidence list.
    """

    if not evidence:
        return []

    formatted_evidence: list[dict[str, Any]] = []

    for rank, item in enumerate(
        evidence,
        start=1,
    ):
        text = clean_text(
            item.get(
                "text",
                item.get("chunk_text", ""),
            )
        )

        if (
            maximum_characters > 0
            and len(text) > maximum_characters
        ):
            text = (
                text[:maximum_characters].rstrip()
                + "..."
            )

        formatted_evidence.append(
            {
                "rank": safe_integer(
                    item.get("rank", rank),
                    rank,
                ),
                "paper_id": item.get("paper_id"),
                "title": clean_text(
                    item.get(
                        "title",
                        DEFAULT_UNKNOWN_TITLE,
                    )
                )
                or DEFAULT_UNKNOWN_TITLE,
                "similarity_score": round(
                    safe_float(
                        item.get(
                            "similarity_score",
                            item.get("score", 0.0),
                        )
                    ),
                    4,
                ),
                "text": text,
            }
        )

    return formatted_evidence


# ---------------------------------------------------------
# Complete response formatting
# ---------------------------------------------------------

def format_rag_response(
    result: dict[str, Any],
) -> dict[str, Any]:
    """
    Convert a raw RAG result into a UI-ready response.

    Args:
        result:
            Dictionary returned by ask_rag().

    Returns:
        Formatted response dictionary.
    """

    if not isinstance(result, dict):
        raise TypeError(
            "RAG result must be a dictionary."
        )

    answer = clean_text(
        result.get(
            "answer",
            DEFAULT_NO_ANSWER,
        )
    )

    if not answer:
        answer = DEFAULT_NO_ANSWER

    question = clean_text(
        result.get("question")
    )

    confidence = format_confidence(
        result.get("confidence")
    )

    sources = format_sources(
        result.get("sources")
    )

    evidence = format_evidence(
        result.get("evidence")
    )

    timing = result.get("timing") or {}

    retrieval_seconds = safe_float(
        timing.get(
            "retrieval_seconds",
            0.0,
        )
    )

    generation_seconds = safe_float(
        timing.get(
            "generation_seconds",
            0.0,
        )
    )

    total_seconds = safe_float(
        timing.get(
            "total_seconds",
            0.0,
        )
    )

    success = bool(
        result.get(
            "success",
            False,
        )
    )

    error = result.get("error")

    return {
        "success": success,
        "question": question,
        "answer": answer,
        "confidence": confidence,
        "sources": sources,
        "evidence": evidence,
        "model_name": clean_text(
            result.get("model_name")
        ),
        "timing": {
            "retrieval_seconds": round(
                retrieval_seconds,
                3,
            ),
            "generation_seconds": round(
                generation_seconds,
                3,
            ),
            "total_seconds": round(
                total_seconds,
                3,
            ),
        },
        "source_count": len(sources),
        "has_sources": bool(sources),
        "has_evidence": bool(evidence),
        "error": clean_text(error),
        "generated_at": datetime.now().isoformat(
            timespec="seconds"
        ),
    }


# ---------------------------------------------------------
# Markdown formatting
# ---------------------------------------------------------

def build_markdown_sources(
    sources: list[dict[str, Any]],
) -> str:
    """
    Create a Markdown source section.
    """

    if not sources:
        return f"## Sources\n\n{DEFAULT_NO_SOURCES}"

    lines = ["## Sources", ""]

    for source in sources:
        rank = source.get("rank")
        title = source.get(
            "title",
            DEFAULT_UNKNOWN_TITLE,
        )
        authors = source.get(
            "authors",
            DEFAULT_UNKNOWN_AUTHOR,
        )
        paper_id = source.get("paper_id")
        category = (
            source.get("primary_category")
            or source.get("categories")
            or "Not available"
        )
        score = safe_float(
            source.get("similarity_score")
        )

        lines.append(
            f"### Source {rank}: {title}"
        )
        lines.append("")
        lines.append(
            f"- **Authors:** {authors}"
        )

        if paper_id:
            lines.append(
                f"- **Paper ID:** {paper_id}"
            )

        lines.append(
            f"- **Category:** {category}"
        )
        lines.append(
            f"- **Similarity:** {score:.4f} "
            f"({score * 100:.2f}%)"
        )
        lines.append("")

    return "\n".join(lines)


def build_markdown_evidence(
    evidence: list[dict[str, Any]],
) -> str:
    """
    Create a Markdown evidence section.
    """

    if not evidence:
        return "## Evidence\n\nNo evidence snippets are available."

    lines = ["## Evidence", ""]

    for item in evidence:
        rank = item.get("rank")
        title = item.get(
            "title",
            DEFAULT_UNKNOWN_TITLE,
        )
        score = safe_float(
            item.get("similarity_score")
        )
        text = item.get("text", "")

        lines.append(
            f"### Evidence {rank}: {title}"
        )
        lines.append("")
        lines.append(
            f"**Similarity:** {score:.4f}"
        )
        lines.append("")
        lines.append(f"> {text}")
        lines.append("")

    return "\n".join(lines)


def response_to_markdown(
    result: dict[str, Any],
    include_sources: bool = True,
    include_evidence: bool = True,
    include_timing: bool = True,
) -> str:
    """
    Convert a RAG result into a Markdown report.

    Args:
        result:
            Raw or formatted RAG response.

        include_sources:
            Include the research sources section.

        include_evidence:
            Include retrieved evidence snippets.

        include_timing:
            Include execution timing.

    Returns:
        Markdown document.
    """

    formatted = format_rag_response(result)

    confidence = formatted["confidence"]
    timing = formatted["timing"]

    lines = [
        "# Professional AI Research Assistant",
        "",
        "## Research Question",
        "",
        formatted["question"] or "No question provided.",
        "",
        "## AI Answer",
        "",
        formatted["answer"],
        "",
        "## Retrieval Confidence",
        "",
        (
            f"- **Level:** {confidence['label']}"
        ),
        (
            f"- **Score:** "
            f"{confidence['percentage']:.2f}%"
        ),
        (
            f"- **Highest Similarity:** "
            f"{confidence['highest_similarity']:.4f}"
        ),
        (
            f"- **Average Similarity:** "
            f"{confidence['average_similarity']:.4f}"
        ),
        (
            f"- **Sources Used:** "
            f"{confidence['source_count']}"
        ),
        "",
    ]

    if include_evidence:
        lines.append(
            build_markdown_evidence(
                formatted["evidence"]
            )
        )
        lines.append("")

    if include_sources:
        lines.append(
            build_markdown_sources(
                formatted["sources"]
            )
        )
        lines.append("")

    if include_timing:
        lines.extend(
            [
                "## Processing Information",
                "",
                (
                    f"- **Model:** "
                    f"{formatted['model_name'] or 'Not available'}"
                ),
                (
                    f"- **Retrieval Time:** "
                    f"{timing['retrieval_seconds']:.3f} seconds"
                ),
                (
                    f"- **Generation Time:** "
                    f"{timing['generation_seconds']:.3f} seconds"
                ),
                (
                    f"- **Total Time:** "
                    f"{timing['total_seconds']:.3f} seconds"
                ),
                (
                    f"- **Generated At:** "
                    f"{formatted['generated_at']}"
                ),
                "",
            ]
        )

    if formatted["error"]:
        lines.extend(
            [
                "## Error",
                "",
                formatted["error"],
                "",
            ]
        )

    return "\n".join(lines).strip()


# ---------------------------------------------------------
# Plain-text formatting
# ---------------------------------------------------------

def response_to_text(
    result: dict[str, Any],
) -> str:
    """
    Convert a RAG response into plain text.
    """

    formatted = format_rag_response(result)

    confidence = formatted["confidence"]
    timing = formatted["timing"]

    lines = [
        "PROFESSIONAL AI RESEARCH ASSISTANT",
        "=" * 45,
        "",
        "RESEARCH QUESTION",
        formatted["question"] or "No question provided.",
        "",
        "AI ANSWER",
        formatted["answer"],
        "",
        "RETRIEVAL CONFIDENCE",
        f"Level: {confidence['label']}",
        (
            f"Score: "
            f"{confidence['percentage']:.2f}%"
        ),
        (
            f"Sources used: "
            f"{confidence['source_count']}"
        ),
        "",
        "SOURCES",
    ]

    if formatted["sources"]:
        for source in formatted["sources"]:
            lines.extend(
                [
                    (
                        f"{source['rank']}. "
                        f"{source['title']}"
                    ),
                    (
                        f"   Authors: "
                        f"{source['authors']}"
                    ),
                    (
                        f"   Similarity: "
                        f"{source['similarity_score']:.4f}"
                    ),
                    "",
                ]
            )
    else:
        lines.extend(
            [
                DEFAULT_NO_SOURCES,
                "",
            ]
        )

    lines.extend(
        [
            "PROCESSING INFORMATION",
            (
                f"Model: "
                f"{formatted['model_name'] or 'Not available'}"
            ),
            (
                f"Retrieval time: "
                f"{timing['retrieval_seconds']:.3f} seconds"
            ),
            (
                f"Generation time: "
                f"{timing['generation_seconds']:.3f} seconds"
            ),
            (
                f"Total time: "
                f"{timing['total_seconds']:.3f} seconds"
            ),
            (
                f"Generated at: "
                f"{formatted['generated_at']}"
            ),
        ]
    )

    return "\n".join(lines).strip()


# ---------------------------------------------------------
# JSON formatting
# ---------------------------------------------------------

def response_to_json(
    result: dict[str, Any],
    indent: int = 2,
) -> str:
    """
    Convert a RAG response into JSON text.
    """

    formatted = format_rag_response(result)

    return json.dumps(
        formatted,
        ensure_ascii=False,
        indent=indent,
        default=str,
    )


# ---------------------------------------------------------
# Download data
# ---------------------------------------------------------

def create_download_data(
    result: dict[str, Any],
) -> dict[str, Any]:
    """
    Prepare response data for Streamlit download buttons.

    Returns:
        Dictionary containing Markdown, text, and JSON files.
    """

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    return {
        "markdown": {
            "data": response_to_markdown(result),
            "file_name": (
                f"research_answer_{timestamp}.md"
            ),
            "mime": "text/markdown",
        },
        "text": {
            "data": response_to_text(result),
            "file_name": (
                f"research_answer_{timestamp}.txt"
            ),
            "mime": "text/plain",
        },
        "json": {
            "data": response_to_json(result),
            "file_name": (
                f"research_answer_{timestamp}.json"
            ),
            "mime": "application/json",
        },
    }