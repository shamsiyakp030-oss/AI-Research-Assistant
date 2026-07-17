"""
utils/confidence.py

Confidence scoring utilities for the Professional AI Research Assistant.

This module estimates retrieval confidence from FAISS similarity scores.

Important:
The confidence returned here measures how strongly the retrieved
research chunks match the user's question. It does not guarantee that
the generated answer is factually correct.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np


NO_EVIDENCE_LABEL = "No Evidence"


def normalize_score(score: Any) -> float:
    """
    Convert a value into a valid similarity score between 0 and 1.

    Args:
        score:
            Numeric value, string, NumPy value, or None.

    Returns:
        Float between 0.0 and 1.0.
    """

    try:
        normalized_score = float(score)
    except (TypeError, ValueError):
        return 0.0

    if np.isnan(normalized_score):
        return 0.0

    if np.isinf(normalized_score):
        return 0.0

    return max(
        0.0,
        min(1.0, normalized_score),
    )


def extract_similarity_score(
    source: dict[str, Any],
) -> float:
    """
    Extract a similarity score from one semantic-search result.

    Supported keys:
    - similarity_score
    - score

    Args:
        source:
            One semantic-search result dictionary.

    Returns:
        Normalized similarity score.
    """

    if not isinstance(source, dict):
        return 0.0

    score = source.get(
        "similarity_score",
        source.get("score", 0.0),
    )

    return normalize_score(score)


def clean_scores(
    scores: Iterable[Any],
) -> list[float]:
    """
    Convert a collection of raw scores into normalized scores.

    Args:
        scores:
            Any iterable containing numeric or string score values.

    Returns:
        List of valid scores between 0 and 1.
    """

    if scores is None:
        return []

    return [
        normalize_score(score)
        for score in scores
    ]


def average_similarity(
    scores: Iterable[Any],
) -> float:
    """
    Calculate the average similarity score.

    Args:
        scores:
            Collection of similarity scores.

    Returns:
        Average similarity between 0 and 1.
    """

    normalized_scores = clean_scores(scores)

    if not normalized_scores:
        return 0.0

    return float(
        np.mean(normalized_scores)
    )


def highest_similarity(
    scores: Iterable[Any],
) -> float:
    """
    Return the highest similarity score.

    Args:
        scores:
            Collection of similarity scores.

    Returns:
        Highest similarity between 0 and 1.
    """

    normalized_scores = clean_scores(scores)

    if not normalized_scores:
        return 0.0

    return float(
        np.max(normalized_scores)
    )


def lowest_similarity(
    scores: Iterable[Any],
) -> float:
    """
    Return the lowest similarity score.

    Args:
        scores:
            Collection of similarity scores.

    Returns:
        Lowest similarity between 0 and 1.
    """

    normalized_scores = clean_scores(scores)

    if not normalized_scores:
        return 0.0

    return float(
        np.min(normalized_scores)
    )


def score_spread(
    scores: Iterable[Any],
) -> float:
    """
    Calculate the difference between the highest and lowest scores.

    A small spread means that the retrieved results have similar
    relevance scores. A large spread means one or more sources are
    much stronger than the others.

    Args:
        scores:
            Collection of similarity scores.

    Returns:
        Difference between maximum and minimum score.
    """

    normalized_scores = clean_scores(scores)

    if not normalized_scores:
        return 0.0

    return float(
        np.max(normalized_scores)
        - np.min(normalized_scores)
    )


def confidence_label(
    confidence_score: Any,
) -> str:
    """
    Convert a numeric confidence score into a readable label.

    Thresholds:
    - 0.80 to 1.00: Very High
    - 0.70 to 0.79: High
    - 0.55 to 0.69: Medium
    - 0.35 to 0.54: Low
    - Below 0.35: Very Low

    Args:
        confidence_score:
            Confidence value between 0 and 1.

    Returns:
        Confidence label.
    """

    score = normalize_score(confidence_score)

    if score >= 0.80:
        return "Very High"

    if score >= 0.70:
        return "High"

    if score >= 0.55:
        return "Medium"

    if score >= 0.35:
        return "Low"

    return "Very Low"


def calculate_confidence_from_scores(
    scores: Iterable[Any],
    highest_score_weight: float = 0.65,
    average_score_weight: float = 0.35,
) -> dict[str, Any]:
    """
    Calculate retrieval confidence from similarity scores.

    The strongest result receives more importance than the average
    result because the top retrieved chunk usually has the greatest
    influence on the generated answer.

    Formula:

        confidence =
            highest_similarity * highest_score_weight
            +
            average_similarity * average_score_weight

    Args:
        scores:
            Collection of FAISS similarity scores.

        highest_score_weight:
            Weight assigned to the best score.

        average_score_weight:
            Weight assigned to the mean score.

    Returns:
        Dictionary containing confidence metrics.
    """

    normalized_scores = clean_scores(scores)

    if not normalized_scores:
        return {
            "score": 0.0,
            "percentage": 0.0,
            "label": NO_EVIDENCE_LABEL,
            "average_similarity": 0.0,
            "highest_similarity": 0.0,
            "lowest_similarity": 0.0,
            "score_spread": 0.0,
            "source_count": 0,
        }

    if highest_score_weight < 0:
        raise ValueError(
            "highest_score_weight cannot be negative."
        )

    if average_score_weight < 0:
        raise ValueError(
            "average_score_weight cannot be negative."
        )

    total_weight = (
        highest_score_weight
        + average_score_weight
    )

    if total_weight <= 0:
        raise ValueError(
            "The total confidence weight must be greater than zero."
        )

    normalized_highest_weight = (
        highest_score_weight / total_weight
    )

    normalized_average_weight = (
        average_score_weight / total_weight
    )

    average_score = average_similarity(
        normalized_scores
    )

    highest_score = highest_similarity(
        normalized_scores
    )

    lowest_score = lowest_similarity(
        normalized_scores
    )

    spread = score_spread(
        normalized_scores
    )

    confidence_score = (
        highest_score * normalized_highest_weight
        + average_score * normalized_average_weight
    )

    confidence_score = normalize_score(
        confidence_score
    )

    return {
        "score": round(
            confidence_score,
            4,
        ),
        "percentage": round(
            confidence_score * 100,
            2,
        ),
        "label": confidence_label(
            confidence_score
        ),
        "average_similarity": round(
            average_score,
            4,
        ),
        "highest_similarity": round(
            highest_score,
            4,
        ),
        "lowest_similarity": round(
            lowest_score,
            4,
        ),
        "score_spread": round(
            spread,
            4,
        ),
        "source_count": len(
            normalized_scores
        ),
    }


def calculate_confidence(
    sources: list[dict[str, Any]],
    highest_score_weight: float = 0.65,
    average_score_weight: float = 0.35,
) -> dict[str, Any]:
    """
    Calculate retrieval confidence directly from search-result sources.

    Args:
        sources:
            List of semantic-search result dictionaries.

        highest_score_weight:
            Weight assigned to the strongest retrieved source.

        average_score_weight:
            Weight assigned to the average retrieved-source score.

    Returns:
        Dictionary containing confidence metrics.
    """

    if not sources:
        return calculate_confidence_from_scores(
            scores=[],
            highest_score_weight=highest_score_weight,
            average_score_weight=average_score_weight,
        )

    scores = [
        extract_similarity_score(source)
        for source in sources
    ]

    return calculate_confidence_from_scores(
        scores=scores,
        highest_score_weight=highest_score_weight,
        average_score_weight=average_score_weight,
    )


def is_confident(
    confidence: dict[str, Any] | float,
    minimum_score: float = 0.55,
) -> bool:
    """
    Check whether confidence meets a required threshold.

    Args:
        confidence:
            Confidence dictionary or direct numeric score.

        minimum_score:
            Minimum acceptable confidence score.

    Returns:
        True when confidence meets the threshold.
    """

    if not 0.0 <= minimum_score <= 1.0:
        raise ValueError(
            "minimum_score must be between 0 and 1."
        )

    if isinstance(confidence, dict):
        score = confidence.get(
            "score",
            0.0,
        )
    else:
        score = confidence

    return normalize_score(score) >= minimum_score


def confidence_message(
    confidence: dict[str, Any],
) -> str:
    """
    Create a user-friendly confidence explanation.

    Args:
        confidence:
            Confidence dictionary created by calculate_confidence().

    Returns:
        Human-readable confidence message.
    """

    if not confidence:
        return (
            "No confidence information is available."
        )

    label = str(
        confidence.get(
            "label",
            NO_EVIDENCE_LABEL,
        )
    )

    percentage = float(
        confidence.get(
            "percentage",
            0.0,
        )
    )

    source_count = int(
        confidence.get(
            "source_count",
            0,
        )
    )

    if source_count == 0:
        return (
            "No supporting research sources were found."
        )

    return (
        f"Retrieval confidence is {label} "
        f"({percentage:.2f}%) based on "
        f"{source_count} retrieved source"
        f"{'s' if source_count != 1 else ''}."
    )