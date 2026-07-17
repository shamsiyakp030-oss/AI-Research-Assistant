"""
utils/chunker.py

Text chunking utilities for research-paper processing.
"""

from __future__ import annotations

import re
from typing import Iterator

import pandas as pd


def clean_chunk_text(text: object) -> str:
    """Normalize text before chunking."""

    if text is None:
        return ""

    cleaned = str(text)
    cleaned = re.sub(r"\s+", " ", cleaned)

    return cleaned.strip()


def chunk_text(
    text: str,
    chunk_size: int = 250,
    overlap: int = 40,
    minimum_words: int = 30,
) -> list[str]:
    """
    Split text into overlapping word-based chunks.
    """

    text = clean_chunk_text(text)

    if not text:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")

    if overlap < 0:
        raise ValueError("overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError(
            "overlap must be smaller than chunk_size."
        )

    if minimum_words <= 0:
        raise ValueError(
            "minimum_words must be greater than 0."
        )

    words = text.split()

    if len(words) < minimum_words:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]

        if len(chunk_words) < minimum_words:
            continue

        chunks.append(" ".join(chunk_words))

        if end >= len(words):
            break

    return chunks


def chunk_research_papers(
    dataframe: pd.DataFrame,
    text_column: str = "combined_text",
    chunk_size: int = 250,
    overlap: int = 40,
    minimum_words: int = 30,
) -> pd.DataFrame:
    """
    Convert research-paper rows into searchable chunk rows.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            "dataframe must be a pandas DataFrame."
        )

    output_columns = [
        "chunk_id",
        "paper_id",
        "chunk_index",
        "title",
        "authors",
        "categories",
        "primary_category",
        "update_date",
        "chunk_text",
        "chunk_word_count",
    ]

    if dataframe.empty:
        return pd.DataFrame(columns=output_columns)

    if text_column not in dataframe.columns:
        raise ValueError(
            f"Required text column not found: {text_column}"
        )

    chunk_records: list[dict] = []

    for row_number, row in dataframe.iterrows():
        paper_id = clean_chunk_text(
            row.get("id", row.get("paper_id", ""))
        )

        if not paper_id:
            paper_id = f"paper_{row_number}"

        title = clean_chunk_text(row.get("title", ""))
        authors = clean_chunk_text(row.get("authors", ""))
        categories = clean_chunk_text(
            row.get("categories", "")
        )
        primary_category = clean_chunk_text(
            row.get("primary_category", "")
        )
        update_date = clean_chunk_text(
            row.get("update_date", "")
        )

        paper_text = row.get(text_column, "")

        paper_chunks = chunk_text(
            text=paper_text,
            chunk_size=chunk_size,
            overlap=overlap,
            minimum_words=minimum_words,
        )

        for chunk_index, chunk in enumerate(paper_chunks):
            chunk_records.append(
                {
                    "chunk_id": (
                        f"{paper_id}_{chunk_index:04d}"
                    ),
                    "paper_id": paper_id,
                    "chunk_index": chunk_index,
                    "title": title,
                    "authors": authors,
                    "categories": categories,
                    "primary_category": primary_category,
                    "update_date": update_date,
                    "chunk_text": chunk,
                    "chunk_word_count": len(
                        chunk.split()
                    ),
                }
            )

    if not chunk_records:
        return pd.DataFrame(columns=output_columns)

    return pd.DataFrame(
        chunk_records,
        columns=output_columns,
    )


def chunk_dataframe_batches(
    batches: Iterator[pd.DataFrame],
    text_column: str = "combined_text",
    chunk_size: int = 250,
    overlap: int = 40,
    minimum_words: int = 30,
) -> Iterator[pd.DataFrame]:
    """
    Chunk multiple DataFrame batches one at a time.
    """

    for batch_number, dataframe in enumerate(
        batches,
        start=1,
    ):
        chunked = chunk_research_papers(
            dataframe=dataframe,
            text_column=text_column,
            chunk_size=chunk_size,
            overlap=overlap,
            minimum_words=minimum_words,
        )

        if chunked.empty:
            continue

        print(
            f"Chunked batch {batch_number}: "
            f"{len(chunked):,} chunks"
        )

        yield chunked