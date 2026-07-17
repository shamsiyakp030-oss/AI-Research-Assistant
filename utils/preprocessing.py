"""
preprocessing.py

Preprocessing utilities for the arXiv research-paper dataset stored in DuckDB.

Features:
- Clean titles, abstracts, authors, categories, and metadata
- Normalize whitespace and Unicode text
- Remove URLs, HTML tags, and control characters
- Remove empty and duplicate papers
- Build a combined searchable text field
- Process data in batches from DuckDB
- Save processed batches as Parquet files
"""

from __future__ import annotations

import html
import re
import unicodedata
from pathlib import Path
from typing import Iterator

import pandas as pd


DEFAULT_TEXT_COLUMNS = [
    "title",
    "abstract",
    "authors",
    "categories",
    "comments",
    "journal-ref",
    "doi",
    "license",
]


def clean_text(value: object) -> str:
    """
    Clean a text value safely.

    Parameters
    ----------
    value:
        Any value from the research-paper dataset.

    Returns
    -------
    str
        Cleaned text.
    """

    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    text = str(value)

    # Decode HTML entities such as &amp;
    text = html.unescape(text)

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    # Remove email addresses
    text = re.sub(
        r"\b[\w.\-+]+@[\w.\-]+\.\w+\b",
        " ",
        text,
    )

    # Remove control characters
    text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", " ", text)

    # Replace tabs and line breaks
    text = text.replace("\t", " ")
    text = text.replace("\n", " ")
    text = text.replace("\r", " ")

    # Normalize repeated whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_categories(value: object) -> str:
    """
    Normalize arXiv category labels.

    Example
    -------
    "cs.AI   cs.LG" -> "cs.AI cs.LG"
    """

    cleaned = clean_text(value)

    if not cleaned:
        return ""

    categories = cleaned.split()

    # Preserve order while removing duplicates
    unique_categories = list(dict.fromkeys(categories))

    return " ".join(unique_categories)


def create_combined_text(
    dataframe: pd.DataFrame,
    include_authors: bool = True,
    include_categories: bool = True,
) -> pd.Series:
    """
    Create the text used for embeddings and semantic search.

    The main content is title plus abstract. Authors and categories
    can optionally be included.
    """

    index = dataframe.index

    title = (
        dataframe["title"]
        if "title" in dataframe.columns
        else pd.Series("", index=index)
    )

    abstract = (
        dataframe["abstract"]
        if "abstract" in dataframe.columns
        else pd.Series("", index=index)
    )

    parts = [
        "Title: " + title.fillna("").astype(str),
        "Abstract: " + abstract.fillna("").astype(str),
    ]

    if include_authors and "authors" in dataframe.columns:
        authors = dataframe["authors"].fillna("").astype(str)
        parts.append("Authors: " + authors)

    if include_categories and "categories" in dataframe.columns:
        categories = dataframe["categories"].fillna("").astype(str)
        parts.append("Categories: " + categories)

    combined = parts[0]

    for part in parts[1:]:
        combined = combined + "\n" + part

    return combined.str.strip()


def preprocess_research_papers(
    dataframe: pd.DataFrame,
    remove_duplicates: bool = True,
    minimum_abstract_length: int = 50,
    include_authors_in_text: bool = True,
    include_categories_in_text: bool = True,
) -> pd.DataFrame:
    """
    Clean and prepare a batch of arXiv research papers.

    Parameters
    ----------
    dataframe:
        Raw paper records loaded from DuckDB.

    remove_duplicates:
        Remove duplicate records using paper ID and title.

    minimum_abstract_length:
        Minimum required abstract length.

    include_authors_in_text:
        Add author names to the combined searchable text.

    include_categories_in_text:
        Add arXiv categories to the combined searchable text.

    Returns
    -------
    pandas.DataFrame
        Cleaned research-paper batch.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame.")

    if dataframe.empty:
        return dataframe.copy()

    processed = dataframe.copy()

    # Ensure expected columns exist
    expected_columns = [
        "id",
        "title",
        "abstract",
        "authors",
        "categories",
        "comments",
        "journal-ref",
        "doi",
        "license",
        "update_date",
    ]

    for column in expected_columns:
        if column not in processed.columns:
            processed[column] = ""

    # Clean text columns
    for column in DEFAULT_TEXT_COLUMNS:
        if column in processed.columns:
            processed[column] = processed[column].apply(clean_text)

    processed["id"] = processed["id"].apply(clean_text)
    processed["update_date"] = processed["update_date"].apply(clean_text)
    processed["categories"] = processed["categories"].apply(
        normalize_categories
    )

    # Remove records without usable identifiers or content
    processed = processed[
        processed["title"].str.len().gt(0)
        | processed["abstract"].str.len().gt(0)
    ]

    # Remove very short or empty abstracts
    processed = processed[
        processed["abstract"].str.len().ge(minimum_abstract_length)
    ]

    if remove_duplicates:
        if "id" in processed.columns:
            processed = processed.drop_duplicates(
                subset=["id"],
                keep="last",
            )

        processed = processed.drop_duplicates(
            subset=["title"],
            keep="first",
        )

    # Main text for embeddings and semantic search
    processed["combined_text"] = create_combined_text(
        processed,
        include_authors=include_authors_in_text,
        include_categories=include_categories_in_text,
    )

    # Helpful metadata fields
    processed["title_length"] = processed["title"].str.len()
    processed["abstract_length"] = processed["abstract"].str.len()
    processed["word_count"] = (
        processed["combined_text"]
        .str.split()
        .str.len()
        .fillna(0)
        .astype("int32")
    )

    processed["primary_category"] = (
        processed["categories"]
        .str.split()
        .str[0]
        .fillna("")
    )

    # Remove rows where searchable text is still too short
    processed = processed[
        processed["combined_text"].str.len().ge(100)
    ]

    processed = processed.reset_index(drop=True)

    return processed


class ResearchPaperPreprocessor:
    """
    Object-oriented wrapper for research-paper preprocessing.
    """

    def __init__(
        self,
        minimum_abstract_length: int = 50,
        remove_duplicates: bool = True,
    ) -> None:
        self.minimum_abstract_length = minimum_abstract_length
        self.remove_duplicates = remove_duplicates

    def transform(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.DataFrame:
        """Preprocess one DataFrame batch."""

        return preprocess_research_papers(
            dataframe=dataframe,
            remove_duplicates=self.remove_duplicates,
            minimum_abstract_length=self.minimum_abstract_length,
        )

    def transform_batches(
        self,
        batches: Iterator[pd.DataFrame],
    ) -> Iterator[pd.DataFrame]:
        """Preprocess multiple DataFrame batches."""

        for batch_number, dataframe in enumerate(batches, start=1):
            cleaned = self.transform(dataframe)

            if cleaned.empty:
                continue

            print(
                f"Processed batch {batch_number}: "
                f"{len(cleaned):,} valid papers"
            )

            yield cleaned


def save_processed_batch(
    dataframe: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """
    Save a processed batch as a Parquet file.
    """

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    dataframe.to_parquet(
        path,
        index=False,
        engine="pyarrow",
        compression="snappy",
    )

    return path