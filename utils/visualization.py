"""
utils/visualization.py
======================

Intermediate-level visualization utilities for a Professional AI Research Assistant.

Supported visualizations
------------------------
- Publication year distribution
- Citation count comparison
- Keyword frequency charts
- Similarity score comparison
- Similarity heatmaps
- Research domain distribution
- Paper length comparison
- Author productivity
- Dataset summary statistics
- Optional word cloud
- Streamlit dashboard integration
- PNG and HTML export helpers

Primary libraries
-----------------
- pandas
- numpy
- matplotlib
- plotly
- wordcloud (optional)
- streamlit (optional)

Example
-------
from utils.visualization import plot_publication_years

papers = [
    {"title": "Paper A", "year": 2022},
    {"title": "Paper B", "year": 2023},
    {"title": "Paper C", "year": 2023},
]

fig = plot_publication_years(papers)
fig.show()
"""

from __future__ import annotations

import io
import math
import re
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

try:
    import plotly.express as px
    import plotly.graph_objects as go
except Exception:
    px = None
    go = None

try:
    from wordcloud import WordCloud
except Exception:
    WordCloud = None


# ============================================================
# Configuration
# ============================================================

@dataclass
class VisualizationConfig:
    title_font_size: int = 20
    axis_font_size: int = 12
    figure_width: int = 900
    figure_height: int = 500
    top_n_keywords: int = 15
    show_grid: bool = True
    transparent_background: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_CONFIG = VisualizationConfig()


# ============================================================
# Validation and normalization
# ============================================================

def _require_plotly() -> None:
    if px is None or go is None:
        raise ImportError(
            "Plotly is required for this visualization. "
            "Install it using: pip install plotly"
        )


def _require_matplotlib() -> None:
    if plt is None:
        raise ImportError(
            "Matplotlib is required for this visualization. "
            "Install it using: pip install matplotlib"
        )


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def safe_numeric(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return default
        return number
    except Exception:
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except Exception:
        return default


def normalize_papers(
    papers: Sequence[Mapping[str, Any]] | pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert paper metadata into a normalized DataFrame.

    Expected columns may include:
    title, year, citations, domain, authors, word_count, similarity
    """
    if isinstance(papers, pd.DataFrame):
        df = papers.copy()
    else:
        df = pd.DataFrame(list(papers))

    if df.empty:
        return pd.DataFrame(
            columns=[
                "title",
                "year",
                "citations",
                "domain",
                "authors",
                "word_count",
                "similarity",
            ]
        )

    defaults = {
        "title": "Untitled Paper",
        "year": np.nan,
        "citations": 0,
        "domain": "Uncategorized",
        "authors": "",
        "word_count": 0,
        "similarity": 0.0,
    }

    for column, default in defaults.items():
        if column not in df.columns:
            df[column] = default

    df["title"] = df["title"].fillna("Untitled Paper").astype(str)
    df["domain"] = df["domain"].fillna("Uncategorized").astype(str)
    df["authors"] = df["authors"].fillna("").astype(str)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["citations"] = pd.to_numeric(df["citations"], errors="coerce").fillna(0)
    df["word_count"] = pd.to_numeric(df["word_count"], errors="coerce").fillna(0)
    df["similarity"] = pd.to_numeric(df["similarity"], errors="coerce").fillna(0)

    return df


def normalize_keywords(
    keywords: Mapping[str, Any]
    | Sequence[str]
    | Sequence[tuple[str, Any]]
    | pd.DataFrame,
) -> pd.DataFrame:
    if isinstance(keywords, pd.DataFrame):
        df = keywords.copy()

        if "keyword" not in df.columns:
            raise ValueError("Keyword DataFrame must contain a 'keyword' column.")

        if "frequency" not in df.columns:
            df["frequency"] = 1

    elif isinstance(keywords, Mapping):
        df = pd.DataFrame(
            [
                {"keyword": clean_text(key), "frequency": safe_numeric(value, 0)}
                for key, value in keywords.items()
            ]
        )

    else:
        items = list(keywords)

        if not items:
            return pd.DataFrame(columns=["keyword", "frequency"])

        if isinstance(items[0], tuple):
            df = pd.DataFrame(items, columns=["keyword", "frequency"])
        else:
            counter = Counter(clean_text(item).lower() for item in items if clean_text(item))
            df = pd.DataFrame(
                counter.items(),
                columns=["keyword", "frequency"],
            )

    df["keyword"] = df["keyword"].fillna("").astype(str)
    df["frequency"] = pd.to_numeric(
        df["frequency"], errors="coerce"
    ).fillna(0)

    df = df[df["keyword"].str.strip() != ""]
    df = (
        df.groupby("keyword", as_index=False)["frequency"]
        .sum()
        .sort_values("frequency", ascending=False)
    )

    return df


def normalize_similarity_matrix(
    matrix: Sequence[Sequence[float]] | np.ndarray | pd.DataFrame,
    labels: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    if isinstance(matrix, pd.DataFrame):
        df = matrix.copy()
    else:
        array = np.asarray(matrix, dtype=float)

        if array.ndim != 2 or array.shape[0] != array.shape[1]:
            raise ValueError("Similarity matrix must be square.")

        if labels is None:
            labels = [f"Paper {i + 1}" for i in range(array.shape[0])]

        if len(labels) != array.shape[0]:
            raise ValueError("Number of labels must match matrix dimensions.")

        df = pd.DataFrame(array, index=labels, columns=labels)

    return df.astype(float)


# ============================================================
# Summary statistics
# ============================================================

def calculate_summary_statistics(
    papers: Sequence[Mapping[str, Any]] | pd.DataFrame,
) -> dict[str, Any]:
    df = normalize_papers(papers)

    valid_years = df["year"].dropna()
    citations = df["citations"].fillna(0)
    word_counts = df["word_count"].fillna(0)

    return {
        "total_papers": int(len(df)),
        "unique_domains": int(df["domain"].nunique()),
        "earliest_year": int(valid_years.min()) if not valid_years.empty else None,
        "latest_year": int(valid_years.max()) if not valid_years.empty else None,
        "total_citations": int(citations.sum()),
        "average_citations": round(float(citations.mean()), 2) if len(df) else 0.0,
        "average_word_count": round(float(word_counts.mean()), 2) if len(df) else 0.0,
        "most_common_domain": (
            df["domain"].mode().iloc[0]
            if not df.empty and not df["domain"].mode().empty
            else None
        ),
    }


def summary_statistics_dataframe(
    papers: Sequence[Mapping[str, Any]] | pd.DataFrame,
) -> pd.DataFrame:
    stats = calculate_summary_statistics(papers)
    return pd.DataFrame(
        [{"metric": key.replace("_", " ").title(), "value": value}
         for key, value in stats.items()]
    )


# ============================================================
# Plotly visualizations
# ============================================================

def plot_publication_years(
    papers: Sequence[Mapping[str, Any]] | pd.DataFrame,
    title: str = "Publication Year Distribution",
):
    _require_plotly()

    df = normalize_papers(papers)
    year_counts = (
        df.dropna(subset=["year"])
        .assign(year=lambda x: x["year"].astype(int))
        .groupby("year")
        .size()
        .reset_index(name="paper_count")
        .sort_values("year")
    )

    fig = px.line(
        year_counts,
        x="year",
        y="paper_count",
        markers=True,
        title=title,
        labels={
            "year": "Publication Year",
            "paper_count": "Number of Papers",
        },
    )

    fig.update_layout(
        height=DEFAULT_CONFIG.figure_height,
        margin=dict(l=40, r=30, t=70, b=50),
        hovermode="x unified",
    )

    return fig


def plot_citation_counts(
    papers: Sequence[Mapping[str, Any]] | pd.DataFrame,
    top_n: int = 15,
    title: str = "Citation Count Comparison",
):
    _require_plotly()

    df = normalize_papers(papers)
    data = (
        df[["title", "citations"]]
        .sort_values("citations", ascending=False)
        .head(top_n)
        .sort_values("citations", ascending=True)
    )

    fig = px.bar(
        data,
        x="citations",
        y="title",
        orientation="h",
        title=title,
        labels={
            "citations": "Citation Count",
            "title": "Paper",
        },
    )

    fig.update_layout(
        height=max(450, 35 * len(data) + 180),
        margin=dict(l=40, r=30, t=70, b=50),
    )

    return fig


def plot_keyword_frequency(
    keywords: Mapping[str, Any]
    | Sequence[str]
    | Sequence[tuple[str, Any]]
    | pd.DataFrame,
    top_n: int = 15,
    title: str = "Top Research Keywords",
):
    _require_plotly()

    df = normalize_keywords(keywords).head(top_n)
    df = df.sort_values("frequency", ascending=True)

    fig = px.bar(
        df,
        x="frequency",
        y="keyword",
        orientation="h",
        title=title,
        labels={
            "frequency": "Frequency",
            "keyword": "Keyword",
        },
    )

    fig.update_layout(
        height=max(450, 32 * len(df) + 180),
        margin=dict(l=40, r=30, t=70, b=50),
    )

    return fig


def plot_similarity_scores(
    titles: Sequence[str],
    scores: Sequence[float],
    title: str = "Paper Similarity Scores",
):
    _require_plotly()

    if len(titles) != len(scores):
        raise ValueError("Titles and scores must have the same length.")

    df = pd.DataFrame(
        {
            "title": [clean_text(item) for item in titles],
            "similarity": [safe_numeric(item) for item in scores],
        }
    ).sort_values("similarity", ascending=True)

    fig = px.bar(
        df,
        x="similarity",
        y="title",
        orientation="h",
        title=title,
        text=df["similarity"].map(lambda value: f"{value:.2f}"),
        labels={
            "similarity": "Similarity Score",
            "title": "Paper",
        },
    )

    fig.update_xaxes(range=[0, max(1.0, float(df["similarity"].max()) * 1.1)])
    fig.update_layout(
        height=max(450, 35 * len(df) + 180),
        margin=dict(l=40, r=30, t=70, b=50),
    )

    return fig


def plot_similarity_heatmap(
    matrix: Sequence[Sequence[float]] | np.ndarray | pd.DataFrame,
    labels: Optional[Sequence[str]] = None,
    title: str = "Research Paper Similarity Heatmap",
):
    _require_plotly()

    df = normalize_similarity_matrix(matrix, labels=labels)

    fig = px.imshow(
        df,
        text_auto=".2f",
        aspect="auto",
        title=title,
        labels={
            "x": "Paper",
            "y": "Paper",
            "color": "Similarity",
        },
        zmin=0,
        zmax=1,
    )

    fig.update_layout(
        height=max(500, 55 * len(df)),
        margin=dict(l=60, r=40, t=70, b=80),
    )

    return fig


def plot_domain_distribution(
    papers: Sequence[Mapping[str, Any]] | pd.DataFrame,
    title: str = "Research Domain Distribution",
):
    _require_plotly()

    df = normalize_papers(papers)
    domain_counts = (
        df["domain"]
        .fillna("Uncategorized")
        .value_counts()
        .reset_index()
    )
    domain_counts.columns = ["domain", "paper_count"]

    fig = px.pie(
        domain_counts,
        names="domain",
        values="paper_count",
        title=title,
        hole=0.35,
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
    )

    fig.update_layout(
        height=DEFAULT_CONFIG.figure_height,
        margin=dict(l=30, r=30, t=70, b=30),
    )

    return fig


def plot_paper_lengths(
    papers: Sequence[Mapping[str, Any]] | pd.DataFrame,
    top_n: int = 15,
    title: str = "Paper Length Comparison",
):
    _require_plotly()

    df = normalize_papers(papers)
    data = (
        df[["title", "word_count"]]
        .sort_values("word_count", ascending=False)
        .head(top_n)
        .sort_values("word_count", ascending=True)
    )

    fig = px.bar(
        data,
        x="word_count",
        y="title",
        orientation="h",
        title=title,
        labels={
            "word_count": "Word Count",
            "title": "Paper",
        },
    )

    fig.update_layout(
        height=max(450, 35 * len(data) + 180),
        margin=dict(l=40, r=30, t=70, b=50),
    )

    return fig


def plot_author_productivity(
    papers: Sequence[Mapping[str, Any]] | pd.DataFrame,
    top_n: int = 15,
    title: str = "Author Productivity",
):
    _require_plotly()

    df = normalize_papers(papers)
    authors: list[str] = []

    for value in df["authors"]:
        if isinstance(value, str):
            parts = re.split(r";|,\s*(?=[A-Z])|\band\b", value)
            authors.extend(
                clean_text(author)
                for author in parts
                if clean_text(author)
            )
        elif isinstance(value, Iterable):
            authors.extend(
                clean_text(author)
                for author in value
                if clean_text(author)
            )

    counts = Counter(authors)
    author_df = pd.DataFrame(
        counts.items(),
        columns=["author", "paper_count"],
    )

    author_df = (
        author_df.sort_values("paper_count", ascending=False)
        .head(top_n)
        .sort_values("paper_count", ascending=True)
    )

    fig = px.bar(
        author_df,
        x="paper_count",
        y="author",
        orientation="h",
        title=title,
        labels={
            "paper_count": "Number of Papers",
            "author": "Author",
        },
    )

    fig.update_layout(
        height=max(450, 35 * len(author_df) + 180),
        margin=dict(l=40, r=30, t=70, b=50),
    )

    return fig


def plot_citations_over_time(
    papers: Sequence[Mapping[str, Any]] | pd.DataFrame,
    title: str = "Citations by Publication Year",
):
    _require_plotly()

    df = normalize_papers(papers)
    data = (
        df.dropna(subset=["year"])
        .assign(year=lambda x: x["year"].astype(int))
        .groupby("year", as_index=False)["citations"]
        .sum()
        .sort_values("year")
    )

    fig = px.line(
        data,
        x="year",
        y="citations",
        markers=True,
        title=title,
        labels={
            "year": "Publication Year",
            "citations": "Total Citations",
        },
    )

    fig.update_layout(
        height=DEFAULT_CONFIG.figure_height,
        margin=dict(l=40, r=30, t=70, b=50),
        hovermode="x unified",
    )

    return fig


# ============================================================
# Matplotlib visualizations
# ============================================================

def matplotlib_keyword_chart(
    keywords: Mapping[str, Any]
    | Sequence[str]
    | Sequence[tuple[str, Any]]
    | pd.DataFrame,
    top_n: int = 15,
    title: str = "Top Research Keywords",
):
    _require_matplotlib()

    df = normalize_keywords(keywords).head(top_n)
    df = df.sort_values("frequency", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(df["keyword"], df["frequency"])
    ax.set_title(title)
    ax.set_xlabel("Frequency")
    ax.set_ylabel("Keyword")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()

    return fig


def matplotlib_publication_years(
    papers: Sequence[Mapping[str, Any]] | pd.DataFrame,
    title: str = "Publication Year Distribution",
):
    _require_matplotlib()

    df = normalize_papers(papers)
    year_counts = (
        df.dropna(subset=["year"])
        .assign(year=lambda x: x["year"].astype(int))
        .groupby("year")
        .size()
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(year_counts.index, year_counts.values, marker="o")
    ax.set_title(title)
    ax.set_xlabel("Publication Year")
    ax.set_ylabel("Number of Papers")
    ax.grid(alpha=0.25)
    fig.tight_layout()

    return fig


def matplotlib_similarity_heatmap(
    matrix: Sequence[Sequence[float]] | np.ndarray | pd.DataFrame,
    labels: Optional[Sequence[str]] = None,
    title: str = "Similarity Heatmap",
):
    _require_matplotlib()

    df = normalize_similarity_matrix(matrix, labels=labels)

    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(df.values, aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(df.columns)))
    ax.set_yticks(range(len(df.index)))
    ax.set_xticklabels(df.columns, rotation=45, ha="right")
    ax.set_yticklabels(df.index)
    ax.set_title(title)

    for row in range(df.shape[0]):
        for col in range(df.shape[1]):
            ax.text(
                col,
                row,
                f"{df.iloc[row, col]:.2f}",
                ha="center",
                va="center",
            )

    fig.colorbar(image, ax=ax, label="Similarity")
    fig.tight_layout()

    return fig


def generate_wordcloud(
    keywords: Mapping[str, Any]
    | Sequence[str]
    | Sequence[tuple[str, Any]]
    | pd.DataFrame,
    width: int = 1000,
    height: int = 500,
    background_color: str = "white",
):
    _require_matplotlib()

    if WordCloud is None:
        raise ImportError(
            "WordCloud is required. Install it using: pip install wordcloud"
        )

    df = normalize_keywords(keywords)

    if df.empty:
        raise ValueError("Cannot generate a word cloud from empty keywords.")

    frequencies = dict(
        zip(df["keyword"], df["frequency"])
    )

    cloud = WordCloud(
        width=width,
        height=height,
        background_color=background_color,
    ).generate_from_frequencies(frequencies)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")
    fig.tight_layout()

    return fig


# ============================================================
# Export helpers
# ============================================================

def plotly_to_html_bytes(fig: Any) -> bytes:
    if fig is None:
        raise ValueError("Figure cannot be None.")

    html = fig.to_html(
        include_plotlyjs="cdn",
        full_html=True,
    )
    return html.encode("utf-8")


def save_plotly_html(
    fig: Any,
    output_path: str | Path,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path), include_plotlyjs="cdn")
    return path


def save_plotly_image(
    fig: Any,
    output_path: str | Path,
    width: int = 1200,
    height: int = 700,
    scale: int = 2,
) -> Path:
    """
    Requires Kaleido:
        pip install kaleido
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        fig.write_image(
            str(path),
            width=width,
            height=height,
            scale=scale,
        )
    except Exception as exc:
        raise RuntimeError(
            "Unable to export Plotly image. Install Kaleido using: "
            "pip install kaleido"
        ) from exc

    return path


def matplotlib_to_png_bytes(
    fig: Any,
    dpi: int = 200,
) -> bytes:
    if fig is None:
        raise ValueError("Figure cannot be None.")

    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=dpi,
        bbox_inches="tight",
    )
    buffer.seek(0)
    return buffer.getvalue()


def save_matplotlib_figure(
    fig: Any,
    output_path: str | Path,
    dpi: int = 200,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
    )

    return path


# ============================================================
# Dashboard helpers
# ============================================================

def build_dashboard_figures(
    papers: Sequence[Mapping[str, Any]] | pd.DataFrame,
    keywords: Optional[
        Mapping[str, Any]
        | Sequence[str]
        | Sequence[tuple[str, Any]]
        | pd.DataFrame
    ] = None,
    similarity_matrix: Optional[
        Sequence[Sequence[float]] | np.ndarray | pd.DataFrame
    ] = None,
    similarity_labels: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    figures = {
        "publication_years": plot_publication_years(papers),
        "citation_counts": plot_citation_counts(papers),
        "domain_distribution": plot_domain_distribution(papers),
        "paper_lengths": plot_paper_lengths(papers),
        "citations_over_time": plot_citations_over_time(papers),
    }

    if keywords is not None:
        figures["keyword_frequency"] = plot_keyword_frequency(keywords)

    if similarity_matrix is not None:
        figures["similarity_heatmap"] = plot_similarity_heatmap(
            similarity_matrix,
            labels=similarity_labels,
        )

    return figures


def render_streamlit_dashboard(
    papers: Sequence[Mapping[str, Any]] | pd.DataFrame,
    keywords: Optional[
        Mapping[str, Any]
        | Sequence[str]
        | Sequence[tuple[str, Any]]
        | pd.DataFrame
    ] = None,
    similarity_matrix: Optional[
        Sequence[Sequence[float]] | np.ndarray | pd.DataFrame
    ] = None,
    similarity_labels: Optional[Sequence[str]] = None,
    st_module: Any = None,
) -> None:
    if st_module is None:
        try:
            import streamlit as st_module
        except Exception as exc:
            raise ImportError(
                "Streamlit is required for render_streamlit_dashboard()."
            ) from exc

    st = st_module
    df = normalize_papers(papers)
    stats = calculate_summary_statistics(df)

    st.subheader("Research Analytics Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Papers", stats["total_papers"])
    col2.metric("Total Citations", stats["total_citations"])
    col3.metric("Research Domains", stats["unique_domains"])
    col4.metric(
        "Average Citations",
        stats["average_citations"],
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Publication Trends",
            "Citation Analysis",
            "Keywords",
            "Similarity",
        ]
    )

    with tab1:
        st.plotly_chart(
            plot_publication_years(df),
            use_container_width=True,
        )
        st.plotly_chart(
            plot_domain_distribution(df),
            use_container_width=True,
        )
        st.plotly_chart(
            plot_paper_lengths(df),
            use_container_width=True,
        )

    with tab2:
        st.plotly_chart(
            plot_citation_counts(df),
            use_container_width=True,
        )
        st.plotly_chart(
            plot_citations_over_time(df),
            use_container_width=True,
        )

    with tab3:
        if keywords is None:
            st.info("No keyword data supplied.")
        else:
            keyword_fig = plot_keyword_frequency(keywords)
            st.plotly_chart(
                keyword_fig,
                use_container_width=True,
            )

            html_data = plotly_to_html_bytes(keyword_fig)
            st.download_button(
                "Download Keyword Chart (HTML)",
                data=html_data,
                file_name="keyword_frequency_chart.html",
                mime="text/html",
            )

    with tab4:
        if similarity_matrix is None:
            st.info("No similarity matrix supplied.")
        else:
            heatmap = plot_similarity_heatmap(
                similarity_matrix,
                labels=similarity_labels,
            )
            st.plotly_chart(
                heatmap,
                use_container_width=True,
            )

    with st.expander("Summary Statistics"):
        st.dataframe(
            summary_statistics_dataframe(df),
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# Compatibility wrapper
# ============================================================

def plot_publication_years_matplotlib(
    papers: Sequence[Mapping[str, Any]] | pd.DataFrame,
):
    """
    Backward-compatible alias for projects expecting a Matplotlib figure.
    """
    return matplotlib_publication_years(papers)


__all__ = [
    "VisualizationConfig",
    "build_dashboard_figures",
    "calculate_summary_statistics",
    "clean_text",
    "generate_wordcloud",
    "matplotlib_keyword_chart",
    "matplotlib_publication_years",
    "matplotlib_similarity_heatmap",
    "matplotlib_to_png_bytes",
    "normalize_keywords",
    "normalize_papers",
    "normalize_similarity_matrix",
    "plot_author_productivity",
    "plot_citation_counts",
    "plot_citations_over_time",
    "plot_domain_distribution",
    "plot_keyword_frequency",
    "plot_paper_lengths",
    "plot_publication_years",
    "plot_publication_years_matplotlib",
    "plot_similarity_heatmap",
    "plot_similarity_scores",
    "plotly_to_html_bytes",
    "render_streamlit_dashboard",
    "save_matplotlib_figure",
    "save_plotly_html",
    "save_plotly_image",
    "summary_statistics_dataframe",
]
