"""
utils/research_paper_comparison.py
==================================

Compact, fully functional research-paper comparison module for a Streamlit
AI Research Assistant.

Core features
-------------
- Compare two or more research papers
- Section-wise comparison
- SentenceTransformer semantic similarity
- TF-IDF similarity
- Hybrid similarity
- Keyword overlap
- Citation overlap
- Similarity matrix
- Paper ranking
- Streamlit-ready rendering helpers
- Graceful fallback when optional libraries are unavailable

Recommended installation
------------------------
pip install sentence-transformers scikit-learn numpy pandas streamlit

Typical usage
-------------
from utils.research_paper_comparison import compare_research_papers

result = compare_research_papers(
    papers=[
        {"title": "Paper A", "text": paper_a_text},
        {"title": "Paper B", "text": paper_b_text},
    ]
)

print(result["summary"])
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import lru_cache
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence


# ============================================================
# Optional dependencies
# ============================================================

try:
    import numpy as np
except Exception:
    np = None

try:
    import pandas as pd
except Exception:
    pd = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity
except Exception:
    TfidfVectorizer = None
    sk_cosine_similarity = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None


ProgressCallback = Callable[[float, str], None]


# ============================================================
# Enums and data models
# ============================================================

class SimilarityMethod(str, Enum):
    AUTO = "auto"
    SEMANTIC = "semantic"
    TFIDF = "tfidf"
    HYBRID = "hybrid"
    JACCARD = "jaccard"


class ResearchSection(str, Enum):
    TITLE = "title"
    ABSTRACT = "abstract"
    INTRODUCTION = "introduction"
    OBJECTIVES = "objectives"
    METHODOLOGY = "methodology"
    DATASET = "dataset"
    RESULTS = "results"
    DISCUSSION = "discussion"
    LIMITATIONS = "limitations"
    FUTURE_WORK = "future_work"
    CONCLUSION = "conclusion"
    REFERENCES = "references"
    OTHER = "other"


@dataclass
class ComparisonConfig:
    method: SimilarityMethod | str = SimilarityMethod.AUTO
    embedding_model: str = "all-MiniLM-L6-v2"
    semantic_weight: float = 0.7
    tfidf_weight: float = 0.3
    top_keywords: int = 20
    batch_size: int = 16
    minimum_section_words: int = 10
    maximum_document_words: int = 50000
    normalize_embeddings: bool = True
    include_sections: tuple[str, ...] = (
        "abstract",
        "introduction",
        "objectives",
        "methodology",
        "dataset",
        "results",
        "discussion",
        "limitations",
        "future_work",
        "conclusion",
    )

    def validate(self) -> None:
        self.method = normalize_method(self.method)

        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        if self.top_keywords < 1:
            raise ValueError("top_keywords must be at least 1.")

        if self.maximum_document_words < 100:
            raise ValueError("maximum_document_words must be at least 100.")

        if self.semantic_weight < 0 or self.tfidf_weight < 0:
            raise ValueError("Similarity weights cannot be negative.")

        total = self.semantic_weight + self.tfidf_weight

        if total <= 0:
            raise ValueError("At least one similarity weight must be positive.")

        self.semantic_weight /= total
        self.tfidf_weight /= total


@dataclass
class ParsedPaper:
    paper_id: str
    title: str
    text: str
    sections: dict[str, str]
    keywords: list[str]
    citations: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)
    word_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PairComparison:
    paper_a_id: str
    paper_b_id: str
    paper_a_title: str
    paper_b_title: str
    overall_score: float
    semantic_score: Optional[float]
    tfidf_score: Optional[float]
    keyword_overlap_score: float
    citation_overlap_score: float
    common_keywords: list[str]
    unique_keywords_a: list[str]
    unique_keywords_b: list[str]
    common_citations: list[str]
    section_scores: dict[str, float]
    method: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ============================================================
# Constants
# ============================================================

SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "abstract": ("abstract", "summary"),
    "introduction": ("introduction", "overview"),
    "objectives": (
        "objective",
        "objectives",
        "aim",
        "aims",
        "research questions",
        "problem statement",
    ),
    "methodology": (
        "method",
        "methods",
        "methodology",
        "materials and methods",
        "proposed method",
        "proposed approach",
    ),
    "dataset": (
        "dataset",
        "datasets",
        "data",
        "data collection",
        "data source",
    ),
    "results": (
        "results",
        "findings",
        "experimental results",
        "evaluation results",
    ),
    "discussion": (
        "discussion",
        "analysis",
        "interpretation",
        "results and discussion",
    ),
    "limitations": (
        "limitations",
        "limitation",
        "threats to validity",
    ),
    "future_work": (
        "future work",
        "future research",
        "recommendations",
    ),
    "conclusion": (
        "conclusion",
        "conclusions",
        "concluding remarks",
        "summary and conclusion",
    ),
    "references": (
        "references",
        "bibliography",
        "works cited",
    ),
}


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "having", "he", "her", "here", "hers", "him", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "may", "might", "more",
    "most", "no", "not", "of", "on", "or", "our", "ours", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "under",
    "up", "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "why", "will", "with", "would", "you", "your",
    "paper", "study", "research", "article", "result", "results", "method",
    "methods", "model", "models", "using", "used", "use", "based", "data",
    "approach", "system", "systems", "proposed", "analysis", "section",
}


# ============================================================
# General helpers
# ============================================================

def normalize_method(method: SimilarityMethod | str) -> SimilarityMethod:
    if isinstance(method, SimilarityMethod):
        return method

    value = str(method).strip().lower().replace("-", "_").replace(" ", "_")

    aliases = {
        "auto": SimilarityMethod.AUTO,
        "semantic": SimilarityMethod.SEMANTIC,
        "embedding": SimilarityMethod.SEMANTIC,
        "tfidf": SimilarityMethod.TFIDF,
        "tf_idf": SimilarityMethod.TFIDF,
        "hybrid": SimilarityMethod.HYBRID,
        "combined": SimilarityMethod.HYBRID,
        "jaccard": SimilarityMethod.JACCARD,
    }

    if value not in aliases:
        raise ValueError(f"Unsupported similarity method: {method}")

    return aliases[value]


def clean_text(text: Any) -> str:
    if text is None:
        return ""

    value = unicodedata.normalize("NFKC", str(text))
    value = value.replace("\x00", " ")
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r" *\n *", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)

    return value.strip()


def normalize_inline(text: Any) -> str:
    return re.sub(r"\s+", " ", clean_text(text)).strip()


def count_words(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", clean_text(text)))


def truncate_words(text: str, maximum_words: int) -> str:
    words = clean_text(text).split()
    if len(words) <= maximum_words:
        return clean_text(text)
    return " ".join(words[:maximum_words])


def emit_progress(
    callback: Optional[ProgressCallback],
    value: float,
    message: str,
) -> None:
    if callback is None:
        return

    try:
        callback(max(0.0, min(float(value), 1.0)), message)
    except Exception:
        pass


def make_paper_id(title: str, text: str) -> str:
    title_slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"{title_slug[:40] or 'paper'}-{digest}"


def score_label(score: float) -> str:
    score = max(0.0, min(float(score), 1.0))

    if score < 0.20:
        return "Very Low"
    if score < 0.40:
        return "Low"
    if score < 0.60:
        return "Moderate"
    if score < 0.80:
        return "High"
    return "Very High"


def dependency_status() -> dict[str, bool]:
    return {
        "numpy": np is not None,
        "pandas": pd is not None,
        "scikit_learn": (
            TfidfVectorizer is not None
            and sk_cosine_similarity is not None
        ),
        "sentence_transformers": SentenceTransformer is not None,
    }


def resolve_method(method: SimilarityMethod | str) -> SimilarityMethod:
    normalized = normalize_method(method)

    if normalized != SimilarityMethod.AUTO:
        return normalized

    if SentenceTransformer is not None and TfidfVectorizer is not None:
        return SimilarityMethod.HYBRID

    if SentenceTransformer is not None:
        return SimilarityMethod.SEMANTIC

    if TfidfVectorizer is not None:
        return SimilarityMethod.TFIDF

    return SimilarityMethod.JACCARD


# ============================================================
# Section extraction
# ============================================================

def normalize_heading(heading: str) -> str:
    value = normalize_inline(heading)
    value = re.sub(
        r"^\s*(?:section\s+)?\d+(?:\.\d+)*[\s.:)-]*",
        "",
        value,
        flags=re.IGNORECASE,
    )
    return value.strip(" .:-").lower()


def canonical_section(heading: str) -> Optional[str]:
    value = normalize_heading(heading)

    for canonical, aliases in SECTION_ALIASES.items():
        if value == canonical.replace("_", " "):
            return canonical
        if value in aliases:
            return canonical

    return None


def looks_like_heading(line: str) -> bool:
    value = normalize_inline(line)

    if not value or len(value) > 120:
        return False

    words = value.split()

    if len(words) > 12:
        return False

    if value.endswith((".", "!", "?")):
        return False

    if canonical_section(value):
        return True

    letters = [char for char in value if char.isalpha()]

    if not letters:
        return False

    uppercase_ratio = sum(char.isupper() for char in letters) / len(letters)
    title_ratio = sum(word[:1].isupper() for word in words) / max(len(words), 1)

    return uppercase_ratio > 0.7 or title_ratio > 0.8


def extract_sections(
    text: str,
    minimum_section_words: int = 10,
) -> dict[str, str]:
    value = clean_text(text)
    lines = value.splitlines()

    sections: dict[str, list[str]] = {}
    current_section = "other"

    for line in lines:
        stripped = normalize_inline(line)

        if not stripped:
            continue

        if looks_like_heading(stripped):
            section = canonical_section(stripped)
            if section:
                current_section = section
                sections.setdefault(current_section, [])
                continue

        sections.setdefault(current_section, []).append(stripped)

    cleaned_sections: dict[str, str] = {}

    for section, section_lines in sections.items():
        section_text = clean_text("\n".join(section_lines))

        if count_words(section_text) >= minimum_section_words:
            cleaned_sections[section] = section_text

    if not cleaned_sections:
        cleaned_sections["other"] = value

    return cleaned_sections


# ============================================================
# Keyword extraction
# ============================================================

def tokenize_keywords(text: str) -> list[str]:
    tokens = re.findall(
        r"\b[a-zA-Z][a-zA-Z0-9_-]{1,}\b",
        clean_text(text).lower(),
    )
    return [token for token in tokens if token not in STOPWORDS]


def extract_keywords(text: str, top_n: int = 20) -> list[str]:
    value = clean_text(text)

    if not value:
        return []

    if TfidfVectorizer is not None:
        paragraphs = [
            normalize_inline(part)
            for part in re.split(r"\n{2,}|(?<=[.!?])\s+", value)
            if count_words(part) >= 5
        ]

        if not paragraphs:
            paragraphs = [value]

        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words=list(STOPWORDS),
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_-]+\b",
        )

        try:
            matrix = vectorizer.fit_transform(paragraphs)
            terms = vectorizer.get_feature_names_out()
            scores = matrix.mean(axis=0).A1

            ranked = sorted(
                zip(terms, scores),
                key=lambda item: float(item[1]),
                reverse=True,
            )

            return [term for term, _ in ranked[:top_n]]
        except ValueError:
            pass

    counts = Counter(tokenize_keywords(value))
    return [term for term, _ in counts.most_common(top_n)]


def compare_keyword_sets(
    keywords_a: Sequence[str],
    keywords_b: Sequence[str],
) -> dict[str, Any]:
    set_a = {normalize_inline(item).lower() for item in keywords_a if item}
    set_b = {normalize_inline(item).lower() for item in keywords_b if item}

    common = sorted(set_a & set_b)
    unique_a = sorted(set_a - set_b)
    unique_b = sorted(set_b - set_a)
    union = set_a | set_b

    score = len(common) / len(union) if union else 0.0

    return {
        "score": float(score),
        "common": common,
        "unique_a": unique_a,
        "unique_b": unique_b,
    }


# ============================================================
# Citation extraction
# ============================================================

def normalize_citation(citation: str) -> str:
    value = normalize_inline(citation).lower()
    value = re.sub(r"^\[\d+\]\s*", "", value)
    value = re.sub(r"^\d+[.)]\s*", "", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip(" .")


def extract_citations(text: str, sections: Mapping[str, str]) -> list[str]:
    references_text = sections.get("references", "")

    if not references_text:
        match = re.search(
            r"\n\s*(references|bibliography|works cited)\s*\n(.+)$",
            clean_text(text),
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            references_text = match.group(2)

    if not references_text:
        return []

    lines = [
        normalize_inline(line)
        for line in references_text.splitlines()
        if normalize_inline(line)
    ]

    entries: list[str] = []
    current: list[str] = []

    for line in lines:
        starts_new = bool(re.match(r"^(?:\[\d+\]|\d+[.)])\s+", line))

        if starts_new and current:
            entries.append(normalize_citation(" ".join(current)))
            current = [line]
        else:
            current.append(line)

    if current:
        entries.append(normalize_citation(" ".join(current)))

    if len(entries) <= 1:
        entries = [
            normalize_citation(item)
            for item in re.split(r"\n\s*\n", references_text)
            if count_words(item) >= 3
        ]

    return [entry for entry in entries if count_words(entry) >= 3]


def citation_key(citation: str) -> str:
    normalized = normalize_citation(citation)

    doi = re.search(
        r"\b10\.\d{4,9}/[-._;()/:a-z0-9]+\b",
        normalized,
        flags=re.IGNORECASE,
    )
    if doi:
        return doi.group(0).lower()

    year = re.search(r"\b(?:19|20)\d{2}\b", normalized)
    year_value = year.group(0) if year else ""

    words = re.findall(r"\b[a-z][a-z0-9'-]+\b", normalized)
    important = [word for word in words if word not in STOPWORDS][:10]

    return "|".join(([year_value] if year_value else []) + important)


def compare_citations(
    citations_a: Sequence[str],
    citations_b: Sequence[str],
) -> dict[str, Any]:
    map_a = {citation_key(item): item for item in citations_a if citation_key(item)}
    map_b = {citation_key(item): item for item in citations_b if citation_key(item)}

    common_keys = sorted(set(map_a) & set(map_b))
    union = set(map_a) | set(map_b)
    score = len(common_keys) / len(union) if union else 0.0

    return {
        "score": float(score),
        "common": [map_a[key] for key in common_keys],
        "count_a": len(map_a),
        "count_b": len(map_b),
    }


# ============================================================
# Similarity functions
# ============================================================

@lru_cache(maxsize=4)
def load_embedding_model(model_name: str) -> Any:
    if SentenceTransformer is None:
        raise ImportError(
            "sentence-transformers is not installed. "
            "Run: pip install sentence-transformers"
        )

    return SentenceTransformer(model_name)


def cosine_similarity_manual(
    vector_a: Sequence[float],
    vector_b: Sequence[float],
) -> float:
    if len(vector_a) != len(vector_b):
        raise ValueError("Vectors must have the same length.")

    dot = sum(float(a) * float(b) for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(float(a) ** 2 for a in vector_a))
    norm_b = math.sqrt(sum(float(b) ** 2 for b in vector_b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return max(0.0, min(dot / (norm_a * norm_b), 1.0))


def semantic_similarity(
    text_a: str,
    text_b: str,
    model_name: str,
    batch_size: int,
    normalize_embeddings: bool,
) -> float:
    model = load_embedding_model(model_name)

    embeddings = model.encode(
        [normalize_inline(text_a), normalize_inline(text_b)],
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
        show_progress_bar=False,
    )

    vector_a = embeddings[0]
    vector_b = embeddings[1]

    if np is not None:
        denominator = float(np.linalg.norm(vector_a) * np.linalg.norm(vector_b))
        if denominator == 0:
            return 0.0
        return max(0.0, min(float(np.dot(vector_a, vector_b) / denominator), 1.0))

    return cosine_similarity_manual(vector_a, vector_b)


def tfidf_similarity(text_a: str, text_b: str) -> float:
    if TfidfVectorizer is None or sk_cosine_similarity is None:
        return jaccard_similarity(text_a, text_b)

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=list(STOPWORDS),
        ngram_range=(1, 2),
        sublinear_tf=True,
    )

    try:
        matrix = vectorizer.fit_transform([text_a, text_b])
    except ValueError:
        return 0.0

    return max(
        0.0,
        min(float(sk_cosine_similarity(matrix[0:1], matrix[1:2])[0][0]), 1.0),
    )


def jaccard_similarity(text_a: str, text_b: str) -> float:
    set_a = set(tokenize_keywords(text_a))
    set_b = set(tokenize_keywords(text_b))

    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0

    return len(set_a & set_b) / len(set_a | set_b)


def compare_texts(
    text_a: str,
    text_b: str,
    config: ComparisonConfig,
) -> dict[str, Any]:
    method = resolve_method(config.method)
    semantic_score: Optional[float] = None
    tfidf_score: Optional[float] = None

    if method == SimilarityMethod.SEMANTIC:
        semantic_score = semantic_similarity(
            text_a,
            text_b,
            config.embedding_model,
            config.batch_size,
            config.normalize_embeddings,
        )
        score = semantic_score

    elif method == SimilarityMethod.TFIDF:
        tfidf_score = tfidf_similarity(text_a, text_b)
        score = tfidf_score

    elif method == SimilarityMethod.JACCARD:
        score = jaccard_similarity(text_a, text_b)

    elif method == SimilarityMethod.HYBRID:
        semantic_score = semantic_similarity(
            text_a,
            text_b,
            config.embedding_model,
            config.batch_size,
            config.normalize_embeddings,
        )
        tfidf_score = tfidf_similarity(text_a, text_b)

        score = (
            config.semantic_weight * semantic_score
            + config.tfidf_weight * tfidf_score
        )

    else:
        raise ValueError(f"Unsupported method: {method}")

    return {
        "score": max(0.0, min(float(score), 1.0)),
        "semantic_score": semantic_score,
        "tfidf_score": tfidf_score,
        "method": method.value,
    }


# ============================================================
# Paper parsing
# ============================================================

def infer_title(text: str) -> str:
    lines = [normalize_inline(line) for line in clean_text(text).splitlines() if line.strip()]

    for line in lines[:10]:
        if 3 <= len(line.split()) <= 25 and len(line) <= 220:
            if not canonical_section(line):
                return line

    return lines[0] if lines else "Untitled Paper"


def parse_paper(
    paper: str | Mapping[str, Any],
    config: Optional[ComparisonConfig] = None,
) -> ParsedPaper:
    runtime = config or ComparisonConfig()
    runtime.validate()

    if isinstance(paper, str):
        raw_text = paper
        metadata: dict[str, Any] = {}
    elif isinstance(paper, Mapping):
        raw_text = str(
            paper.get("text")
            or paper.get("content")
            or paper.get("raw_text")
            or ""
        )
        metadata = dict(paper.get("metadata") or {})

        for key in ("title", "authors", "year", "filename", "source"):
            if key in paper and key not in metadata:
                metadata[key] = paper[key]
    else:
        raise TypeError("Paper must be a string or mapping.")

    text = clean_text(raw_text)

    if count_words(text) < 20:
        raise ValueError("Each research paper must contain at least 20 words.")

    text = truncate_words(text, runtime.maximum_document_words)

    title = normalize_inline(metadata.get("title") or infer_title(text))
    paper_id = normalize_inline(metadata.get("paper_id") or make_paper_id(title, text))
    sections = extract_sections(text, runtime.minimum_section_words)
    keywords = extract_keywords(text, runtime.top_keywords)
    citations = extract_citations(text, sections)

    return ParsedPaper(
        paper_id=paper_id,
        title=title,
        text=text,
        sections=sections,
        keywords=keywords,
        citations=citations,
        metadata=metadata,
        word_count=count_words(text),
    )


def parse_papers(
    papers: Sequence[str | Mapping[str, Any]],
    config: Optional[ComparisonConfig] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> list[ParsedPaper]:
    runtime = config or ComparisonConfig()
    runtime.validate()

    if len(papers) < 2:
        raise ValueError("At least two papers are required.")

    parsed: list[ParsedPaper] = []

    for index, paper in enumerate(papers, start=1):
        emit_progress(
            progress_callback,
            (index - 1) / len(papers),
            f"Parsing paper {index} of {len(papers)}...",
        )
        parsed.append(parse_paper(paper, runtime))

    ids = [paper.paper_id for paper in parsed]

    if len(ids) != len(set(ids)):
        for index, paper in enumerate(parsed, start=1):
            paper.paper_id = f"{paper.paper_id}-{index}"

    emit_progress(progress_callback, 1.0, "All papers parsed.")
    return parsed


# ============================================================
# Pairwise and multi-paper comparison
# ============================================================

def compare_sections(
    paper_a: ParsedPaper,
    paper_b: ParsedPaper,
    config: ComparisonConfig,
) -> dict[str, float]:
    scores: dict[str, float] = {}

    for section in config.include_sections:
        text_a = paper_a.sections.get(section, "")
        text_b = paper_b.sections.get(section, "")

        if not text_a or not text_b:
            continue

        scores[section] = compare_texts(text_a, text_b, config)["score"]

    return scores


def compare_pair(
    paper_a: ParsedPaper,
    paper_b: ParsedPaper,
    config: Optional[ComparisonConfig] = None,
) -> PairComparison:
    runtime = config or ComparisonConfig()
    runtime.validate()

    full_similarity = compare_texts(paper_a.text, paper_b.text, runtime)
    keyword_result = compare_keyword_sets(paper_a.keywords, paper_b.keywords)
    citation_result = compare_citations(paper_a.citations, paper_b.citations)
    section_scores = compare_sections(paper_a, paper_b, runtime)

    section_mean = statistics.mean(section_scores.values()) if section_scores else 0.0

    overall_score = (
        full_similarity["score"] * 0.70
        + section_mean * 0.20
        + keyword_result["score"] * 0.07
        + citation_result["score"] * 0.03
    )

    return PairComparison(
        paper_a_id=paper_a.paper_id,
        paper_b_id=paper_b.paper_id,
        paper_a_title=paper_a.title,
        paper_b_title=paper_b.title,
        overall_score=max(0.0, min(overall_score, 1.0)),
        semantic_score=full_similarity["semantic_score"],
        tfidf_score=full_similarity["tfidf_score"],
        keyword_overlap_score=keyword_result["score"],
        citation_overlap_score=citation_result["score"],
        common_keywords=keyword_result["common"],
        unique_keywords_a=keyword_result["unique_a"],
        unique_keywords_b=keyword_result["unique_b"],
        common_citations=citation_result["common"],
        section_scores=section_scores,
        method=full_similarity["method"],
    )


def build_similarity_matrix(
    papers: Sequence[ParsedPaper],
    config: Optional[ComparisonConfig] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> list[list[float]]:
    runtime = config or ComparisonConfig()
    runtime.validate()

    size = len(papers)
    matrix = [[0.0 for _ in range(size)] for _ in range(size)]
    total_pairs = size * (size - 1) // 2
    completed = 0

    for row in range(size):
        matrix[row][row] = 1.0

        for column in range(row + 1, size):
            result = compare_texts(papers[row].text, papers[column].text, runtime)
            score = result["score"]

            matrix[row][column] = score
            matrix[column][row] = score

            completed += 1
            emit_progress(
                progress_callback,
                completed / max(1, total_pairs),
                f"Building similarity matrix: {completed}/{total_pairs}",
            )

    return matrix


def rank_papers(
    papers: Sequence[ParsedPaper],
    matrix: Sequence[Sequence[float]],
) -> list[dict[str, Any]]:
    rankings: list[dict[str, Any]] = []

    for index, paper in enumerate(papers):
        scores = [
            float(matrix[index][other])
            for other in range(len(papers))
            if other != index
        ]

        average_score = statistics.mean(scores) if scores else 0.0

        rankings.append(
            {
                "paper_id": paper.paper_id,
                "title": paper.title,
                "average_similarity": average_score,
                "label": score_label(average_score),
                "word_count": paper.word_count,
                "keyword_count": len(paper.keywords),
                "citation_count": len(paper.citations),
            }
        )

    rankings.sort(key=lambda item: item["average_similarity"], reverse=True)

    for rank, item in enumerate(rankings, start=1):
        item["rank"] = rank

    return rankings


def comparison_summary(
    papers: Sequence[ParsedPaper],
    pairwise: Sequence[PairComparison],
    matrix: Sequence[Sequence[float]],
) -> dict[str, Any]:
    pair_scores = [item.overall_score for item in pairwise]

    if pair_scores:
        most_similar = max(pairwise, key=lambda item: item.overall_score)
        least_similar = min(pairwise, key=lambda item: item.overall_score)
        average = statistics.mean(pair_scores)
    else:
        most_similar = None
        least_similar = None
        average = 0.0

    return {
        "paper_count": len(papers),
        "pair_count": len(pairwise),
        "average_similarity": average,
        "average_similarity_label": score_label(average),
        "most_similar_pair": most_similar.to_dict() if most_similar else None,
        "least_similar_pair": least_similar.to_dict() if least_similar else None,
        "ranking": rank_papers(papers, matrix),
    }


def compare_research_papers(
    papers: Sequence[str | Mapping[str, Any]],
    config: Optional[ComparisonConfig] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> dict[str, Any]:
    runtime = config or ComparisonConfig()
    runtime.validate()

    emit_progress(progress_callback, 0.02, "Starting research-paper comparison...")

    parsed = parse_papers(
        papers,
        runtime,
        progress_callback=lambda value, message: emit_progress(
            progress_callback,
            0.02 + value * 0.18,
            message,
        ),
    )

    pairwise: list[PairComparison] = []
    total_pairs = len(parsed) * (len(parsed) - 1) // 2
    completed = 0

    for row in range(len(parsed)):
        for column in range(row + 1, len(parsed)):
            pairwise.append(compare_pair(parsed[row], parsed[column], runtime))
            completed += 1

            emit_progress(
                progress_callback,
                0.20 + (completed / max(1, total_pairs)) * 0.45,
                f"Compared paper pair {completed} of {total_pairs}.",
            )

    matrix = build_similarity_matrix(
        parsed,
        runtime,
        progress_callback=lambda value, message: emit_progress(
            progress_callback,
            0.65 + value * 0.25,
            message,
        ),
    )

    summary = comparison_summary(parsed, pairwise, matrix)

    emit_progress(progress_callback, 1.0, "Research-paper comparison completed.")

    return {
        "config": {
            "method": resolve_method(runtime.method).value,
            "embedding_model": runtime.embedding_model,
            "semantic_weight": runtime.semantic_weight,
            "tfidf_weight": runtime.tfidf_weight,
        },
        "papers": [paper.to_dict() for paper in parsed],
        "pairwise_comparisons": [item.to_dict() for item in pairwise],
        "similarity_matrix": {
            "paper_ids": [paper.paper_id for paper in parsed],
            "paper_titles": [paper.title for paper in parsed],
            "matrix": matrix,
        },
        "summary": summary,
        "dependency_status": dependency_status(),
    }


# ============================================================
# DataFrame helpers
# ============================================================

def similarity_matrix_dataframe(result: Mapping[str, Any]) -> Any:
    matrix_info = result["similarity_matrix"]
    titles = matrix_info["paper_titles"]
    matrix = matrix_info["matrix"]

    if pd is None:
        return {
            "index": titles,
            "columns": titles,
            "data": matrix,
        }

    return pd.DataFrame(matrix, index=titles, columns=titles)


def pairwise_dataframe(result: Mapping[str, Any]) -> Any:
    rows = []

    for item in result["pairwise_comparisons"]:
        rows.append(
            {
                "Paper A": item["paper_a_title"],
                "Paper B": item["paper_b_title"],
                "Overall Similarity": round(item["overall_score"], 4),
                "Semantic Similarity": (
                    round(item["semantic_score"], 4)
                    if item["semantic_score"] is not None
                    else None
                ),
                "TF-IDF Similarity": (
                    round(item["tfidf_score"], 4)
                    if item["tfidf_score"] is not None
                    else None
                ),
                "Keyword Overlap": round(item["keyword_overlap_score"], 4),
                "Citation Overlap": round(item["citation_overlap_score"], 4),
                "Label": score_label(item["overall_score"]),
            }
        )

    if pd is None:
        return rows

    return pd.DataFrame(rows)


def section_scores_dataframe(result: Mapping[str, Any]) -> Any:
    rows = []

    for item in result["pairwise_comparisons"]:
        for section, score in item["section_scores"].items():
            rows.append(
                {
                    "Paper A": item["paper_a_title"],
                    "Paper B": item["paper_b_title"],
                    "Section": section.replace("_", " ").title(),
                    "Similarity": round(score, 4),
                    "Label": score_label(score),
                }
            )

    if pd is None:
        return rows

    return pd.DataFrame(rows)


# ============================================================
# Streamlit integration
# ============================================================

def streamlit_progress_callback(
    progress_bar: Any,
    status_placeholder: Any = None,
) -> ProgressCallback:
    def callback(value: float, message: str) -> None:
        percentage = int(max(0.0, min(value, 1.0)) * 100)

        try:
            progress_bar.progress(percentage)
        except Exception:
            try:
                progress_bar.progress(value)
            except Exception:
                pass

        if status_placeholder is not None:
            try:
                status_placeholder.info(message)
            except Exception:
                try:
                    status_placeholder.write(message)
                except Exception:
                    pass

    return callback


def render_streamlit_comparison(
    result: Mapping[str, Any],
    st_module: Any = None,
) -> None:
    if st_module is None:
        try:
            import streamlit as st_module
        except Exception as exc:
            raise ImportError(
                "Streamlit is required for render_streamlit_comparison()."
            ) from exc

    st = st_module
    summary = result["summary"]

    st.subheader("Research Paper Comparison")

    metric_columns = st.columns(4)
    metric_columns[0].metric("Papers", summary["paper_count"])
    metric_columns[1].metric("Comparisons", summary["pair_count"])
    metric_columns[2].metric(
        "Average Similarity",
        f"{summary['average_similarity'] * 100:.1f}%",
    )
    metric_columns[3].metric(
        "Similarity Level",
        summary["average_similarity_label"],
    )

    tab_summary, tab_matrix, tab_sections, tab_keywords, tab_citations = st.tabs(
        [
            "Summary",
            "Similarity Matrix",
            "Section Comparison",
            "Keywords",
            "Citations",
        ]
    )

    with tab_summary:
        st.dataframe(
            pairwise_dataframe(result),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### Paper Ranking")
        ranking = summary["ranking"]

        if pd is not None:
            st.dataframe(pd.DataFrame(ranking), use_container_width=True, hide_index=True)
        else:
            st.write(ranking)

    with tab_matrix:
        matrix_df = similarity_matrix_dataframe(result)
        st.dataframe(matrix_df, use_container_width=True)

    with tab_sections:
        section_df = section_scores_dataframe(result)
        st.dataframe(section_df, use_container_width=True, hide_index=True)

    with tab_keywords:
        for item in result["pairwise_comparisons"]:
            st.markdown(
                f"#### {item['paper_a_title']} vs {item['paper_b_title']}"
            )
            st.write("**Common keywords:**", ", ".join(item["common_keywords"]) or "None")
            st.write(
                f"**Unique to {item['paper_a_title']}:**",
                ", ".join(item["unique_keywords_a"]) or "None",
            )
            st.write(
                f"**Unique to {item['paper_b_title']}:**",
                ", ".join(item["unique_keywords_b"]) or "None",
            )

    with tab_citations:
        for item in result["pairwise_comparisons"]:
            st.markdown(
                f"#### {item['paper_a_title']} vs {item['paper_b_title']}"
            )
            st.metric(
                "Citation Overlap",
                f"{item['citation_overlap_score'] * 100:.1f}%",
            )

            if item["common_citations"]:
                for citation in item["common_citations"]:
                    st.write(f"- {citation}")
            else:
                st.info("No common citations detected.")


# ============================================================
# Export helpers
# ============================================================

def result_to_json(
    result: Mapping[str, Any],
    indent: int = 2,
) -> str:
    return json.dumps(result, indent=indent, ensure_ascii=False, default=str)


def result_to_markdown(result: Mapping[str, Any]) -> str:
    summary = result["summary"]

    lines = [
        "# Research Paper Comparison Report",
        "",
        f"- Papers compared: {summary['paper_count']}",
        f"- Pairwise comparisons: {summary['pair_count']}",
        f"- Average similarity: {summary['average_similarity'] * 100:.2f}%",
        f"- Similarity level: {summary['average_similarity_label']}",
        "",
        "## Pairwise Comparisons",
        "",
    ]

    for item in result["pairwise_comparisons"]:
        lines.extend(
            [
                f"### {item['paper_a_title']} vs {item['paper_b_title']}",
                "",
                f"- Overall similarity: {item['overall_score'] * 100:.2f}%",
                f"- Method: {item['method']}",
                f"- Keyword overlap: {item['keyword_overlap_score'] * 100:.2f}%",
                f"- Citation overlap: {item['citation_overlap_score'] * 100:.2f}%",
                f"- Common keywords: {', '.join(item['common_keywords']) or 'None'}",
                "",
                "#### Section Scores",
                "",
            ]
        )

        for section, score in item["section_scores"].items():
            lines.append(
                f"- {section.replace('_', ' ').title()}: {score * 100:.2f}%"
            )

        lines.append("")

    return "\n".join(lines)


__all__ = [
    "ComparisonConfig",
    "PairComparison",
    "ParsedPaper",
    "ResearchSection",
    "SimilarityMethod",
    "build_similarity_matrix",
    "clean_text",
    "compare_citations",
    "compare_keyword_sets",
    "compare_pair",
    "compare_research_papers",
    "compare_sections",
    "compare_texts",
    "dependency_status",
    "extract_citations",
    "extract_keywords",
    "extract_sections",
    "pairwise_dataframe",
    "parse_paper",
    "parse_papers",
    "rank_papers",
    "render_streamlit_comparison",
    "result_to_json",
    "result_to_markdown",
    "score_label",
    "section_scores_dataframe",
    "similarity_matrix_dataframe",
    "streamlit_progress_callback",
]
