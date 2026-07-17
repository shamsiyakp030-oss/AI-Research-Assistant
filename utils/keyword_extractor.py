"""
utils/keyword_extractor.py
==========================

Production-ready keyword and topic extraction utilities for the
Professional AI Research Assistant.

Supported methods
-----------------
- KeyBERT
- YAKE
- RAKE
- TF-IDF
- Automatic method selection
- Multi-method ensemble extraction

Features
--------
- Optional dependency support with graceful fallbacks
- Research-oriented text cleaning
- N-gram extraction
- Keyword scoring and ranking
- Duplicate and near-duplicate removal
- Topic grouping
- Streamlit-compatible progress callbacks
- CSV and JSON export helpers
- Structured dataclass results
- Cached model loading
- CPU/GPU-compatible SentenceTransformer backend through KeyBERT
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence


LOGGER = logging.getLogger(__name__)

if not LOGGER.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


ProgressCallback = Callable[[float, str], None]


# =========================================================
# Optional dependencies
# =========================================================

try:
    from keybert import KeyBERT  # type: ignore
except Exception:
    KeyBERT = None

try:
    import yake  # type: ignore
except Exception:
    yake = None

try:
    from rake_nltk import Rake  # type: ignore
except Exception:
    Rake = None

try:
    from sklearn.feature_extraction.text import (  # type: ignore
        ENGLISH_STOP_WORDS,
        TfidfVectorizer,
    )
except Exception:
    ENGLISH_STOP_WORDS = frozenset()
    TfidfVectorizer = None


# =========================================================
# Enums and configuration
# =========================================================

class KeywordMethod(str, Enum):
    AUTO = "auto"
    KEYBERT = "keybert"
    YAKE = "yake"
    RAKE = "rake"
    TFIDF = "tfidf"
    ENSEMBLE = "ensemble"


class ScoreDirection(str, Enum):
    HIGHER_IS_BETTER = "higher"
    LOWER_IS_BETTER = "lower"


@dataclass
class KeywordExtractionSettings:
    """
    Runtime settings for keyword extraction.
    """

    method: KeywordMethod | str = KeywordMethod.AUTO
    top_n: int = 15
    min_ngram: int = 1
    max_ngram: int = 3
    language: str = "en"
    remove_stopwords: bool = True
    remove_duplicates: bool = True
    deduplication_threshold: float = 0.82
    include_scores: bool = True
    normalize_scores: bool = True
    use_mmr: bool = False
    diversity: float = 0.5
    keybert_model: str = "all-MiniLM-L6-v2"
    min_keyword_length: int = 2
    max_keyword_length: int = 80
    minimum_frequency: int = 1
    include_topics: bool = True
    topic_count: int = 5
    topic_terms: int = 5
    custom_stopwords: set[str] = field(default_factory=set)

    def validate(self) -> None:
        self.method = normalize_method(self.method)

        if self.top_n < 1:
            raise ValueError("top_n must be at least 1.")
        if self.min_ngram < 1:
            raise ValueError("min_ngram must be at least 1.")
        if self.max_ngram < self.min_ngram:
            raise ValueError("max_ngram must be greater than or equal to min_ngram.")
        if not 0 <= self.deduplication_threshold <= 1:
            raise ValueError("deduplication_threshold must be between 0 and 1.")
        if not 0 <= self.diversity <= 1:
            raise ValueError("diversity must be between 0 and 1.")
        if self.min_keyword_length < 1:
            raise ValueError("min_keyword_length must be at least 1.")
        if self.max_keyword_length < self.min_keyword_length:
            raise ValueError(
                "max_keyword_length must be greater than min_keyword_length."
            )
        if self.minimum_frequency < 1:
            raise ValueError("minimum_frequency must be at least 1.")
        if self.topic_count < 1:
            raise ValueError("topic_count must be at least 1.")
        if self.topic_terms < 1:
            raise ValueError("topic_terms must be at least 1.")


@dataclass
class KeywordItem:
    keyword: str
    score: float
    rank: int
    method: str
    frequency: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TopicItem:
    name: str
    terms: list[str]
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class KeywordExtractionResult:
    keywords: list[KeywordItem]
    topics: list[TopicItem]
    method: str
    text_word_count: int
    text_character_count: int
    language: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "keywords": [item.to_dict() for item in self.keywords],
            "topics": [item.to_dict() for item in self.topics],
            "method": self.method,
            "text_word_count": self.text_word_count,
            "text_character_count": self.text_character_count,
            "language": self.language,
            "metadata": self.metadata,
        }


# =========================================================
# Stopwords and text cleaning
# =========================================================

FALLBACK_ENGLISH_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am",
    "an", "and", "any", "are", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can",
    "could", "did", "do", "does", "doing", "down", "during", "each",
    "few", "for", "from", "further", "had", "has", "have", "having",
    "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself",
    "just", "me", "more", "most", "my", "myself", "no", "nor", "not",
    "now", "of", "off", "on", "once", "only", "or", "other", "our",
    "ours", "ourselves", "out", "over", "own", "same", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "would", "you", "your",
    "yours", "yourself", "yourselves",
}

RESEARCH_STOPWORDS = {
    "paper", "study", "research", "article", "result", "results", "method",
    "methods", "approach", "approaches", "analysis", "using", "used", "use",
    "based", "proposed", "present", "presents", "show", "shows", "shown",
    "data", "dataset", "datasets", "model", "models", "system", "systems",
    "work", "works", "however", "therefore", "also", "may", "can", "could",
    "figure", "table", "section", "et", "al",
}


def clean_text(text: Any) -> str:
    """
    Normalize research text while preserving sentence structure.
    """
    if text is None:
        return ""

    value = unicodedata.normalize("NFKC", str(text))
    value = value.replace("\x00", " ")
    value = value.replace("\r\n", "\n").replace("\r", "\n")

    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"\b\S+@\S+\.\S+\b", " ", value)
    value = re.sub(r"\[[0-9,\-\s]+\]", " ", value)
    value = re.sub(r"\([A-Z][A-Za-z]+(?:\s+et\s+al\.)?,?\s+\d{4}\)", " ", value)
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r" *\n *", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)

    return value.strip()


def normalize_phrase(phrase: str) -> str:
    value = clean_text(phrase).lower()
    value = re.sub(r"^[^\w]+|[^\w]+$", "", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def get_stopwords(
    language: str = "en",
    custom_stopwords: Optional[Iterable[str]] = None,
    include_research_stopwords: bool = True,
) -> set[str]:
    stopwords = set(FALLBACK_ENGLISH_STOPWORDS)

    if ENGLISH_STOP_WORDS:
        stopwords.update(str(item).lower() for item in ENGLISH_STOP_WORDS)

    if include_research_stopwords:
        stopwords.update(RESEARCH_STOPWORDS)

    if custom_stopwords:
        stopwords.update(normalize_phrase(item) for item in custom_stopwords)

    return {item for item in stopwords if item}


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"\b[a-zA-Z][a-zA-Z0-9_\-]*\b", clean_text(text).lower())


def phrase_frequency(text: str, phrase: str) -> int:
    normalized_text = clean_text(text).lower()
    normalized_phrase = normalize_phrase(phrase)
    if not normalized_phrase:
        return 0

    pattern = r"(?<!\w)" + re.escape(normalized_phrase) + r"(?!\w)"
    return len(re.findall(pattern, normalized_text, flags=re.IGNORECASE))


# =========================================================
# Progress helpers
# =========================================================

def emit_progress(
    callback: Optional[ProgressCallback],
    value: float,
    message: str,
) -> None:
    if callback is None:
        return

    try:
        callback(max(0.0, min(float(value), 1.0)), clean_text(message))
    except Exception as exc:
        LOGGER.warning("Progress callback failed: %s", exc)


def create_streamlit_progress_callback(
    progress_bar: Any,
    status_container: Any = None,
) -> ProgressCallback:
    """
    Create a callback compatible with Streamlit progress widgets.
    """

    def callback(value: float, message: str) -> None:
        percentage = int(max(0.0, min(value, 1.0)) * 100)

        try:
            progress_bar.progress(percentage)
        except Exception:
            try:
                progress_bar.progress(value)
            except Exception:
                pass

        if status_container is not None:
            try:
                status_container.info(message)
            except Exception:
                try:
                    status_container.write(message)
                except Exception:
                    pass

    return callback


# =========================================================
# Method and dependency helpers
# =========================================================

def normalize_method(method: KeywordMethod | str) -> KeywordMethod:
    if isinstance(method, KeywordMethod):
        return method

    value = clean_text(method).lower().replace("-", "").replace("_", "")
    aliases = {
        "auto": KeywordMethod.AUTO,
        "keybert": KeywordMethod.KEYBERT,
        "yake": KeywordMethod.YAKE,
        "rake": KeywordMethod.RAKE,
        "tfidf": KeywordMethod.TFIDF,
        "ensemble": KeywordMethod.ENSEMBLE,
        "combined": KeywordMethod.ENSEMBLE,
        "hybrid": KeywordMethod.ENSEMBLE,
    }

    if value not in aliases:
        valid = ", ".join(item.value for item in KeywordMethod)
        raise ValueError(f"Unsupported keyword method: {method}. Use: {valid}.")

    return aliases[value]


def get_dependency_status() -> dict[str, bool]:
    return {
        "keybert": KeyBERT is not None,
        "yake": yake is not None,
        "rake": Rake is not None,
        "tfidf": TfidfVectorizer is not None,
    }


def get_available_methods() -> list[dict[str, Any]]:
    status = get_dependency_status()
    return [
        {
            "method": KeywordMethod.KEYBERT.value,
            "available": status["keybert"],
            "description": "Semantic keyword extraction using transformer embeddings.",
        },
        {
            "method": KeywordMethod.YAKE.value,
            "available": status["yake"],
            "description": "Statistical unsupervised keyword extraction.",
        },
        {
            "method": KeywordMethod.RAKE.value,
            "available": status["rake"],
            "description": "Rapid automatic keyword extraction from phrase co-occurrence.",
        },
        {
            "method": KeywordMethod.TFIDF.value,
            "available": status["tfidf"],
            "description": "TF-IDF-based extraction for statistically important terms.",
        },
        {
            "method": KeywordMethod.ENSEMBLE.value,
            "available": any(status.values()),
            "description": "Combines multiple extraction methods into one ranking.",
        },
    ]


def choose_automatic_method() -> KeywordMethod:
    status = get_dependency_status()

    if status["keybert"]:
        return KeywordMethod.KEYBERT
    if status["yake"]:
        return KeywordMethod.YAKE
    if status["tfidf"]:
        return KeywordMethod.TFIDF
    if status["rake"]:
        return KeywordMethod.RAKE

    raise RuntimeError(
        "No keyword extraction backend is available. Install at least one of: "
        "keybert, yake, scikit-learn, or rake-nltk."
    )


# =========================================================
# Cached model loading
# =========================================================

@lru_cache(maxsize=3)
def load_keybert_model(model_name: str = "all-MiniLM-L6-v2") -> Any:
    if KeyBERT is None:
        raise ImportError(
            "KeyBERT is not installed. Run: pip install keybert sentence-transformers"
        )

    LOGGER.info("Loading KeyBERT model: %s", model_name)
    return KeyBERT(model=model_name)


def clear_model_cache() -> None:
    load_keybert_model.cache_clear()
    LOGGER.info("Keyword extractor model cache cleared.")


# =========================================================
# Candidate validation and deduplication
# =========================================================

def is_valid_keyword(
    phrase: str,
    settings: KeywordExtractionSettings,
    stopwords: set[str],
) -> bool:
    value = normalize_phrase(phrase)

    if not value:
        return False
    if len(value) < settings.min_keyword_length:
        return False
    if len(value) > settings.max_keyword_length:
        return False
    if value.isdigit():
        return False
    if not re.search(r"[a-zA-Z]", value):
        return False

    words = value.split()

    if settings.remove_stopwords and all(word in stopwords for word in words):
        return False

    if len(words) == 1 and words[0] in stopwords:
        return False

    if any(len(word) == 1 and word not in {"r", "c"} for word in words):
        return False

    return True


def token_set_similarity(left: str, right: str) -> float:
    left_tokens = set(normalize_phrase(left).split())
    right_tokens = set(normalize_phrase(right).split())

    if not left_tokens or not right_tokens:
        return 0.0

    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def sequence_similarity(left: str, right: str) -> float:
    left_norm = normalize_phrase(left)
    right_norm = normalize_phrase(right)

    if not left_norm or not right_norm:
        return 0.0

    if left_norm == right_norm:
        return 1.0

    if left_norm in right_norm or right_norm in left_norm:
        shorter = min(len(left_norm), len(right_norm))
        longer = max(len(left_norm), len(right_norm))
        return shorter / longer

    return token_set_similarity(left_norm, right_norm)


def remove_duplicate_keywords(
    items: Sequence[KeywordItem],
    threshold: float = 0.82,
) -> list[KeywordItem]:
    selected: list[KeywordItem] = []

    for item in sorted(items, key=lambda obj: obj.score, reverse=True):
        duplicate = False

        for existing in selected:
            similarity = sequence_similarity(item.keyword, existing.keyword)
            if similarity >= threshold:
                duplicate = True
                break

        if not duplicate:
            selected.append(item)

    for rank, item in enumerate(selected, start=1):
        item.rank = rank

    return selected


def normalize_keyword_scores(
    items: Sequence[KeywordItem],
) -> list[KeywordItem]:
    if not items:
        return []

    scores = [float(item.score) for item in items]
    minimum = min(scores)
    maximum = max(scores)

    output: list[KeywordItem] = []

    for item in items:
        if math.isclose(maximum, minimum):
            normalized = 1.0
        else:
            normalized = (item.score - minimum) / (maximum - minimum)

        output.append(
            KeywordItem(
                keyword=item.keyword,
                score=round(float(normalized), 6),
                rank=item.rank,
                method=item.method,
                frequency=item.frequency,
                metadata=dict(item.metadata),
            )
        )

    return output


# =========================================================
# Individual extraction methods
# =========================================================

def extract_with_keybert(
    text: str,
    settings: KeywordExtractionSettings,
) -> list[KeywordItem]:
    if KeyBERT is None:
        raise ImportError(
            "KeyBERT is not installed. Run: pip install keybert sentence-transformers"
        )

    model = load_keybert_model(settings.keybert_model)
    stopwords = get_stopwords(
        settings.language,
        settings.custom_stopwords,
        include_research_stopwords=False,
    )

    keyphrase_ngram_range = (settings.min_ngram, settings.max_ngram)
    extraction_count = max(settings.top_n * 3, settings.top_n)

    kwargs: dict[str, Any] = {
        "docs": text,
        "keyphrase_ngram_range": keyphrase_ngram_range,
        "stop_words": list(stopwords) if settings.remove_stopwords else None,
        "top_n": extraction_count,
        "use_mmr": settings.use_mmr,
        "diversity": settings.diversity,
    }

    try:
        raw_keywords = model.extract_keywords(**kwargs)
    except TypeError:
        kwargs.pop("diversity", None)
        raw_keywords = model.extract_keywords(**kwargs)

    items: list[KeywordItem] = []

    for index, entry in enumerate(raw_keywords, start=1):
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue

        keyword = normalize_phrase(str(entry[0]))
        score = float(entry[1])

        if not is_valid_keyword(keyword, settings, stopwords):
            continue

        frequency = phrase_frequency(text, keyword)
        if frequency < settings.minimum_frequency:
            continue

        items.append(
            KeywordItem(
                keyword=keyword,
                score=score,
                rank=index,
                method=KeywordMethod.KEYBERT.value,
                frequency=frequency,
            )
        )

    return items


def extract_with_yake(
    text: str,
    settings: KeywordExtractionSettings,
) -> list[KeywordItem]:
    if yake is None:
        raise ImportError("YAKE is not installed. Run: pip install yake")

    stopwords = get_stopwords(
        settings.language,
        settings.custom_stopwords,
        include_research_stopwords=False,
    )

    all_items: list[KeywordItem] = []

    for ngram_size in range(settings.min_ngram, settings.max_ngram + 1):
        extractor = yake.KeywordExtractor(
            lan=settings.language,
            n=ngram_size,
            top=max(settings.top_n * 3, settings.top_n),
            dedupLim=settings.deduplication_threshold,
        )

        raw_keywords = extractor.extract_keywords(text)

        for keyword, raw_score in raw_keywords:
            normalized_keyword = normalize_phrase(keyword)

            if not is_valid_keyword(normalized_keyword, settings, stopwords):
                continue

            frequency = phrase_frequency(text, normalized_keyword)
            if frequency < settings.minimum_frequency:
                continue

            transformed_score = 1.0 / (1.0 + float(raw_score))

            all_items.append(
                KeywordItem(
                    keyword=normalized_keyword,
                    score=transformed_score,
                    rank=0,
                    method=KeywordMethod.YAKE.value,
                    frequency=frequency,
                    metadata={"raw_yake_score": float(raw_score)},
                )
            )

    best_by_keyword: dict[str, KeywordItem] = {}

    for item in all_items:
        existing = best_by_keyword.get(item.keyword)
        if existing is None or item.score > existing.score:
            best_by_keyword[item.keyword] = item

    output = sorted(
        best_by_keyword.values(),
        key=lambda item: item.score,
        reverse=True,
    )

    for rank, item in enumerate(output, start=1):
        item.rank = rank

    return output


def extract_with_rake(
    text: str,
    settings: KeywordExtractionSettings,
) -> list[KeywordItem]:
    if Rake is None:
        raise ImportError("RAKE is not installed. Run: pip install rake-nltk")

    stopwords = get_stopwords(
        settings.language,
        settings.custom_stopwords,
        include_research_stopwords=False,
    )

    rake_extractor = Rake(
        stopwords=list(stopwords),
        min_length=settings.min_ngram,
        max_length=settings.max_ngram,
    )

    try:
        rake_extractor.extract_keywords_from_text(text)
    except LookupError as exc:
        raise RuntimeError(
            "RAKE requires NLTK resources. Run:\n"
            "python -c \"import nltk; nltk.download('stopwords'); "
            "nltk.download('punkt'); nltk.download('punkt_tab')\""
        ) from exc

    raw_phrases = rake_extractor.get_ranked_phrases_with_scores()
    items: list[KeywordItem] = []

    for index, (score, phrase) in enumerate(raw_phrases, start=1):
        keyword = normalize_phrase(phrase)

        if not is_valid_keyword(keyword, settings, stopwords):
            continue

        frequency = phrase_frequency(text, keyword)
        if frequency < settings.minimum_frequency:
            continue

        items.append(
            KeywordItem(
                keyword=keyword,
                score=float(score),
                rank=index,
                method=KeywordMethod.RAKE.value,
                frequency=frequency,
            )
        )

    return items


def extract_with_tfidf(
    text: str,
    settings: KeywordExtractionSettings,
) -> list[KeywordItem]:
    if TfidfVectorizer is None:
        raise ImportError(
            "scikit-learn is not installed. Run: pip install scikit-learn"
        )

    stopwords = get_stopwords(
        settings.language,
        settings.custom_stopwords,
        include_research_stopwords=False,
    )

    documents = [
        clean_text(part)
        for part in re.split(r"\n{2,}|(?<=[.!?])\s+", text)
        if len(clean_text(part).split()) >= 4
    ]

    if len(documents) < 2:
        documents = [text]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=list(stopwords) if settings.remove_stopwords else None,
        ngram_range=(settings.min_ngram, settings.max_ngram),
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_\-]+\b",
        min_df=1,
        max_df=1.0,
        sublinear_tf=True,
    )

    matrix = vectorizer.fit_transform(documents)
    feature_names = vectorizer.get_feature_names_out()

    mean_scores = matrix.mean(axis=0).A1
    score_pairs = sorted(
        zip(feature_names, mean_scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    items: list[KeywordItem] = []

    for index, (keyword, score) in enumerate(score_pairs, start=1):
        normalized_keyword = normalize_phrase(keyword)

        if not is_valid_keyword(normalized_keyword, settings, stopwords):
            continue

        frequency = phrase_frequency(text, normalized_keyword)
        if frequency < settings.minimum_frequency:
            continue

        items.append(
            KeywordItem(
                keyword=normalized_keyword,
                score=float(score),
                rank=index,
                method=KeywordMethod.TFIDF.value,
                frequency=frequency,
            )
        )

        if len(items) >= settings.top_n * 3:
            break

    return items


# =========================================================
# Ensemble extraction
# =========================================================

def reciprocal_rank_score(rank: int, constant: int = 60) -> float:
    return 1.0 / (constant + max(rank, 1))


def combine_keyword_results(
    method_results: dict[str, Sequence[KeywordItem]],
    settings: KeywordExtractionSettings,
) -> list[KeywordItem]:
    combined_scores: defaultdict[str, float] = defaultdict(float)
    frequencies: defaultdict[str, int] = defaultdict(int)
    contributing_methods: defaultdict[str, set[str]] = defaultdict(set)

    for method_name, items in method_results.items():
        normalized_items = normalize_keyword_scores(items)

        for item in normalized_items:
            keyword = normalize_phrase(item.keyword)
            combined_scores[keyword] += (
                0.70 * float(item.score)
                + 0.30 * reciprocal_rank_score(item.rank) * 60
            )
            frequencies[keyword] = max(frequencies[keyword], item.frequency)
            contributing_methods[keyword].add(method_name)

    total_methods = max(1, len(method_results))
    output: list[KeywordItem] = []

    for keyword, score in combined_scores.items():
        method_count = len(contributing_methods[keyword])
        agreement_bonus = method_count / total_methods
        final_score = score / max(1, method_count)
        final_score = 0.85 * final_score + 0.15 * agreement_bonus

        output.append(
            KeywordItem(
                keyword=keyword,
                score=float(final_score),
                rank=0,
                method=KeywordMethod.ENSEMBLE.value,
                frequency=frequencies[keyword],
                metadata={
                    "contributing_methods": sorted(contributing_methods[keyword]),
                    "method_agreement": method_count,
                },
            )
        )

    output.sort(key=lambda item: item.score, reverse=True)

    for rank, item in enumerate(output, start=1):
        item.rank = rank

    return output


def extract_with_ensemble(
    text: str,
    settings: KeywordExtractionSettings,
    progress_callback: Optional[ProgressCallback] = None,
) -> tuple[list[KeywordItem], dict[str, Any]]:
    status = get_dependency_status()
    methods: list[tuple[str, Callable[[str, KeywordExtractionSettings], list[KeywordItem]]]] = []

    if status["keybert"]:
        methods.append((KeywordMethod.KEYBERT.value, extract_with_keybert))
    if status["yake"]:
        methods.append((KeywordMethod.YAKE.value, extract_with_yake))
    if status["tfidf"]:
        methods.append((KeywordMethod.TFIDF.value, extract_with_tfidf))
    if status["rake"]:
        methods.append((KeywordMethod.RAKE.value, extract_with_rake))

    if not methods:
        raise RuntimeError(
            "No keyword extraction backend is available for ensemble extraction."
        )

    method_results: dict[str, list[KeywordItem]] = {}
    failures: dict[str, str] = {}

    for index, (method_name, extractor) in enumerate(methods, start=1):
        emit_progress(
            progress_callback,
            0.10 + 0.55 * ((index - 1) / max(1, len(methods))),
            f"Running {method_name.upper()} keyword extraction...",
        )

        try:
            result = extractor(text, settings)
            if result:
                method_results[method_name] = result
        except Exception as exc:
            LOGGER.warning("%s extraction failed: %s", method_name, exc)
            failures[method_name] = str(exc)

    if not method_results:
        raise RuntimeError(
            "All keyword extraction methods failed. "
            + "; ".join(f"{name}: {message}" for name, message in failures.items())
        )

    combined = combine_keyword_results(method_results, settings)

    metadata = {
        "successful_methods": sorted(method_results.keys()),
        "failed_methods": failures,
        "method_result_counts": {
            name: len(items) for name, items in method_results.items()
        },
    }

    return combined, metadata


# =========================================================
# Topic extraction
# =========================================================

def extract_topics_from_keywords(
    keywords: Sequence[KeywordItem],
    topic_count: int = 5,
    terms_per_topic: int = 5,
) -> list[TopicItem]:
    if not keywords:
        return []

    groups: list[list[KeywordItem]] = []

    for item in keywords:
        placed = False

        for group in groups:
            similarities = [
                token_set_similarity(item.keyword, member.keyword)
                for member in group
            ]
            if similarities and max(similarities) >= 0.25:
                group.append(item)
                placed = True
                break

        if not placed:
            groups.append([item])

    groups.sort(
        key=lambda group: sum(item.score for item in group),
        reverse=True,
    )

    topics: list[TopicItem] = []

    for group_index, group in enumerate(groups[:topic_count], start=1):
        ranked = sorted(group, key=lambda item: item.score, reverse=True)
        terms = [item.keyword for item in ranked[:terms_per_topic]]

        token_counts: Counter[str] = Counter()
        for term in terms:
            token_counts.update(
                token
                for token in normalize_phrase(term).split()
                if len(token) > 2
            )

        if token_counts:
            topic_name = " ".join(
                token.title()
                for token, _ in token_counts.most_common(2)
            )
        else:
            topic_name = f"Topic {group_index}"

        topic_score = sum(item.score for item in ranked) / len(ranked)

        topics.append(
            TopicItem(
                name=topic_name,
                terms=terms,
                score=round(float(topic_score), 6),
                metadata={"keyword_count": len(group)},
            )
        )

    return topics


# =========================================================
# Main extraction API
# =========================================================

def finalize_keyword_items(
    items: Sequence[KeywordItem],
    text: str,
    settings: KeywordExtractionSettings,
) -> list[KeywordItem]:
    stopwords = get_stopwords(
        settings.language,
        settings.custom_stopwords,
        include_research_stopwords=True,
    )

    filtered: list[KeywordItem] = []

    for item in items:
        keyword = normalize_phrase(item.keyword)

        if not is_valid_keyword(keyword, settings, stopwords):
            continue

        frequency = item.frequency or phrase_frequency(text, keyword)
        if frequency < settings.minimum_frequency:
            continue

        filtered.append(
            KeywordItem(
                keyword=keyword,
                score=float(item.score),
                rank=item.rank,
                method=item.method,
                frequency=frequency,
                metadata=dict(item.metadata),
            )
        )

    filtered.sort(key=lambda item: item.score, reverse=True)

    if settings.remove_duplicates:
        filtered = remove_duplicate_keywords(
            filtered,
            threshold=settings.deduplication_threshold,
        )

    if settings.normalize_scores:
        filtered = normalize_keyword_scores(filtered)

    filtered = filtered[: settings.top_n]

    for rank, item in enumerate(filtered, start=1):
        item.rank = rank
        item.score = round(float(item.score), 6)

    return filtered


def extract_keywords_result(
    text: str,
    settings: Optional[KeywordExtractionSettings] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> KeywordExtractionResult:
    runtime = settings or KeywordExtractionSettings()
    runtime.validate()

    value = clean_text(text)

    if not value:
        raise ValueError("Input text cannot be empty.")

    if len(value.split()) < 5:
        raise ValueError(
            "Input text is too short for reliable keyword extraction. "
            "Provide at least 5 words."
        )

    emit_progress(progress_callback, 0.02, "Preparing research text...")

    selected_method = normalize_method(runtime.method)
    metadata: dict[str, Any] = {
        "dependency_status": get_dependency_status(),
        "requested_method": selected_method.value,
    }

    if selected_method == KeywordMethod.AUTO:
        selected_method = choose_automatic_method()
        metadata["automatically_selected_method"] = selected_method.value

    emit_progress(
        progress_callback,
        0.10,
        f"Extracting keywords with {selected_method.value.upper()}...",
    )

    if selected_method == KeywordMethod.KEYBERT:
        raw_items = extract_with_keybert(value, runtime)
    elif selected_method == KeywordMethod.YAKE:
        raw_items = extract_with_yake(value, runtime)
    elif selected_method == KeywordMethod.RAKE:
        raw_items = extract_with_rake(value, runtime)
    elif selected_method == KeywordMethod.TFIDF:
        raw_items = extract_with_tfidf(value, runtime)
    elif selected_method == KeywordMethod.ENSEMBLE:
        raw_items, ensemble_metadata = extract_with_ensemble(
            value,
            runtime,
            progress_callback,
        )
        metadata["ensemble"] = ensemble_metadata
    else:
        raise ValueError(f"Unsupported extraction method: {selected_method}")

    emit_progress(progress_callback, 0.72, "Filtering and ranking keywords...")

    final_items = finalize_keyword_items(raw_items, value, runtime)

    if not final_items:
        raise RuntimeError(
            "No valid keywords were found. Try another method or reduce filtering."
        )

    topics: list[TopicItem] = []

    if runtime.include_topics:
        emit_progress(progress_callback, 0.88, "Grouping keywords into topics...")
        topics = extract_topics_from_keywords(
            final_items,
            topic_count=runtime.topic_count,
            terms_per_topic=runtime.topic_terms,
        )

    emit_progress(progress_callback, 1.0, "Keyword extraction completed.")

    return KeywordExtractionResult(
        keywords=final_items,
        topics=topics,
        method=selected_method.value,
        text_word_count=len(value.split()),
        text_character_count=len(value),
        language=runtime.language,
        metadata=metadata,
    )


def extract_keywords(
    text: str,
    method: KeywordMethod | str = KeywordMethod.AUTO,
    top_n: int = 15,
    min_ngram: int = 1,
    max_ngram: int = 3,
    progress_callback: Optional[ProgressCallback] = None,
    return_result: bool = False,
    **options: Any,
) -> list[str] | list[dict[str, Any]] | KeywordExtractionResult:
    """
    Convenient keyword extraction wrapper.

    By default, returns a list of keyword strings.
    Set include_scores=True to receive dictionaries.
    Set return_result=True to receive KeywordExtractionResult.
    """

    include_scores = bool(options.pop("include_scores", False))

    settings = KeywordExtractionSettings(
        method=method,
        top_n=top_n,
        min_ngram=min_ngram,
        max_ngram=max_ngram,
        include_scores=include_scores,
        **options,
    )

    result = extract_keywords_result(
        text,
        settings=settings,
        progress_callback=progress_callback,
    )

    if return_result:
        return result

    if include_scores:
        return [item.to_dict() for item in result.keywords]

    return [item.keyword for item in result.keywords]


def extract_research_terms(
    text: str,
    top_n: int = 20,
    method: KeywordMethod | str = KeywordMethod.ENSEMBLE,
    **options: Any,
) -> list[dict[str, Any]]:
    """
    Extract ranked research terms with scores and frequencies.
    """

    options["include_scores"] = True

    result = extract_keywords(
        text,
        method=method,
        top_n=top_n,
        min_ngram=1,
        max_ngram=3,
        **options,
    )

    return list(result)  # type: ignore[arg-type]


def extract_topics(
    text: str,
    method: KeywordMethod | str = KeywordMethod.AUTO,
    top_n: int = 25,
    topic_count: int = 5,
    terms_per_topic: int = 5,
    **options: Any,
) -> list[dict[str, Any]]:
    """
    Extract topic groups directly from research text.
    """

    settings = KeywordExtractionSettings(
        method=method,
        top_n=top_n,
        topic_count=topic_count,
        topic_terms=terms_per_topic,
        include_topics=True,
        **options,
    )

    result = extract_keywords_result(text, settings=settings)
    return [topic.to_dict() for topic in result.topics]


# =========================================================
# Export helpers
# =========================================================

def result_to_json(
    result: KeywordExtractionResult,
    indent: int = 2,
) -> str:
    return json.dumps(
        result.to_dict(),
        ensure_ascii=False,
        indent=indent,
    )


def result_to_csv(result: KeywordExtractionResult) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=[
            "rank",
            "keyword",
            "score",
            "frequency",
            "method",
        ],
    )
    writer.writeheader()

    for item in result.keywords:
        writer.writerow(
            {
                "rank": item.rank,
                "keyword": item.keyword,
                "score": item.score,
                "frequency": item.frequency,
                "method": item.method,
            }
        )

    return buffer.getvalue()


def save_result_json(
    result: KeywordExtractionResult,
    path: str | Path,
) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result_to_json(result), encoding="utf-8")
    return output_path


def save_result_csv(
    result: KeywordExtractionResult,
    path: str | Path,
) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result_to_csv(result), encoding="utf-8")
    return output_path


def create_download_data(
    result: KeywordExtractionResult,
    file_format: str = "json",
) -> tuple[bytes, str, str]:
    """
    Return bytes, filename, and MIME type for Streamlit download buttons.
    """

    normalized_format = file_format.lower().strip()

    if normalized_format == "json":
        return (
            result_to_json(result).encode("utf-8"),
            "keywords.json",
            "application/json",
        )

    if normalized_format == "csv":
        return (
            result_to_csv(result).encode("utf-8"),
            "keywords.csv",
            "text/csv",
        )

    raise ValueError("file_format must be either 'json' or 'csv'.")


# =========================================================
# Module information
# =========================================================

def get_keyword_extractor_status() -> dict[str, Any]:
    return {
        "available_methods": get_available_methods(),
        "dependency_status": get_dependency_status(),
        "keybert_cache": load_keybert_model.cache_info()._asdict(),
    }


__all__ = [
    "KeywordExtractionResult",
    "KeywordExtractionSettings",
    "KeywordItem",
    "KeywordMethod",
    "TopicItem",
    "choose_automatic_method",
    "clean_text",
    "clear_model_cache",
    "create_download_data",
    "create_streamlit_progress_callback",
    "extract_keywords",
    "extract_keywords_result",
    "extract_research_terms",
    "extract_topics",
    "get_available_methods",
    "get_dependency_status",
    "get_keyword_extractor_status",
    "result_to_csv",
    "result_to_json",
    "save_result_csv",
    "save_result_json",
]


if __name__ == "__main__":
    sample_text = """
    Artificial intelligence and machine learning are increasingly used in
    scientific research. Transformer models support semantic search,
    document summarization, question answering, information retrieval,
    keyword extraction, and literature review generation. Researchers use
    sentence embeddings and vector databases to retrieve relevant passages
    from large research collections. Retrieval-augmented generation improves
    factual grounding by generating answers from retrieved source documents.
    """

    sample_settings = KeywordExtractionSettings(
        method=KeywordMethod.AUTO,
        top_n=10,
        include_topics=True,
    )

    sample_result = extract_keywords_result(
        sample_text,
        settings=sample_settings,
    )

    print(result_to_json(sample_result))
