"""
utils/rag.py

Simple and professional Retrieval-Augmented Generation utilities for the
Professional AI Research Assistant.

Main features:
- Retrieves relevant chunks from utils.vector_store
- Builds a clean context prompt
- Generates document-grounded answers with FLAN-T5
- Returns sources, similarity scores, and confidence
- Supports extractive fallback when the model is unavailable
- Optional general-knowledge fallback
- Lazy model loading and caching

Recommended installation:
    pip install transformers torch sentencepiece

The vector store also requires:
    pip install faiss-cpu sentence-transformers numpy
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Callable, Iterable, Sequence

try:
    from utils.vector_store import search_documents
except ImportError:
    # Allows testing when this file is temporarily outside the utils folder.
    from vector_store import search_documents


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

LOGGER = logging.getLogger(__name__)

if not LOGGER.handlers:
    LOGGER.addHandler(logging.NullHandler())


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DEFAULT_GENERATION_MODEL = "google/flan-t5-base"

_MODEL_CACHE: dict[str, Any] = {}
_MODEL_LOCK = Lock()


# ---------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------

@dataclass(slots=True)
class RetrievedChunk:
    """One retrieved document chunk."""

    text: str
    score: float
    index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        """Return the best available source label."""

        return str(
            self.metadata.get("source")
            or self.metadata.get("filename")
            or self.metadata.get("file_name")
            or self.metadata.get("title")
            or "Unknown source"
        )

    @property
    def page(self) -> str | None:
        """Return the page number when available."""

        value = (
            self.metadata.get("page")
            or self.metadata.get("page_number")
            or self.metadata.get("page_no")
        )

        return str(value) if value is not None else None


@dataclass(slots=True)
class RAGResponse:
    """Structured RAG response."""

    answer: str
    question: str
    sources: list[dict[str, Any]]
    confidence: float
    confidence_label: str
    retrieved_chunks: list[dict[str, Any]]
    context: str
    model_name: str
    used_document_context: bool
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert the response into a normal dictionary."""

        return {
            "answer": self.answer,
            "question": self.question,
            "sources": self.sources,
            "confidence": self.confidence,
            "confidence_label": self.confidence_label,
            "retrieved_chunks": self.retrieved_chunks,
            "context": self.context,
            "model_name": self.model_name,
            "used_document_context": self.used_document_context,
            "message": self.message,
        }


# ---------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------

def get_generation_pipeline(
    model_name: str = DEFAULT_GENERATION_MODEL,
    device: int | None = None,
) -> Any:
    """
    Load and cache a Hugging Face text2text-generation pipeline.

    device:
        -1 = CPU
         0 = first GPU

    When device is None, GPU is selected automatically when PyTorch CUDA
    is available; otherwise CPU is used.
    """

    cache_key = f"{model_name}:{device}"

    with _MODEL_LOCK:
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise ImportError(
                "RAG answer generation requires transformers, torch, and "
                "sentencepiece. Install them with: "
                "pip install transformers torch sentencepiece"
            ) from exc

        selected_device = device

        if selected_device is None:
            selected_device = 0 if torch.cuda.is_available() else -1

        LOGGER.info(
            "Loading generation model '%s' on device %s",
            model_name,
            selected_device,
        )

        generator = pipeline(
            task="text2text-generation",
            model=model_name,
            tokenizer=model_name,
            device=selected_device,
        )

        _MODEL_CACHE[cache_key] = generator
        return generator


def clear_model_cache() -> None:
    """Remove cached generation models from memory."""

    _MODEL_CACHE.clear()


# ---------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------

def retrieve_documents(
    question: str,
    top_k: int = 5,
    minimum_score: float | None = None,
    filters: dict[str, Any] | None = None,
) -> list[RetrievedChunk]:
    """Retrieve relevant chunks from the FAISS vector store."""

    clean_question = str(question).strip()

    if not clean_question:
        raise ValueError("Question cannot be empty.")

    raw_results = search_documents(
        query=clean_question,
        top_k=top_k,
        minimum_score=minimum_score,
        filters=filters,
    )

    retrieved: list[RetrievedChunk] = []

    for item in raw_results:
        text = str(item.get("text", "")).strip()

        if not text:
            continue

        retrieved.append(
            RetrievedChunk(
                text=text,
                score=float(item.get("score", 0.0)),
                index=int(item.get("index", -1)),
                metadata=dict(item.get("metadata") or {}),
            )
        )

    return retrieved


# ---------------------------------------------------------------------
# Context preparation
# ---------------------------------------------------------------------

def _clean_text(text: str) -> str:
    """Normalize whitespace without changing the meaning."""

    return re.sub(r"\s+", " ", str(text)).strip()


def build_context(
    chunks: Sequence[RetrievedChunk],
    max_characters: int = 12000,
    include_source_labels: bool = True,
) -> str:
    """
    Combine retrieved chunks into one controlled context string.

    The context is capped to avoid passing extremely large text into the
    generation model.
    """

    if max_characters <= 0:
        raise ValueError("max_characters must be greater than zero.")

    sections: list[str] = []
    current_length = 0

    for number, chunk in enumerate(chunks, start=1):
        text = _clean_text(chunk.text)

        if not text:
            continue

        if include_source_labels:
            label = f"Source {number}: {chunk.source}"

            if chunk.page:
                label += f", page {chunk.page}"

            section = f"[{label}]\n{text}"
        else:
            section = text

        remaining = max_characters - current_length

        if remaining <= 0:
            break

        if len(section) > remaining:
            section = section[:remaining].rstrip()

        sections.append(section)
        current_length += len(section) + 2

    return "\n\n".join(sections).strip()


def build_prompt(
    question: str,
    context: str,
    answer_style: str = "clear and concise",
) -> str:
    """Create a document-grounded generation prompt."""

    return (
        "You are a professional AI research assistant.\n"
        "Answer the question using only the supplied research context.\n"
        "Do not invent facts and do not use outside information.\n"
        "If the context does not contain enough information, say: "
        "\"The uploaded documents do not provide enough information "
        "to answer this question.\"\n"
        f"Write a {answer_style} answer.\n\n"
        f"Research context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


# ---------------------------------------------------------------------
# Answer generation
# ---------------------------------------------------------------------

def generate_answer(
    prompt: str,
    model_name: str = DEFAULT_GENERATION_MODEL,
    max_new_tokens: int = 300,
    min_new_tokens: int = 20,
    temperature: float = 0.0,
    do_sample: bool = False,
    device: int | None = None,
) -> str:
    """Generate an answer from a prepared prompt."""

    if not str(prompt).strip():
        raise ValueError("Prompt cannot be empty.")

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be greater than zero.")

    generator = get_generation_pipeline(
        model_name=model_name,
        device=device,
    )

    generation_options: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": max(0, min_new_tokens),
        "do_sample": do_sample,
        "truncation": True,
    }

    if do_sample:
        generation_options["temperature"] = max(0.01, temperature)

    output = generator(prompt, **generation_options)

    if not output:
        return ""

    answer = str(output[0].get("generated_text", "")).strip()
    return answer


def extractive_fallback(
    question: str,
    chunks: Sequence[RetrievedChunk],
    max_sentences: int = 4,
) -> str:
    """
    Build a lightweight answer when the generation model is unavailable.

    This fallback selects sentences that share important words with the
    question. It is intentionally simple and document-grounded.
    """

    if not chunks:
        return "No relevant information was found in the uploaded documents."

    question_words = {
        word
        for word in re.findall(r"[A-Za-z0-9]+", question.lower())
        if len(word) > 2
    }

    candidates: list[tuple[int, float, str]] = []

    for chunk_order, chunk in enumerate(chunks):
        sentences = re.split(r"(?<=[.!?])\s+", _clean_text(chunk.text))

        for sentence in sentences:
            clean_sentence = sentence.strip()

            if len(clean_sentence) < 25:
                continue

            sentence_words = set(
                re.findall(r"[A-Za-z0-9]+", clean_sentence.lower())
            )

            overlap = len(question_words.intersection(sentence_words))
            rank_score = overlap + max(chunk.score, 0.0)

            candidates.append((overlap, rank_score, clean_sentence))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

    selected: list[str] = []
    seen: set[str] = set()

    for _, _, sentence in candidates:
        key = sentence.lower()

        if key in seen:
            continue

        selected.append(sentence)
        seen.add(key)

        if len(selected) >= max_sentences:
            break

    if not selected:
        return _clean_text(chunks[0].text)

    return " ".join(selected)


# ---------------------------------------------------------------------
# Confidence and sources
# ---------------------------------------------------------------------

def calculate_confidence(
    chunks: Sequence[RetrievedChunk],
) -> tuple[float, str]:
    """
    Calculate a simple retrieval confidence score from FAISS similarity.

    This is an application heuristic, not a calibrated probability.
    """

    if not chunks:
        return 0.0, "No confidence"

    scores = [max(-1.0, min(1.0, float(chunk.score))) for chunk in chunks]

    # Convert possible cosine range [-1, 1] to [0, 1].
    normalized = [(score + 1.0) / 2.0 for score in scores]

    best_score = max(normalized)
    average_score = sum(normalized) / len(normalized)

    confidence = (0.65 * best_score) + (0.35 * average_score)
    confidence = round(max(0.0, min(1.0, confidence)), 4)

    if confidence >= 0.80:
        label = "High"
    elif confidence >= 0.60:
        label = "Medium"
    elif confidence >= 0.40:
        label = "Low"
    else:
        label = "Very low"

    return confidence, label


def prepare_sources(
    chunks: Sequence[RetrievedChunk],
) -> list[dict[str, Any]]:
    """Create a deduplicated source list for the UI."""

    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, str | None]] = set()

    for chunk in chunks:
        key = (chunk.source, chunk.page)

        if key in seen:
            continue

        sources.append(
            {
                "source": chunk.source,
                "page": chunk.page,
                "score": round(float(chunk.score), 4),
                "document_id": chunk.metadata.get("document_id"),
                "metadata": chunk.metadata,
            }
        )
        seen.add(key)

    return sources


# ---------------------------------------------------------------------
# Main RAG function
# ---------------------------------------------------------------------

def ask_rag(
    question: str,
    top_k: int = 5,
    model_name: str = DEFAULT_GENERATION_MODEL,
    minimum_score: float | None = None,
    filters: dict[str, Any] | None = None,
    max_context_characters: int = 12000,
    max_new_tokens: int = 300,
    answer_style: str = "clear and concise",
    allow_general_fallback: bool = False,
    use_extractive_fallback: bool = True,
    device: int | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """
    Answer a question using retrieved document context.

    Parameters:
        question:
            User question.
        top_k:
            Number of vector-search results.
        minimum_score:
            Optional similarity threshold.
        filters:
            Optional exact metadata filters.
        allow_general_fallback:
            When True and no documents are found, the generation model may
            answer without document context. Keep False for strict RAG.
        use_extractive_fallback:
            Use a document-grounded extractive answer if the model fails.
        progress_callback:
            Optional function receiving progress value and status text.

    Returns:
        A dictionary containing answer, sources, confidence, context,
        retrieved chunks, and model information.
    """

    clean_question = str(question).strip()

    if not clean_question:
        raise ValueError("Question cannot be empty.")

    if progress_callback:
        progress_callback(0.10, "Searching uploaded documents")

    chunks = retrieve_documents(
        question=clean_question,
        top_k=top_k,
        minimum_score=minimum_score,
        filters=filters,
    )

    if progress_callback:
        progress_callback(0.35, "Preparing research context")

    context = build_context(
        chunks,
        max_characters=max_context_characters,
    )

    confidence, confidence_label = calculate_confidence(chunks)
    sources = prepare_sources(chunks)

    if not chunks or not context:
        if not allow_general_fallback:
            response = RAGResponse(
                answer=(
                    "No relevant information was found in the uploaded "
                    "documents. Please upload a suitable document or ask a "
                    "question related to the indexed content."
                ),
                question=clean_question,
                sources=[],
                confidence=0.0,
                confidence_label="No confidence",
                retrieved_chunks=[],
                context="",
                model_name=model_name,
                used_document_context=False,
                message="No relevant document context was available.",
            )

            if progress_callback:
                progress_callback(1.0, "Completed")

            return response.to_dict()

        prompt = (
            "You are a professional AI research assistant. "
            "Answer the following question clearly. State that the response "
            "is based on general knowledge rather than uploaded documents.\n\n"
            f"Question: {clean_question}\n\nAnswer:"
        )

        if progress_callback:
            progress_callback(0.65, "Generating general answer")

        try:
            answer = generate_answer(
                prompt=prompt,
                model_name=model_name,
                max_new_tokens=max_new_tokens,
                device=device,
            )
        except Exception as exc:
            LOGGER.exception("General fallback generation failed: %s", exc)
            answer = (
                "I could not generate a general answer because the language "
                "model is unavailable."
            )

        response = RAGResponse(
            answer=answer,
            question=clean_question,
            sources=[],
            confidence=0.0,
            confidence_label="No document confidence",
            retrieved_chunks=[],
            context="",
            model_name=model_name,
            used_document_context=False,
            message="General-knowledge fallback was used.",
        )

        if progress_callback:
            progress_callback(1.0, "Completed")

        return response.to_dict()

    prompt = build_prompt(
        question=clean_question,
        context=context,
        answer_style=answer_style,
    )

    if progress_callback:
        progress_callback(0.65, "Generating document-based answer")

    message = ""

    try:
        answer = generate_answer(
            prompt=prompt,
            model_name=model_name,
            max_new_tokens=max_new_tokens,
            device=device,
        )

        if not answer:
            raise RuntimeError("The generation model returned an empty answer.")

    except Exception as exc:
        LOGGER.exception("Answer generation failed: %s", exc)

        if not use_extractive_fallback:
            raise

        answer = extractive_fallback(
            question=clean_question,
            chunks=chunks,
        )
        message = (
            "The language model was unavailable, so a document-grounded "
            "extractive fallback was used."
        )

    retrieved_chunks = [
        {
            "text": chunk.text,
            "score": round(chunk.score, 4),
            "index": chunk.index,
            "metadata": chunk.metadata,
        }
        for chunk in chunks
    ]

    response = RAGResponse(
        answer=answer,
        question=clean_question,
        sources=sources,
        confidence=confidence,
        confidence_label=confidence_label,
        retrieved_chunks=retrieved_chunks,
        context=context,
        model_name=model_name,
        used_document_context=True,
        message=message,
    )

    if progress_callback:
        progress_callback(1.0, "Answer completed")

    return response.to_dict()


# ---------------------------------------------------------------------
# Compatibility helpers
# ---------------------------------------------------------------------

def answer_question(
    question: str,
    top_k: int = 5,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compatibility alias for ask_rag()."""

    return ask_rag(question=question, top_k=top_k, **kwargs)


def get_answer_text(
    question: str,
    top_k: int = 5,
    **kwargs: Any,
) -> str:
    """Return only the answer string."""

    return str(
        ask_rag(
            question=question,
            top_k=top_k,
            **kwargs,
        )["answer"]
    )


# ---------------------------------------------------------------------
# Example
# ---------------------------------------------------------------------

if __name__ == "__main__":
    test_question = "What is the main objective of the research?"

    result = ask_rag(
        question=test_question,
        top_k=3,
        use_extractive_fallback=True,
    )

    print("\nANSWER\n")
    print(result["answer"])

    print("\nSOURCES\n")
    for source in result["sources"]:
        print(source)
