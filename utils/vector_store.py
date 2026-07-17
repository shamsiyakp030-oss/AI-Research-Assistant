"""
utils/vector_store.py

FAISS vector-store utilities for the Professional AI Research Assistant.

Includes:
- SentenceTransformer model loading
- Text embedding
- FAISS index creation
- Persistent index, chunks, and metadata
- Batch and incremental indexing
- Duplicate prevention
- Semantic search
- Document removal and index rebuilding

Install:
    pip install faiss-cpu sentence-transformers numpy
"""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Iterable, Sequence

import numpy as np

try:
    import faiss
except ImportError as exc:
    raise ImportError(
        "FAISS is not installed. Run: pip install faiss-cpu"
    ) from exc

try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    raise ImportError(
        "sentence-transformers is not installed. "
        "Run: pip install sentence-transformers"
    ) from exc


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

VECTOR_DIR = Path("vector_store")
INDEX_PATH = VECTOR_DIR / "faiss.index"
CHUNKS_PATH = VECTOR_DIR / "chunks.pkl"
METADATA_PATH = VECTOR_DIR / "metadata.pkl"
CONFIG_PATH = VECTOR_DIR / "config.json"

VECTOR_DIR.mkdir(parents=True, exist_ok=True)

_MODEL_CACHE: dict[str, SentenceTransformer] = {}
_MODEL_LOCK = Lock()


# ---------------------------------------------------------------------
# Model and embeddings
# ---------------------------------------------------------------------

def get_embedding_model(
    model_name: str = DEFAULT_MODEL_NAME,
) -> SentenceTransformer:
    """Load and cache a SentenceTransformer model."""

    with _MODEL_LOCK:
        if model_name not in _MODEL_CACHE:
            _MODEL_CACHE[model_name] = SentenceTransformer(model_name)

        return _MODEL_CACHE[model_name]


def create_embeddings(
    texts: Sequence[str],
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 32,
    show_progress_bar: bool = False,
) -> np.ndarray:
    """
    Convert text into normalized float32 embeddings.

    Normalized vectors allow FAISS IndexFlatIP to behave like
    cosine-similarity search.
    """

    cleaned = [str(text).strip() for text in texts if str(text).strip()]

    if not cleaned:
        return np.empty((0, 0), dtype=np.float32)

    model = get_embedding_model(model_name)

    embeddings = model.encode(
        cleaned,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return np.asarray(embeddings, dtype=np.float32)


def embed_query(
    query: str,
    model_name: str = DEFAULT_MODEL_NAME,
) -> np.ndarray:
    """Embed one search query."""

    query = str(query).strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    embedding = create_embeddings([query], model_name=model_name)

    if embedding.size == 0:
        raise ValueError("Unable to create query embedding.")

    return embedding


# ---------------------------------------------------------------------
# FAISS index management
# ---------------------------------------------------------------------

def create_index(dimension: int) -> faiss.Index:
    """Create a cosine-similarity compatible FAISS index."""

    if dimension <= 0:
        raise ValueError("Embedding dimension must be greater than zero.")

    return faiss.IndexFlatIP(dimension)


def save_index(
    index: faiss.Index,
    path: str | Path = INDEX_PATH,
) -> None:
    """Save a FAISS index."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(target))


def load_index(
    path: str | Path = INDEX_PATH,
) -> faiss.Index | None:
    """Load a saved FAISS index or return None."""

    target = Path(path)

    if not target.exists():
        return None

    return faiss.read_index(str(target))


# ---------------------------------------------------------------------
# Chunk and metadata persistence
# ---------------------------------------------------------------------

def save_chunks(
    chunks: Sequence[str],
    path: str | Path = CHUNKS_PATH,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with target.open("wb") as file:
        pickle.dump(list(chunks), file)


def load_chunks(
    path: str | Path = CHUNKS_PATH,
) -> list[str]:
    target = Path(path)

    if not target.exists():
        return []

    with target.open("rb") as file:
        data = pickle.load(file)

    return list(data) if isinstance(data, (list, tuple)) else []


def save_metadata(
    metadata: Sequence[dict[str, Any]],
    path: str | Path = METADATA_PATH,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with target.open("wb") as file:
        pickle.dump(list(metadata), file)


def load_metadata(
    path: str | Path = METADATA_PATH,
) -> list[dict[str, Any]]:
    target = Path(path)

    if not target.exists():
        return []

    with target.open("rb") as file:
        data = pickle.load(file)

    if not isinstance(data, (list, tuple)):
        return []

    return [
        dict(item) if isinstance(item, dict) else {"value": item}
        for item in data
    ]


def save_configuration(
    model_name: str,
    dimension: int,
    path: str | Path = CONFIG_PATH,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    target.write_text(
        json.dumps(
            {
                "model_name": model_name,
                "dimension": dimension,
            },
            indent=4,
        ),
        encoding="utf-8",
    )


def load_configuration(
    path: str | Path = CONFIG_PATH,
) -> dict[str, Any]:
    target = Path(path)

    if not target.exists():
        return {}

    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


# ---------------------------------------------------------------------
# Validation and helpers
# ---------------------------------------------------------------------

def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_metadata(
    item: dict[str, Any] | None,
    chunk: str,
    position: int,
) -> dict[str, Any]:
    output = dict(item or {})
    output.setdefault("chunk_id", position)
    output.setdefault("source", "Unknown")
    output.setdefault("document_id", output.get("source", "Unknown"))
    output["text_hash"] = _text_hash(chunk)
    return output


def validate_store(
    index: faiss.Index | None,
    chunks: Sequence[str],
    metadata: Sequence[dict[str, Any]],
) -> None:
    """Prevent index/chunk/metadata alignment errors."""

    index_size = int(index.ntotal) if index is not None else 0

    if index_size != len(chunks) or len(chunks) != len(metadata):
        raise ValueError(
            "Vector-store alignment error: "
            f"index={index_size}, chunks={len(chunks)}, "
            f"metadata={len(metadata)}. Rebuild the vector store."
        )


def store_exists() -> bool:
    return INDEX_PATH.exists() and CHUNKS_PATH.exists() and METADATA_PATH.exists()


def get_store_statistics() -> dict[str, Any]:
    index = load_index()
    chunks = load_chunks()
    metadata = load_metadata()

    return {
        "index_exists": index is not None,
        "vectors": int(index.ntotal) if index is not None else 0,
        "chunks": len(chunks),
        "metadata_records": len(metadata),
        "model_name": load_configuration().get(
            "model_name",
            DEFAULT_MODEL_NAME,
        ),
    }


# ---------------------------------------------------------------------
# Build and update vector store
# ---------------------------------------------------------------------

def build_vector_store(
    chunks: Sequence[str],
    metadata: Sequence[dict[str, Any]] | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 32,
    show_progress_bar: bool = False,
    progress_callback: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """
    Create a new persistent FAISS vector store.

    The metadata list must either be omitted or contain one record
    for every supplied chunk.
    """

    clean_chunks = [str(chunk).strip() for chunk in chunks if str(chunk).strip()]

    if not clean_chunks:
        raise ValueError("No valid chunks were supplied.")

    if metadata is not None and len(metadata) != len(chunks):
        raise ValueError(
            "Metadata length must match the original chunks length."
        )

    if progress_callback:
        progress_callback(0.10, "Preparing document chunks")

    if metadata is None:
        clean_metadata = [
            _normalize_metadata(None, chunk, index)
            for index, chunk in enumerate(clean_chunks)
        ]
    else:
        clean_metadata = []
        clean_index = 0

        for original_index, chunk in enumerate(chunks):
            text = str(chunk).strip()

            if not text:
                continue

            clean_metadata.append(
                _normalize_metadata(
                    metadata[original_index],
                    text,
                    clean_index,
                )
            )
            clean_index += 1

    if progress_callback:
        progress_callback(0.25, "Creating embeddings")

    embeddings = create_embeddings(
        clean_chunks,
        model_name=model_name,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
    )

    if embeddings.size == 0:
        raise RuntimeError("No embeddings were created.")

    dimension = int(embeddings.shape[1])

    if progress_callback:
        progress_callback(0.65, "Creating FAISS index")

    index = create_index(dimension)
    index.add(embeddings)

    validate_store(index, clean_chunks, clean_metadata)

    if progress_callback:
        progress_callback(0.85, "Saving vector store")

    save_index(index)
    save_chunks(clean_chunks)
    save_metadata(clean_metadata)
    save_configuration(model_name, dimension)

    if progress_callback:
        progress_callback(1.0, "Vector store completed")

    return {
        "success": True,
        "vectors_added": int(index.ntotal),
        "dimension": dimension,
        "model_name": model_name,
    }


def add_to_vector_store(
    chunks: Sequence[str],
    metadata: Sequence[dict[str, Any]] | None = None,
    model_name: str | None = None,
    batch_size: int = 32,
    prevent_duplicates: bool = True,
) -> dict[str, Any]:
    """Add new chunks without rebuilding the entire index."""

    new_chunks = [str(chunk).strip() for chunk in chunks if str(chunk).strip()]

    if not new_chunks:
        return {"success": True, "vectors_added": 0, "duplicates_skipped": 0}

    if metadata is not None and len(metadata) != len(chunks):
        raise ValueError("Metadata length must match chunks length.")

    if not store_exists():
        return build_vector_store(
            chunks=chunks,
            metadata=metadata,
            model_name=model_name or DEFAULT_MODEL_NAME,
            batch_size=batch_size,
        )

    index = load_index()
    stored_chunks = load_chunks()
    stored_metadata = load_metadata()
    validate_store(index, stored_chunks, stored_metadata)

    config = load_configuration()
    selected_model = model_name or config.get(
        "model_name",
        DEFAULT_MODEL_NAME,
    )

    existing_hashes = {
        item.get("text_hash", _text_hash(text))
        for text, item in zip(stored_chunks, stored_metadata)
    }

    accepted_chunks: list[str] = []
    accepted_metadata: list[dict[str, Any]] = []
    duplicates_skipped = 0

    for original_index, raw_chunk in enumerate(chunks):
        chunk = str(raw_chunk).strip()

        if not chunk:
            continue

        chunk_hash = _text_hash(chunk)

        if prevent_duplicates and chunk_hash in existing_hashes:
            duplicates_skipped += 1
            continue

        supplied = metadata[original_index] if metadata is not None else None
        record = _normalize_metadata(
            supplied,
            chunk,
            len(stored_chunks) + len(accepted_chunks),
        )

        accepted_chunks.append(chunk)
        accepted_metadata.append(record)
        existing_hashes.add(chunk_hash)

    if not accepted_chunks:
        return {
            "success": True,
            "vectors_added": 0,
            "duplicates_skipped": duplicates_skipped,
        }

    embeddings = create_embeddings(
        accepted_chunks,
        model_name=selected_model,
        batch_size=batch_size,
    )

    if embeddings.shape[1] != index.d:
        raise ValueError(
            "Embedding dimension does not match the existing index. "
            "Use the same model or rebuild the vector store."
        )

    index.add(embeddings)

    stored_chunks.extend(accepted_chunks)
    stored_metadata.extend(accepted_metadata)

    validate_store(index, stored_chunks, stored_metadata)

    save_index(index)
    save_chunks(stored_chunks)
    save_metadata(stored_metadata)

    return {
        "success": True,
        "vectors_added": len(accepted_chunks),
        "duplicates_skipped": duplicates_skipped,
        "total_vectors": int(index.ntotal),
    }


# ---------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------

def search_documents(
    query: str | np.ndarray,
    top_k: int = 5,
    model_name: str | None = None,
    filters: dict[str, Any] | None = None,
    minimum_score: float | None = None,
) -> list[dict[str, Any]]:
    """
    Search indexed chunks.

    Returns:
        [
            {
                "text": "...",
                "score": 0.82,
                "index": 4,
                "metadata": {...}
            }
        ]
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    index = load_index()
    chunks = load_chunks()
    metadata = load_metadata()

    if index is None or index.ntotal == 0:
        return []

    validate_store(index, chunks, metadata)

    selected_model = model_name or load_configuration().get(
        "model_name",
        DEFAULT_MODEL_NAME,
    )

    if isinstance(query, np.ndarray):
        query_embedding = np.asarray(query, dtype=np.float32)

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        faiss.normalize_L2(query_embedding)
    else:
        query_embedding = embed_query(
            str(query),
            model_name=selected_model,
        )

    if query_embedding.shape[1] != index.d:
        raise ValueError(
            "Query embedding dimension does not match the FAISS index."
        )

    candidate_count = int(index.ntotal)

    if filters:
        candidate_count = min(
            int(index.ntotal),
            max(top_k * 10, top_k),
        )
    else:
        candidate_count = min(int(index.ntotal), top_k)

    scores, indices = index.search(query_embedding, candidate_count)

    results: list[dict[str, Any]] = []

    for score, position in zip(scores[0], indices[0]):
        position = int(position)

        if position < 0 or position >= len(chunks):
            continue

        record = metadata[position]

        if filters and any(
            record.get(key) != expected
            for key, expected in filters.items()
        ):
            continue

        numeric_score = float(score)

        if minimum_score is not None and numeric_score < minimum_score:
            continue

        results.append(
            {
                "text": chunks[position],
                "score": numeric_score,
                "index": position,
                "metadata": record,
            }
        )

        if len(results) >= top_k:
            break

    return results


# ---------------------------------------------------------------------
# Remove and rebuild
# ---------------------------------------------------------------------

def remove_document(
    document_id: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """
    Remove all chunks belonging to one document and rebuild the index.

    Provide either document_id or source.
    """

    if not document_id and not source:
        raise ValueError("Provide document_id or source.")

    index = load_index()
    chunks = load_chunks()
    metadata = load_metadata()

    if index is None:
        return {"success": True, "removed": 0}

    validate_store(index, chunks, metadata)

    retained_chunks: list[str] = []
    retained_metadata: list[dict[str, Any]] = []
    removed = 0

    for chunk, item in zip(chunks, metadata):
        matches_document = (
            document_id is not None
            and str(item.get("document_id")) == str(document_id)
        )
        matches_source = (
            source is not None
            and str(item.get("source")) == str(source)
        )

        if matches_document or matches_source:
            removed += 1
        else:
            retained_chunks.append(chunk)
            retained_metadata.append(item)

    if removed == 0:
        return {"success": True, "removed": 0}

    if not retained_chunks:
        clear_vector_store()
        return {"success": True, "removed": removed, "remaining": 0}

    config = load_configuration()

    result = build_vector_store(
        chunks=retained_chunks,
        metadata=retained_metadata,
        model_name=config.get("model_name", DEFAULT_MODEL_NAME),
    )

    return {
        "success": True,
        "removed": removed,
        "remaining": result["vectors_added"],
    }


def rebuild_vector_store(
    model_name: str | None = None,
) -> dict[str, Any]:
    """Rebuild the FAISS index from persisted chunks and metadata."""

    chunks = load_chunks()
    metadata = load_metadata()

    if not chunks:
        raise ValueError("No persisted chunks are available to rebuild.")

    selected_model = model_name or load_configuration().get(
        "model_name",
        DEFAULT_MODEL_NAME,
    )

    return build_vector_store(
        chunks=chunks,
        metadata=metadata,
        model_name=selected_model,
    )


def clear_vector_store() -> None:
    """Delete all persisted vector-store files."""

    for path in (
        INDEX_PATH,
        CHUNKS_PATH,
        METADATA_PATH,
        CONFIG_PATH,
    ):
        if path.exists():
            path.unlink()


# ---------------------------------------------------------------------
# Example
# ---------------------------------------------------------------------

if __name__ == "__main__":
    sample_chunks = [
        "Machine learning allows computers to learn patterns from data.",
        "FAISS provides efficient similarity search over dense vectors.",
        "Retrieval-Augmented Generation combines retrieval with language models.",
    ]

    sample_metadata = [
        {"source": "sample.pdf", "document_id": "sample", "page": 1},
        {"source": "sample.pdf", "document_id": "sample", "page": 2},
        {"source": "sample.pdf", "document_id": "sample", "page": 3},
    ]

    build_vector_store(sample_chunks, sample_metadata)

    for result in search_documents("What is FAISS?", top_k=2):
        print(result)
