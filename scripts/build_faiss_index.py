"""
scripts/build_faiss_index.py

Build one FAISS cosine-similarity index from all generated
arXiv embedding files and create matching metadata.
"""

from __future__ import annotations

from pathlib import Path
import json
import re
import sys
import time

import faiss
import numpy as np
import pandas as pd


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EMBEDDINGS_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "embeddings"
)

CHUNKS_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "arxiv_chunks"
)

FAISS_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "faiss"
)

INDEX_FILE = FAISS_DIRECTORY / "arxiv_faiss.index"
METADATA_FILE = FAISS_DIRECTORY / "arxiv_metadata.parquet"
CONFIG_FILE = FAISS_DIRECTORY / "faiss_config.json"


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def extract_file_number(path: Path) -> int:
    """
    Extract the numeric suffix from a filename.

    Example:
        arxiv_embeddings_00003.npy -> 3
    """

    match = re.search(r"(\d+)$", path.stem)

    if not match:
        raise ValueError(
            f"Could not determine file number from: {path.name}"
        )

    return int(match.group(1))


def find_embedding_files() -> list[Path]:
    """Find all generated embedding files."""

    files = sorted(
        EMBEDDINGS_DIRECTORY.glob(
            "arxiv_embeddings_*.npy"
        )
    )

    return files


def matching_chunk_file(
    embedding_file: Path,
) -> Path:
    """Return the chunk file matching an embedding file."""

    file_number = extract_file_number(embedding_file)

    return (
        CHUNKS_DIRECTORY
        / f"arxiv_chunks_{file_number:05d}.parquet"
    )


# ---------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------

def main() -> None:
    """Build the FAISS index and combined metadata."""

    print("=" * 70)
    print("BUILDING ARXIV FAISS INDEX")
    print("=" * 70)

    FAISS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    embedding_files = find_embedding_files()

    if not embedding_files:
        raise FileNotFoundError(
            f"No embedding files found in:\n"
            f"{EMBEDDINGS_DIRECTORY}"
        )

    print(f"Embedding files : {len(embedding_files)}")
    print(f"Embeddings path : {EMBEDDINGS_DIRECTORY}")
    print(f"Chunks path     : {CHUNKS_DIRECTORY}")
    print(f"FAISS path      : {FAISS_DIRECTORY}")
    print()

    index: faiss.Index | None = None
    metadata_frames: list[pd.DataFrame] = []

    total_vectors = 0
    embedding_dimension: int | None = None

    start_time = time.time()

    for file_position, embedding_file in enumerate(
        embedding_files,
        start=1,
    ):
        print("-" * 70)
        print(
            f"Processing {file_position}/"
            f"{len(embedding_files)}: "
            f"{embedding_file.name}"
        )

        chunk_file = matching_chunk_file(
            embedding_file
        )

        if not chunk_file.exists():
            raise FileNotFoundError(
                f"Matching chunk file not found:\n"
                f"{chunk_file}"
            )

        embeddings = np.load(
            embedding_file,
            allow_pickle=False,
        )

        if embeddings.ndim != 2:
            raise ValueError(
                f"Expected a 2D embedding array, got "
                f"shape {embeddings.shape} in "
                f"{embedding_file.name}"
            )

        embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32,
        )

        current_dimension = embeddings.shape[1]

        if embedding_dimension is None:
            embedding_dimension = current_dimension
            index = faiss.IndexFlatIP(
                embedding_dimension
            )

        elif current_dimension != embedding_dimension:
            raise ValueError(
                f"Embedding dimension mismatch in "
                f"{embedding_file.name}: "
                f"{current_dimension} != "
                f"{embedding_dimension}"
            )

        metadata = pd.read_parquet(
            chunk_file
        ).reset_index(drop=True)

        if len(metadata) != len(embeddings):
            raise ValueError(
                f"Row mismatch for "
                f"{embedding_file.name}:\n"
                f"Embeddings: {len(embeddings):,}\n"
                f"Metadata:   {len(metadata):,}"
            )

        # Convert inner-product search into cosine similarity.
        faiss.normalize_L2(embeddings)

        assert index is not None
        index.add(embeddings)

        start_vector_id = total_vectors
        end_vector_id = (
            total_vectors + len(metadata)
        )

        metadata.insert(
            0,
            "vector_id",
            np.arange(
                start_vector_id,
                end_vector_id,
                dtype=np.int64,
            ),
        )

        metadata["source_embedding_file"] = (
            embedding_file.name
        )

        metadata["source_chunk_file"] = (
            chunk_file.name
        )

        metadata_frames.append(metadata)

        total_vectors += len(embeddings)

        print(
            f"Vectors added : {len(embeddings):,}"
        )
        print(
            f"Index total   : {index.ntotal:,}"
        )

        del embeddings
        del metadata

    if index is None or embedding_dimension is None:
        raise RuntimeError(
            "The FAISS index could not be created."
        )

    combined_metadata = pd.concat(
        metadata_frames,
        ignore_index=True,
    )

    if len(combined_metadata) != index.ntotal:
        raise ValueError(
            f"Final metadata/index mismatch:\n"
            f"Metadata rows: {len(combined_metadata):,}\n"
            f"Index vectors: {index.ntotal:,}"
        )

    print()
    print("Saving FAISS index...")

    faiss.write_index(
        index,
        str(INDEX_FILE),
    )

    print("Saving metadata...")

    combined_metadata.to_parquet(
        METADATA_FILE,
        index=False,
        engine="pyarrow",
    )

    config = {
        "index_type": "IndexFlatIP",
        "similarity": "cosine",
        "normalized_embeddings": True,
        "embedding_dimension": (
            embedding_dimension
        ),
        "total_vectors": int(index.ntotal),
        "embedding_files": len(
            embedding_files
        ),
        "index_file": INDEX_FILE.name,
        "metadata_file": METADATA_FILE.name,
    }

    CONFIG_FILE.write_text(
        json.dumps(
            config,
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed_seconds = (
        time.time() - start_time
    )

    print()
    print("=" * 70)
    print("FAISS INDEX BUILD COMPLETED")
    print("=" * 70)
    print(
        f"Embedding dimension : "
        f"{embedding_dimension}"
    )
    print(
        f"Total vectors       : "
        f"{index.ntotal:,}"
    )
    print(
        f"Metadata rows       : "
        f"{len(combined_metadata):,}"
    )
    print(
        f"Index file          : "
        f"{INDEX_FILE}"
    )
    print(
        f"Metadata file       : "
        f"{METADATA_FILE}"
    )
    print(
        f"Elapsed time        : "
        f"{elapsed_seconds:.2f} seconds"
    )


if __name__ == "__main__":
    main()