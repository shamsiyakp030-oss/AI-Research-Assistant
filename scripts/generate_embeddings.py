"""
scripts/generate_embeddings.py

Generate embeddings from chunked research papers.
"""

from pathlib import Path
import json
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.embedding import (
    EmbeddingGenerator,
    save_embeddings,
)

# ----------------------------------------------------
# Configuration
# ----------------------------------------------------

INPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "arxiv_chunks"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "embeddings"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# CPU Recommended
BATCH_SIZE = 64

# GPU Recommended
# BATCH_SIZE = 512

SHOW_PROGRESS = True

# Test with one file first
MAX_FILES = None

# ----------------------------------------------------


def main():

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    chunk_files = sorted(
        INPUT_DIRECTORY.glob("arxiv_chunks_*.parquet")
    )

    if len(chunk_files) == 0:
        raise FileNotFoundError(
            "No chunk files found.\n"
            "Run create_chunks.py first."
        )

    if MAX_FILES is not None:
        chunk_files = chunk_files[:MAX_FILES]

    generator = EmbeddingGenerator(
        model_name=MODEL_NAME,
    )

    print("=" * 65)
    print("ARXIV EMBEDDING GENERATION")
    print("=" * 65)

    print("Model:", MODEL_NAME)
    print("Device:", generator.device)
    print("Embedding Dimension:", generator.embedding_dimension)
    print("Batch Size:", BATCH_SIZE)
    print()

    total_chunks = 0

    for index, file in enumerate(chunk_files, start=1):

        print(f"Processing {file.name}")

        df = pd.read_parquet(file)

        df = df.dropna(subset=["chunk_text"])

        df["chunk_text"] = (
            df["chunk_text"]
            .astype(str)
            .str.strip()
        )

        df = df[df["chunk_text"] != ""]

        embeddings = generator.encode_dataframe(
            dataframe=df,
            text_column="chunk_text",
            batch_size=BATCH_SIZE,
        )

        if len(embeddings) != len(df):
            raise RuntimeError(
                "Embedding count mismatch."
            )

        embedding_name = file.stem.replace(
            "arxiv_chunks",
            "arxiv_embeddings",
        )

        embedding_file = (
            OUTPUT_DIRECTORY
            / f"{embedding_name}.npy"
        )

        metadata_file = (
            OUTPUT_DIRECTORY
            / f"{embedding_name}_metadata.parquet"
        )

        save_embeddings(
            embeddings,
            embedding_file,
        )

        df[
            [
                "chunk_id",
                "paper_id",
                "title",
                "categories",
            ]
        ].to_parquet(
            metadata_file,
            index=False,
        )

        total_chunks += len(df)

        print(
            f"Chunks      : {len(df):,}"
        )

        print(
            f"Embeddings  : {embeddings.shape}"
        )

        print(
            f"Saved       : {embedding_file.name}"
        )

        print()

    config = {

        "model": MODEL_NAME,

        "dimension": generator.embedding_dimension,

        "device": generator.device,

        "batch_size": BATCH_SIZE,

        "files_processed": len(chunk_files),

        "total_chunks": total_chunks,

    }

    with open(
        OUTPUT_DIRECTORY / "embedding_config.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            config,
            f,
            indent=4,
        )

    print("=" * 65)
    print("EMBEDDING GENERATION COMPLETED")
    print("=" * 65)
    print(f"Total Chunks : {total_chunks:,}")
    print(f"Saved Folder : {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()