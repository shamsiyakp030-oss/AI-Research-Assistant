"""
scripts/create_chunks.py

Create smaller chunk Parquet files from processed arXiv papers.

Compatible with:
    utils.chunker.chunk_research_papers
"""

from pathlib import Path
import sys
import time

import pandas as pd


# ---------------------------------------------------------
# Project path
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from utils.chunker import chunk_research_papers


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

INPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "arxiv_batches"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "arxiv_chunks"
)

TEXT_COLUMN = "combined_text"

CHUNK_SIZE = 250
CHUNK_OVERLAP = 40
MINIMUM_WORDS = 30

CHUNKS_PER_OUTPUT_FILE = 10_000

# Use 1 for testing.
# Change to None after the test works.
MAX_FILES = 1

# False: overwrite output files.
# True: skip output files that already exist.
SKIP_EXISTING = False


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def find_input_files() -> list[Path]:
    """Find processed arXiv Parquet files."""

    patterns = [
        "arxiv_processed_*.parquet",
        "processed_batch_*.parquet",
        "arxiv_batch_*.parquet",
        "*.parquet",
    ]

    for pattern in patterns:
        files = sorted(INPUT_DIRECTORY.glob(pattern))

        if files:
            return files

    return []


def get_next_output_number() -> int:
    """
    Get the next available output-file number.
    """

    if not SKIP_EXISTING:
        return 1

    existing_files = sorted(
        OUTPUT_DIRECTORY.glob("arxiv_chunks_*.parquet")
    )

    if not existing_files:
        return 1

    output_numbers = []

    for file in existing_files:
        try:
            output_numbers.append(
                int(file.stem.split("_")[-1])
            )
        except ValueError:
            continue

    return max(output_numbers, default=0) + 1


def save_chunks_in_parts(
    chunks_df: pd.DataFrame,
    output_number: int,
) -> tuple[int, int]:
    """
    Save a chunk DataFrame as multiple smaller Parquet files.

    Returns:
        next output number,
        number of files created.
    """

    if chunks_df.empty:
        return output_number, 0

    files_created = 0

    for start_index in range(
        0,
        len(chunks_df),
        CHUNKS_PER_OUTPUT_FILE,
    ):
        end_index = min(
            start_index + CHUNKS_PER_OUTPUT_FILE,
            len(chunks_df),
        )

        output_df = chunks_df.iloc[
            start_index:end_index
        ].copy()

        output_file = (
            OUTPUT_DIRECTORY
            / f"arxiv_chunks_{output_number:05d}.parquet"
        )

        if SKIP_EXISTING and output_file.exists():
            print(
                f"Skipping existing file: "
                f"{output_file.name}"
            )
        else:
            output_df.to_parquet(
                output_file,
                index=False,
                engine="pyarrow",
            )

            size_mb = (
                output_file.stat().st_size
                / (1024 ** 2)
            )

            print(
                f"Saved: {output_file.name} | "
                f"Chunks: {len(output_df):,} | "
                f"Size: {size_mb:.2f} MB"
            )

            files_created += 1

        output_number += 1

    return output_number, files_created


# ---------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------

def main() -> None:
    """Create chunk Parquet files."""

    print("=" * 70)
    print("ARXIV CHUNK GENERATION")
    print("=" * 70)

    if not INPUT_DIRECTORY.exists():
        raise FileNotFoundError(
            f"Input directory not found:\n"
            f"{INPUT_DIRECTORY}\n\n"
            "Run preprocess_dataset.py first."
        )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    input_files = find_input_files()

    if not input_files:
        raise FileNotFoundError(
            f"No processed Parquet files found in:\n"
            f"{INPUT_DIRECTORY}"
        )

    if MAX_FILES is not None:
        input_files = input_files[:MAX_FILES]

    print(f"Input folder       : {INPUT_DIRECTORY}")
    print(f"Output folder      : {OUTPUT_DIRECTORY}")
    print(f"Input files        : {len(input_files)}")
    print(f"Text column        : {TEXT_COLUMN}")
    print(f"Chunk size         : {CHUNK_SIZE} words")
    print(f"Chunk overlap      : {CHUNK_OVERLAP} words")
    print(f"Minimum words      : {MINIMUM_WORDS}")
    print(
        f"Chunks/output file : "
        f"{CHUNKS_PER_OUTPUT_FILE:,}"
    )
    print()

    output_number = get_next_output_number()

    total_papers = 0
    total_chunks = 0
    total_output_files = 0

    start_time = time.time()

    for file_number, input_file in enumerate(
        input_files,
        start=1,
    ):
        print("-" * 70)
        print(
            f"Processing file "
            f"{file_number}/{len(input_files)}: "
            f"{input_file.name}"
        )

        try:
            dataframe = pd.read_parquet(input_file)
        except Exception as error:
            print(
                f"Could not read {input_file.name}: "
                f"{error}"
            )
            continue

        if dataframe.empty:
            print("Input file is empty. Skipping.")
            continue

        if TEXT_COLUMN not in dataframe.columns:
            print(
                f"Missing required column: "
                f"{TEXT_COLUMN}"
            )
            print(
                f"Available columns: "
                f"{list(dataframe.columns)}"
            )
            continue

        print(f"Papers loaded: {len(dataframe):,}")

        try:
            chunks_df = chunk_research_papers(
                dataframe=dataframe,
                text_column=TEXT_COLUMN,
                chunk_size=CHUNK_SIZE,
                overlap=CHUNK_OVERLAP,
                minimum_words=MINIMUM_WORDS,
            )
        except Exception as error:
            print(
                f"Chunking failed for "
                f"{input_file.name}: {error}"
            )
            continue

        if chunks_df.empty:
            print("No chunks created. Skipping.")
            continue

        print(f"Chunks created: {len(chunks_df):,}")

        output_number, files_created = (
            save_chunks_in_parts(
                chunks_df=chunks_df,
                output_number=output_number,
            )
        )

        total_papers += len(dataframe)
        total_chunks += len(chunks_df)
        total_output_files += files_created

        print(f"Output files created: {files_created}")

        del dataframe
        del chunks_df

    elapsed_seconds = time.time() - start_time

    print()
    print("=" * 70)
    print("CHUNK GENERATION COMPLETED")
    print("=" * 70)
    print(
        f"Total papers processed : "
        f"{total_papers:,}"
    )
    print(
        f"Total chunks created   : "
        f"{total_chunks:,}"
    )
    print(
        f"Output files created   : "
        f"{total_output_files:,}"
    )
    print(
        f"Elapsed time           : "
        f"{elapsed_seconds / 60:.2f} minutes"
    )
    print(f"Saved folder           : {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()