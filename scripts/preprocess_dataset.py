"""
preprocess_dataset.py

Reads the arXiv table from DuckDB in manageable batches,
preprocesses the papers, and saves Parquet files.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.duckdb_loader import DuckDBLoader
from utils.preprocessing import (
    ResearchPaperPreprocessor,
    save_processed_batch,
)


BATCH_SIZE = 50_000
MAX_BATCHES = 2

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "arxiv_batches"
)


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    preprocessor = ResearchPaperPreprocessor(
        minimum_abstract_length=50,
        remove_duplicates=True,
    )

    total_processed = 0
    offset = 0
    batch_number = 1

    print("=" * 65)
    print("ARXIV RESEARCH PAPER PREPROCESSING")
    print("=" * 65)

    with DuckDBLoader() as loader:
        total_rows = loader.get_row_count()

        print(f"Total papers in DuckDB: {total_rows:,}")
        print(f"Batch size: {BATCH_SIZE:,}")
        print(f"Output folder: {OUTPUT_DIRECTORY}")
        print()

        while offset < total_rows:
            if MAX_BATCHES is not None and batch_number > MAX_BATCHES:
                break

            raw_batch = loader.load_papers(
                limit=BATCH_SIZE,
                offset=offset,
                columns=[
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
                ],
            )

            if raw_batch.empty:
                break

            cleaned_batch = preprocessor.transform(raw_batch)

            output_file = (
                OUTPUT_DIRECTORY
                / f"arxiv_processed_{batch_number:05d}.parquet"
            )

            save_processed_batch(
                cleaned_batch,
                output_file,
            )

            total_processed += len(cleaned_batch)

            print(
                f"Batch {batch_number:05d} | "
                f"Raw: {len(raw_batch):,} | "
                f"Cleaned: {len(cleaned_batch):,} | "
                f"Saved: {output_file.name}"
            )

            offset += BATCH_SIZE
            batch_number += 1

    print()
    print("=" * 65)
    print("PREPROCESSING COMPLETED")
    print(f"Total processed papers: {total_processed:,}")
    print(f"Files saved in: {OUTPUT_DIRECTORY}")
    print("=" * 65)


if __name__ == "__main__":
    main()