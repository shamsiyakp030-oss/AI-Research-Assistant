"""
dataset_loader.py

Loads research paper datasets from:
- CSV
- JSON
- JSONL (arXiv metadata)
- Parquet

Supports:
- Full dataset loading
- Chunk loading for very large JSONL datasets
"""

from pathlib import Path
import json
import pandas as pd


SUPPORTED_EXTENSIONS = {
    ".csv",
    ".json",
    ".jsonl",
    ".parquet",
}


class DatasetLoader:
    """
    Research Paper Dataset Loader
    """

    def __init__(self, dataset_path):
        self.dataset_path = Path(dataset_path)

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found:\n{self.dataset_path}"
            )

    # ----------------------------------------------------
    # Load complete dataset
    # ----------------------------------------------------
    def load(self):

        suffix = self.dataset_path.suffix.lower()

        if suffix == ".csv":
            df = pd.read_csv(
                self.dataset_path,
                low_memory=False
            )

        elif suffix == ".json":
            df = pd.read_json(self.dataset_path)

        elif suffix == ".jsonl":
            df = pd.read_json(
                self.dataset_path,
                lines=True
            )

        elif suffix == ".parquet":
            df = pd.read_parquet(self.dataset_path)

        else:
            raise ValueError(
                f"Unsupported file format: {suffix}"
            )

        return df

    # ----------------------------------------------------
    # Load JSONL in chunks (recommended for arXiv dataset)
    # ----------------------------------------------------
    def load_chunks(
        self,
        chunk_size=10000
    ):

        suffix = self.dataset_path.suffix.lower()

        if suffix != ".jsonl":
            raise ValueError(
                "Chunk loading is supported only for JSONL datasets."
            )

        batch = []

        with open(
            self.dataset_path,
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                try:
                    batch.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

                if len(batch) >= chunk_size:
                    yield pd.DataFrame(batch)
                    batch = []

        if batch:
            yield pd.DataFrame(batch)

    # ----------------------------------------------------
    # Dataset Information
    # ----------------------------------------------------
    def info(self):

        df = self.load()

        print("=" * 60)
        print("Dataset Information")
        print("=" * 60)

        print("Shape :", df.shape)
        print("Columns :")

        for col in df.columns:
            print(" -", col)

        print("=" * 60)

        return df

    # ----------------------------------------------------
    # Preview
    # ----------------------------------------------------
    def preview(self, rows=5):

        df = self.load()

        return df.head(rows)


# ============================================================
# Simple helper function
# ============================================================

def load_dataset(dataset_path):
    loader = DatasetLoader(dataset_path)
    return loader.load()


# ============================================================
# Example
# ============================================================

if __name__ == "__main__":

    dataset = "data/raw/arxiv-metadata-oai-snapshot.jsonl"

    loader = DatasetLoader(dataset)

    df = loader.load()

    print(df.head())