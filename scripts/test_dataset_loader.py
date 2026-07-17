from pathlib import Path

from utils.dataset_loader import load_research_papers


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "arxiv-metadata-oai-snapshot.json"
)


def main():
    dataframe = load_research_papers(DATASET_PATH)

    print("Dataset loaded successfully.")
    print(f"Rows: {len(dataframe):,}")
    print(f"Columns: {list(dataframe.columns)}")
    print(dataframe.head())


if __name__ == "__main__":
    main()