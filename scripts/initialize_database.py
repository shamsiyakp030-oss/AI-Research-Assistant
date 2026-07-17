"""
initialize_database.py

Initializes the AI Research Assistant DuckDB database.
"""

from pathlib import Path
import sys

# -------------------------------------------------------
# Add project root to Python path
# -------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# -------------------------------------------------------
# Import DuckDB Loader
# -------------------------------------------------------

from utils.duckdb_loader import DuckDBLoader


def main():

    print("=" * 60)
    print("AI Research Assistant")
    print("DuckDB Database Initialization")
    print("=" * 60)

    try:

        loader = DuckDBLoader()

        # Import dataset only if table does not exist
        loader.import_dataset(replace=False)

        print("\nDatabase Information")
        print("-" * 60)

        print(f"Database File : {loader.database_path}")
        print(f"Table Name    : {loader.table_name}")

        print(f"Total Papers  : {loader.get_row_count():,}")

        print("\nColumns")

        for column in loader.get_columns():
            print(f"  • {column}")

        print("\nPreview")

        print(loader.preview(5))

        loader.close()

        print("\nDatabase initialized successfully.")

    except Exception as error:

        print("\nInitialization Failed")
        print(error)


if __name__ == "__main__":
    main()