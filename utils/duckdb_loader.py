"""
duckdb_loader.py

DuckDB loader for large arXiv research-paper datasets.

Features:
- Creates the DuckDB database automatically
- Imports JSON/JSONL data into an arxiv table
- Avoids re-importing the dataset when the table already exists
- Loads only selected rows into Pandas
- Supports SQL queries, searching and dataset statistics
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_JSON_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "arxiv-metadata-oai-snapshot.json"
)

DEFAULT_DATABASE_PATH = (
    BASE_DIR
    / "data"
    / "duckdb"
    / "arxiv.duckdb"
)


class DuckDBLoader:
    """Load and query the arXiv research-paper dataset using DuckDB."""

    def __init__(
        self,
        json_path: str | Path = DEFAULT_JSON_PATH,
        database_path: str | Path = DEFAULT_DATABASE_PATH,
        table_name: str = "arxiv",
    ) -> None:
        self.json_path = Path(json_path)
        self.database_path = Path(database_path)
        self.table_name = table_name

        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self.connection = duckdb.connect(str(self.database_path))

    def close(self) -> None:
        """Close the DuckDB connection."""

        if self.connection:
            self.connection.close()

    def table_exists(self) -> bool:
        """Check whether the arXiv table already exists."""

        query = """
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE table_name = ?
        """

        result = self.connection.execute(
            query,
            [self.table_name],
        ).fetchone()

        return bool(result and result[0] > 0)

    def import_dataset(
        self,
        replace: bool = False,
    ) -> None:
        """
        Import the JSON dataset into DuckDB.

        Parameters
        ----------
        replace:
            Rebuild the table even when it already exists.
        """

        if not self.json_path.exists():
            raise FileNotFoundError(
                f"Research-paper dataset was not found:\n{self.json_path}"
            )

        if self.table_exists() and not replace:
            print(
                f"Table '{self.table_name}' already exists. "
                "Dataset import skipped."
            )
            return

        safe_json_path = self.json_path.as_posix()

        if replace:
            self.connection.execute(
                f'DROP TABLE IF EXISTS "{self.table_name}"'
            )

        print("Importing the arXiv dataset into DuckDB...")

        self.connection.execute(
            f"""
            CREATE TABLE "{self.table_name}" AS
            SELECT *
            FROM read_json_auto(
                '{safe_json_path}',
                format = 'newline_delimited',
                maximum_object_size = 104857600
            )
            """
        )

        print("Dataset imported successfully.")

    def get_row_count(self) -> int:
        """Return the total number of research papers."""

        self._require_table()

        result = self.connection.execute(
            f'SELECT COUNT(*) FROM "{self.table_name}"'
        ).fetchone()

        return int(result[0]) if result else 0

    def get_columns(self) -> list[str]:
        """Return the table's column names."""

        self._require_table()

        result = self.connection.execute(
            f'DESCRIBE "{self.table_name}"'
        ).fetchall()

        return [row[0] for row in result]

    def preview(self, limit: int = 5) -> pd.DataFrame:
        """Return a small preview as a Pandas DataFrame."""

        self._require_table()

        limit = max(1, int(limit))

        return self.connection.execute(
            f"""
            SELECT *
            FROM "{self.table_name}"
            LIMIT ?
            """,
            [limit],
        ).fetchdf()

    def load_papers(
        self,
        limit: int = 10_000,
        offset: int = 0,
        columns: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Load only part of the dataset into Pandas.

        This is safer than loading the complete arXiv dataset.
        """

        self._require_table()

        limit = max(1, int(limit))
        offset = max(0, int(offset))

        selected_columns = self._validate_columns(columns)

        return self.connection.execute(
            f"""
            SELECT {selected_columns}
            FROM "{self.table_name}"
            LIMIT ?
            OFFSET ?
            """,
            [limit, offset],
        ).fetchdf()

    def search_papers(
        self,
        query: str,
        limit: int = 20,
    ) -> pd.DataFrame:
        """Search research papers by title or abstract."""

        self._require_table()

        clean_query = query.strip()

        if not clean_query:
            return pd.DataFrame()

        search_value = f"%{clean_query}%"

        return self.connection.execute(
            f"""
            SELECT
                id,
                title,
                authors,
                abstract,
                categories,
                update_date
            FROM "{self.table_name}"
            WHERE
                title ILIKE ?
                OR abstract ILIKE ?
            LIMIT ?
            """,
            [search_value, search_value, max(1, int(limit))],
        ).fetchdf()

    def category_counts(
        self,
        limit: int = 20,
    ) -> pd.DataFrame:
        """Return the most common category values."""

        self._require_table()

        return self.connection.execute(
            f"""
            SELECT
                categories,
                COUNT(*) AS paper_count
            FROM "{self.table_name}"
            WHERE categories IS NOT NULL
              AND TRIM(categories) <> ''
            GROUP BY categories
            ORDER BY paper_count DESC
            LIMIT ?
            """,
            [max(1, int(limit))],
        ).fetchdf()

    def execute_query(
        self,
        sql: str,
        parameters: list[Any] | None = None,
    ) -> pd.DataFrame:
        """Execute a custom read-only SQL query."""

        normalized_sql = sql.strip().lower()

        if not normalized_sql.startswith(
            ("select", "with", "describe", "show", "pragma")
        ):
            raise ValueError(
                "Only read-only DuckDB queries are allowed."
            )

        return self.connection.execute(
            sql,
            parameters or [],
        ).fetchdf()

    def _require_table(self) -> None:
        """Raise an error when the dataset table has not been created."""

        if not self.table_exists():
            raise RuntimeError(
                f"Table '{self.table_name}' does not exist. "
                "Run import_dataset() first."
            )

    def _validate_columns(
        self,
        columns: list[str] | None,
    ) -> str:
        """Validate requested columns and build a safe SQL column list."""

        if not columns:
            return "*"

        available_columns = set(self.get_columns())
        invalid_columns = [
            column
            for column in columns
            if column not in available_columns
        ]

        if invalid_columns:
            raise ValueError(
                "Invalid columns requested: "
                + ", ".join(invalid_columns)
            )

        return ", ".join(
            f'"{column}"'
            for column in columns
        )

    def __enter__(self) -> "DuckDBLoader":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def initialize_arxiv_database(
    replace: bool = False,
) -> None:
    """Create and initialize the local arXiv DuckDB database."""

    with DuckDBLoader() as loader:
        loader.import_dataset(replace=replace)

        print(f"Database: {loader.database_path}")
        print(f"Table: {loader.table_name}")
        print(f"Research papers: {loader.get_row_count():,}")
        print(f"Columns: {loader.get_columns()}")


if __name__ == "__main__":
    initialize_arxiv_database()