"""
utils/chat_history.py

Persistent chat-history management for the
Professional AI Research Assistant.

Features:
- DuckDB chat-history storage
- Session-based conversations
- Save and retrieve chats
- Search chat history
- Delete individual chats
- Clear session or complete history
- Export history to JSON and CSV
- Generate chat statistics
- Logging
- Type hints
- Error handling
"""

from __future__ import annotations

import csv
import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb


# =========================================================
# Logging configuration
# =========================================================

logger = logging.getLogger(__name__)

if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),
    )


# =========================================================
# Default configuration
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATABASE_PATH = (
    PROJECT_ROOT
    / "data"
    / "duckdb"
    / "arxiv.duckdb"
)

DEFAULT_TABLE_NAME = "chat_history"

DEFAULT_EXPORT_DIRECTORY = (
    PROJECT_ROOT
    / "exports"
    / "chat_history"
)


# =========================================================
# Utility functions
# =========================================================

def clean_text(value: Any) -> str:
    """
    Convert a value to normalized text.

    Args:
        value:
            Any value that should be converted to text.

    Returns:
        Cleaned text without unnecessary whitespace.
    """

    if value is None:
        return ""

    return " ".join(
        str(value).split()
    ).strip()


def serialize_json(
    value: Any,
    default: str = "{}",
) -> str:
    """
    Convert Python data into a JSON string.

    Args:
        value:
            Python object to serialize.

        default:
            Value returned when serialization fails.

    Returns:
        JSON string.
    """

    if value is None:
        return default

    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            default=str,
        )

    except (TypeError, ValueError):
        logger.warning(
            "Unable to serialize value to JSON."
        )

        return default


def deserialize_json(
    value: Any,
    default: Any = None,
) -> Any:
    """
    Convert a JSON string back into Python data.

    Args:
        value:
            JSON string or existing Python object.

        default:
            Value returned when conversion fails.

    Returns:
        Parsed Python object.
    """

    if default is None:
        default = {}

    if value is None:
        return default

    if isinstance(
        value,
        (dict, list, tuple),
    ):
        return value

    try:
        return json.loads(str(value))

    except (
        json.JSONDecodeError,
        TypeError,
        ValueError,
    ):
        logger.warning(
            "Unable to deserialize JSON value."
        )

        return default


def normalize_limit(
    limit: int | None,
    default: int = 100,
    maximum: int = 100_000,
) -> int:
    """
    Validate a database query limit.

    Args:
        limit:
            Requested result limit.

        default:
            Default value when the supplied limit is invalid.

        maximum:
            Maximum allowed limit.

    Returns:
        Safe integer limit.
    """

    if limit is None:
        return default

    try:
        normalized_limit = int(limit)

    except (TypeError, ValueError):
        return default

    normalized_limit = max(
        1,
        normalized_limit,
    )

    return min(
        normalized_limit,
        maximum,
    )


def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:
    """
    Convert a value into a float safely.
    """

    try:
        return float(value)

    except (TypeError, ValueError):
        return default


def safe_integer(
    value: Any,
    default: int = 0,
) -> int:
    """
    Convert a value into an integer safely.
    """

    try:
        return int(value)

    except (TypeError, ValueError):
        return default


def validate_table_name(
    table_name: str,
) -> str:
    """
    Validate a DuckDB table name.

    Only letters, digits and underscores are accepted.

    Args:
        table_name:
            Proposed database table name.

    Returns:
        Validated table name.

    Raises:
        ValueError:
            When the table name is empty or unsafe.
    """

    table_name = clean_text(table_name)

    if not table_name:
        raise ValueError(
            "table_name cannot be empty."
        )

    if not table_name.replace(
        "_",
        "",
    ).isalnum():
        raise ValueError(
            "table_name may contain only letters, "
            "numbers and underscores."
        )

    return table_name


# =========================================================
# Chat-history manager
# =========================================================

class ChatHistoryManager:
    """
    Manage persistent chat history using DuckDB.

    Every user question and assistant answer is stored
    as one record.

    The manager supports multiple sessions using
    the session_id field.
    """

    def __init__(
        self,
        database_path: str | Path = DEFAULT_DATABASE_PATH,
        table_name: str = DEFAULT_TABLE_NAME,
    ) -> None:
        """
        Initialize the chat-history manager.

        Args:
            database_path:
                Path to the DuckDB database.

            table_name:
                Name of the chat-history table.
        """

        self.database_path = Path(
            database_path
        ).resolve()

        self.table_name = validate_table_name(
            table_name
        )

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.create_chat_table()

    def _connect(
        self,
    ) -> duckdb.DuckDBPyConnection:
        """
        Open a DuckDB connection.

        Returns:
            Active DuckDB connection.
        """

        try:
            return duckdb.connect(
                str(self.database_path)
            )

        except Exception:
            logger.exception(
                "Unable to connect to DuckDB: %s",
                self.database_path,
            )

            raise

    def create_chat_table(
        self,
    ) -> None:
        """
        Create the chat-history table if it does not exist.
        """

        query = f"""
        CREATE TABLE IF NOT EXISTS {self.table_name} (
            chat_id VARCHAR PRIMARY KEY,
            session_id VARCHAR NOT NULL,
            user_message TEXT NOT NULL,
            assistant_message TEXT NOT NULL,
            confidence_score DOUBLE DEFAULT 0.0,
            confidence_label VARCHAR DEFAULT '',
            source_count INTEGER DEFAULT 0,
            sources_json TEXT DEFAULT '[]',
            evidence_json TEXT DEFAULT '[]',
            model_name VARCHAR DEFAULT '',
            metadata_json TEXT DEFAULT '{{}}',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """

        connection = self._connect()

        try:
            connection.execute(query)

            logger.info(
                "Chat-history table is ready: %s",
                self.table_name,
            )

        except Exception:
            logger.exception(
                "Unable to create chat-history table."
            )

            raise

        finally:
            connection.close()

    def save_chat(
        self,
        user_message: str,
        assistant_message: str,
        session_id: str | None = None,
        confidence: dict[str, Any] | None = None,
        sources: list[dict[str, Any]] | None = None,
        evidence: list[dict[str, Any]] | None = None,
        model_name: str | None = None,
        metadata: dict[str, Any] | None = None,
        chat_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Save one user-and-assistant exchange.

        Args:
            user_message:
                User question or message.

            assistant_message:
                Generated assistant answer.

            session_id:
                Conversation session identifier.

            confidence:
                Confidence information such as score,
                label and source count.

            sources:
                Research sources used for the answer.

            evidence:
                Supporting evidence snippets.

            model_name:
                Name of the model used.

            metadata:
                Additional information such as timings,
                settings or retrieval configuration.

            chat_id:
                Optional custom chat identifier.

        Returns:
            Saved chat record.

        Raises:
            ValueError:
                When the user or assistant message is empty.
        """

        cleaned_user_message = clean_text(
            user_message
        )

        cleaned_assistant_message = clean_text(
            assistant_message
        )

        if not cleaned_user_message:
            raise ValueError(
                "user_message cannot be empty."
            )

        if not cleaned_assistant_message:
            raise ValueError(
                "assistant_message cannot be empty."
            )

        normalized_chat_id = (
            clean_text(chat_id)
            or str(uuid.uuid4())
        )

        normalized_session_id = (
            clean_text(session_id)
            or str(uuid.uuid4())
        )

        confidence = (
            confidence
            if isinstance(confidence, dict)
            else {}
        )

        sources = (
            sources
            if isinstance(sources, list)
            else []
        )

        evidence = (
            evidence
            if isinstance(evidence, list)
            else []
        )

        metadata = (
            metadata
            if isinstance(metadata, dict)
            else {}
        )

        confidence_score = safe_float(
            confidence.get(
                "score",
                confidence.get(
                    "confidence_score",
                    0.0,
                ),
            )
        )

        confidence_label = clean_text(
            confidence.get(
                "label",
                confidence.get(
                    "confidence_label",
                    "",
                ),
            )
        )

        source_count = safe_integer(
            confidence.get(
                "source_count",
                len(sources),
            ),
            default=len(sources),
        )

        normalized_model_name = clean_text(
            model_name
        )

        created_at = datetime.now()

        query = f"""
        INSERT INTO {self.table_name} (
            chat_id,
            session_id,
            user_message,
            assistant_message,
            confidence_score,
            confidence_label,
            source_count,
            sources_json,
            evidence_json,
            model_name,
            metadata_json,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        values = [
            normalized_chat_id,
            normalized_session_id,
            cleaned_user_message,
            cleaned_assistant_message,
            confidence_score,
            confidence_label,
            source_count,
            serialize_json(
                sources,
                default="[]",
            ),
            serialize_json(
                evidence,
                default="[]",
            ),
            normalized_model_name,
            serialize_json(
                metadata,
                default="{}",
            ),
            created_at,
        ]

        connection = self._connect()

        try:
            connection.execute(
                query,
                values,
            )

            logger.info(
                "Saved chat record: %s",
                normalized_chat_id,
            )

        except Exception:
            logger.exception(
                "Unable to save chat record."
            )

            raise

        finally:
            connection.close()

        return {
            "chat_id": normalized_chat_id,
            "session_id": normalized_session_id,
            "user_message": cleaned_user_message,
            "assistant_message": (
                cleaned_assistant_message
            ),
            "confidence_score": confidence_score,
            "confidence_label": confidence_label,
            "source_count": source_count,
            "sources": sources,
            "evidence": evidence,
            "model_name": normalized_model_name,
            "metadata": metadata,
            "created_at": created_at.isoformat(
                timespec="seconds"
            ),
        }

    def load_chat_history(
        self,
        session_id: str | None = None,
        limit: int = 100,
        newest_first: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Load chat-history records.

        Args:
            session_id:
                Return only records from this session.

            limit:
                Maximum number of records.

            newest_first:
                Return newest chats first when True.

        Returns:
            List of chat dictionaries.
        """

        normalized_limit = normalize_limit(
            limit
        )

        order_direction = (
            "DESC"
            if newest_first
            else "ASC"
        )

        normalized_session_id = clean_text(
            session_id
        )

        parameters: list[Any] = []

        if normalized_session_id:
            query = f"""
            SELECT
                chat_id,
                session_id,
                user_message,
                assistant_message,
                confidence_score,
                confidence_label,
                source_count,
                sources_json,
                evidence_json,
                model_name,
                metadata_json,
                created_at
            FROM {self.table_name}
            WHERE session_id = ?
            ORDER BY created_at {order_direction}
            LIMIT ?
            """

            parameters = [
                normalized_session_id,
                normalized_limit,
            ]

        else:
            query = f"""
            SELECT
                chat_id,
                session_id,
                user_message,
                assistant_message,
                confidence_score,
                confidence_label,
                source_count,
                sources_json,
                evidence_json,
                model_name,
                metadata_json,
                created_at
            FROM {self.table_name}
            ORDER BY created_at {order_direction}
            LIMIT ?
            """

            parameters = [
                normalized_limit
            ]

        connection = self._connect()

        try:
            rows = connection.execute(
                query,
                parameters,
            ).fetchall()

        except Exception:
            logger.exception(
                "Unable to load chat history."
            )

            raise

        finally:
            connection.close()

        return [
            self._row_to_dictionary(row)
            for row in rows
        ]

    def get_chat(
        self,
        chat_id: str,
    ) -> dict[str, Any] | None:
        """
        Retrieve one chat record.

        Args:
            chat_id:
                Unique chat identifier.

        Returns:
            Chat dictionary, or None when not found.
        """

        normalized_chat_id = clean_text(
            chat_id
        )

        if not normalized_chat_id:
            raise ValueError(
                "chat_id cannot be empty."
            )

        query = f"""
        SELECT
            chat_id,
            session_id,
            user_message,
            assistant_message,
            confidence_score,
            confidence_label,
            source_count,
            sources_json,
            evidence_json,
            model_name,
            metadata_json,
            created_at
        FROM {self.table_name}
        WHERE chat_id = ?
        LIMIT 1
        """

        connection = self._connect()

        try:
            row = connection.execute(
                query,
                [normalized_chat_id],
            ).fetchone()

        except Exception:
            logger.exception(
                "Unable to retrieve chat: %s",
                normalized_chat_id,
            )

            raise

        finally:
            connection.close()

        if row is None:
            return None

        return self._row_to_dictionary(row)

    def search_chat_history(
        self,
        search_text: str,
        session_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """
        Search user questions and assistant responses.

        Args:
            search_text:
                Search keyword or phrase.

            session_id:
                Optional session filter.

            limit:
                Maximum number of results.

        Returns:
            Matching chat records.
        """

        normalized_search_text = clean_text(
            search_text
        )

        if not normalized_search_text:
            return []

        normalized_session_id = clean_text(
            session_id
        )

        normalized_limit = normalize_limit(
            limit,
            default=50,
        )

        pattern = (
            f"%{normalized_search_text}%"
        )

        if normalized_session_id:
            query = f"""
            SELECT
                chat_id,
                session_id,
                user_message,
                assistant_message,
                confidence_score,
                confidence_label,
                source_count,
                sources_json,
                evidence_json,
                model_name,
                metadata_json,
                created_at
            FROM {self.table_name}
            WHERE session_id = ?
              AND (
                    LOWER(user_message)
                    LIKE LOWER(?)
                    OR
                    LOWER(assistant_message)
                    LIKE LOWER(?)
              )
            ORDER BY created_at DESC
            LIMIT ?
            """

            parameters = [
                normalized_session_id,
                pattern,
                pattern,
                normalized_limit,
            ]

        else:
            query = f"""
            SELECT
                chat_id,
                session_id,
                user_message,
                assistant_message,
                confidence_score,
                confidence_label,
                source_count,
                sources_json,
                evidence_json,
                model_name,
                metadata_json,
                created_at
            FROM {self.table_name}
            WHERE
                LOWER(user_message)
                LIKE LOWER(?)
                OR
                LOWER(assistant_message)
                LIKE LOWER(?)
            ORDER BY created_at DESC
            LIMIT ?
            """

            parameters = [
                pattern,
                pattern,
                normalized_limit,
            ]

        connection = self._connect()

        try:
            rows = connection.execute(
                query,
                parameters,
            ).fetchall()

        except Exception:
            logger.exception(
                "Unable to search chat history."
            )

            raise

        finally:
            connection.close()

        return [
            self._row_to_dictionary(row)
            for row in rows
        ]

    def delete_chat(
        self,
        chat_id: str,
    ) -> bool:
        """
        Delete one chat record.

        Args:
            chat_id:
                Unique chat identifier.

        Returns:
            True when a record was deleted.
            False when the chat was not found.
        """

        normalized_chat_id = clean_text(
            chat_id
        )

        if not normalized_chat_id:
            raise ValueError(
                "chat_id cannot be empty."
            )

        existing_chat = self.get_chat(
            normalized_chat_id
        )

        if existing_chat is None:
            logger.warning(
                "Chat record not found: %s",
                normalized_chat_id,
            )

            return False

        query = f"""
        DELETE FROM {self.table_name}
        WHERE chat_id = ?
        """

        connection = self._connect()

        try:
            connection.execute(
                query,
                [normalized_chat_id],
            )

            logger.info(
                "Deleted chat record: %s",
                normalized_chat_id,
            )

        except Exception:
            logger.exception(
                "Unable to delete chat record: %s",
                normalized_chat_id,
            )

            raise

        finally:
            connection.close()

        return True

    def clear_chat_history(
        self,
        session_id: str | None = None,
    ) -> int:
        """
        Delete chat-history records.

        Args:
            session_id:
                Delete records only from this session.

                When session_id is None or empty,
                every chat-history record is deleted.

        Returns:
            Number of deleted records.
        """

        normalized_session_id = clean_text(
            session_id
        )

        connection = self._connect()

        try:
            if normalized_session_id:
                count_query = f"""
                SELECT COUNT(*)
                FROM {self.table_name}
                WHERE session_id = ?
                """

                delete_query = f"""
                DELETE FROM {self.table_name}
                WHERE session_id = ?
                """

                deleted_count = connection.execute(
                    count_query,
                    [normalized_session_id],
                ).fetchone()[0]

                connection.execute(
                    delete_query,
                    [normalized_session_id],
                )

                logger.info(
                    "Deleted %s chat records from "
                    "session %s.",
                    deleted_count,
                    normalized_session_id,
                )

            else:
                count_query = f"""
                SELECT COUNT(*)
                FROM {self.table_name}
                """

                deleted_count = connection.execute(
                    count_query
                ).fetchone()[0]

                connection.execute(
                    f"""
                    DELETE FROM {self.table_name}
                    """
                )

                logger.warning(
                    "Deleted complete chat history: "
                    "%s records.",
                    deleted_count,
                )

            return int(
                deleted_count or 0
            )

        except Exception:
            logger.exception(
                "Unable to clear chat history."
            )

            raise

        finally:
            connection.close()

    def export_chat_history_json(
        self,
        output_file: str | Path,
        session_id: str | None = None,
        indent: int = 4,
    ) -> Path:
        """
        Export chat history to a JSON file.

        Args:
            output_file:
                Destination JSON file.

            session_id:
                Export only this session when supplied.

            indent:
                JSON indentation level.

        Returns:
            Path to the created JSON file.
        """

        output_path = Path(
            output_file
        ).resolve()

        if output_path.suffix.lower() != ".json":
            output_path = output_path.with_suffix(
                ".json"
            )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        chats = self.load_chat_history(
            session_id=session_id,
            limit=100_000,
            newest_first=False,
        )

        try:
            with output_path.open(
                mode="w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    chats,
                    file,
                    indent=max(
                        0,
                        safe_integer(
                            indent,
                            default=4,
                        ),
                    ),
                    ensure_ascii=False,
                    default=str,
                )

            logger.info(
                "Exported %s chat records to JSON: %s",
                len(chats),
                output_path,
            )

            return output_path

        except Exception:
            logger.exception(
                "Unable to export chat history "
                "to JSON: %s",
                output_path,
            )

            raise

    def export_chat_history_csv(
        self,
        output_file: str | Path,
        session_id: str | None = None,
    ) -> Path:
        """
        Export chat history to a CSV file.

        Nested sources, evidence and metadata are
        stored as JSON strings inside CSV columns.

        Args:
            output_file:
                Destination CSV file.

            session_id:
                Export only this session when supplied.

        Returns:
            Path to the created CSV file.
        """

        output_path = Path(
            output_file
        ).resolve()

        if output_path.suffix.lower() != ".csv":
            output_path = output_path.with_suffix(
                ".csv"
            )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        chats = self.load_chat_history(
            session_id=session_id,
            limit=100_000,
            newest_first=False,
        )

        fieldnames = [
            "chat_id",
            "session_id",
            "user_message",
            "assistant_message",
            "confidence_score",
            "confidence_label",
            "source_count",
            "sources_json",
            "evidence_json",
            "model_name",
            "metadata_json",
            "created_at",
        ]

        try:
            with output_path.open(
                mode="w",
                newline="",
                encoding="utf-8-sig",
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=fieldnames,
                    extrasaction="ignore",
                )

                writer.writeheader()

                for chat in chats:
                    writer.writerow(
                        {
                            "chat_id": chat.get(
                                "chat_id",
                                "",
                            ),
                            "session_id": chat.get(
                                "session_id",
                                "",
                            ),
                            "user_message": chat.get(
                                "user_message",
                                "",
                            ),
                            "assistant_message": chat.get(
                                "assistant_message",
                                "",
                            ),
                            "confidence_score": chat.get(
                                "confidence_score",
                                0.0,
                            ),
                            "confidence_label": chat.get(
                                "confidence_label",
                                "",
                            ),
                            "source_count": chat.get(
                                "source_count",
                                0,
                            ),
                            "sources_json": serialize_json(
                                chat.get(
                                    "sources",
                                    [],
                                ),
                                default="[]",
                            ),
                            "evidence_json": serialize_json(
                                chat.get(
                                    "evidence",
                                    [],
                                ),
                                default="[]",
                            ),
                            "model_name": chat.get(
                                "model_name",
                                "",
                            ),
                            "metadata_json": serialize_json(
                                chat.get(
                                    "metadata",
                                    {},
                                ),
                                default="{}",
                            ),
                            "created_at": chat.get(
                                "created_at",
                                "",
                            ),
                        }
                    )

            logger.info(
                "Exported %s chat records to CSV: %s",
                len(chats),
                output_path,
            )

            return output_path

        except Exception:
            logger.exception(
                "Unable to export chat history "
                "to CSV: %s",
                output_path,
            )

            raise

    def get_chat_statistics(
        self,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Calculate chat-history statistics.

        Args:
            session_id:
                Calculate statistics only for one session.

        Returns:
            Dictionary containing chat statistics.
        """

        normalized_session_id = clean_text(
            session_id
        )

        where_clause = ""
        parameters: list[Any] = []

        if normalized_session_id:
            where_clause = (
                "WHERE session_id = ?"
            )

            parameters.append(
                normalized_session_id
            )

        query = f"""
        SELECT
            COUNT(*) AS total_chats,
            COUNT(DISTINCT session_id)
                AS unique_sessions,
            AVG(confidence_score)
                AS average_confidence,
            MIN(confidence_score)
                AS minimum_confidence,
            MAX(confidence_score)
                AS maximum_confidence,
            SUM(source_count)
                AS total_sources,
            AVG(source_count)
                AS average_sources,
            MIN(created_at)
                AS first_chat,
            MAX(created_at)
                AS latest_chat
        FROM {self.table_name}
        {where_clause}
        """

        label_query = f"""
        SELECT
            confidence_label,
            COUNT(*) AS label_count
        FROM {self.table_name}
        {where_clause}
        GROUP BY confidence_label
        ORDER BY label_count DESC
        """

        model_query = f"""
        SELECT
            model_name,
            COUNT(*) AS model_count
        FROM {self.table_name}
        {where_clause}
        GROUP BY model_name
        ORDER BY model_count DESC
        """

        connection = self._connect()

        try:
            row = connection.execute(
                query,
                parameters,
            ).fetchone()

            confidence_rows = connection.execute(
                label_query,
                parameters,
            ).fetchall()

            model_rows = connection.execute(
                model_query,
                parameters,
            ).fetchall()

        except Exception:
            logger.exception(
                "Unable to calculate chat statistics."
            )

            raise

        finally:
            connection.close()

        total_chats = safe_integer(
            row[0] if row else 0
        )

        unique_sessions = safe_integer(
            row[1] if row else 0
        )

        average_confidence = safe_float(
            row[2] if row else 0.0
        )

        minimum_confidence = safe_float(
            row[3] if row else 0.0
        )

        maximum_confidence = safe_float(
            row[4] if row else 0.0
        )

        total_sources = safe_integer(
            row[5] if row else 0
        )

        average_sources = safe_float(
            row[6] if row else 0.0
        )

        first_chat = (
            row[7]
            if row
            else None
        )

        latest_chat = (
            row[8]
            if row
            else None
        )

        if hasattr(
            first_chat,
            "isoformat",
        ):
            first_chat = first_chat.isoformat(
                timespec="seconds"
            )

        if hasattr(
            latest_chat,
            "isoformat",
        ):
            latest_chat = latest_chat.isoformat(
                timespec="seconds"
            )

        confidence_distribution = {
            clean_text(label) or "Unlabelled": (
                safe_integer(count)
            )
            for label, count in confidence_rows
        }

        model_distribution = {
            clean_text(model) or "Unknown": (
                safe_integer(count)
            )
            for model, count in model_rows
        }

        statistics = {
            "session_id": (
                normalized_session_id
                or None
            ),
            "total_chats": total_chats,
            "unique_sessions": unique_sessions,
            "average_confidence": round(
                average_confidence,
                4,
            ),
            "minimum_confidence": round(
                minimum_confidence,
                4,
            ),
            "maximum_confidence": round(
                maximum_confidence,
                4,
            ),
            "total_sources": total_sources,
            "average_sources_per_chat": round(
                average_sources,
                2,
            ),
            "first_chat": first_chat,
            "latest_chat": latest_chat,
            "confidence_distribution": (
                confidence_distribution
            ),
            "model_distribution": (
                model_distribution
            ),
        }

        logger.info(
            "Generated chat statistics for %s chats.",
            total_chats,
        )

        return statistics

    @staticmethod
    def _row_to_dictionary(
        row: tuple[Any, ...],
    ) -> dict[str, Any]:
        """
        Convert a DuckDB result row into a dictionary.

        Expected column order:

        0  chat_id
        1  session_id
        2  user_message
        3  assistant_message
        4  confidence_score
        5  confidence_label
        6  source_count
        7  sources_json
        8  evidence_json
        9  model_name
        10 metadata_json
        11 created_at
        """

        if not row or len(row) < 12:
            raise ValueError(
                "Invalid chat-history database row."
            )

        created_at = row[11]

        if hasattr(
            created_at,
            "isoformat",
        ):
            created_at = created_at.isoformat(
                timespec="seconds"
            )
        else:
            created_at = clean_text(
                created_at
            )

        return {
            "chat_id": clean_text(
                row[0]
            ),
            "session_id": clean_text(
                row[1]
            ),
            "user_message": clean_text(
                row[2]
            ),
            "assistant_message": clean_text(
                row[3]
            ),
            "confidence_score": safe_float(
                row[4]
            ),
            "confidence_label": clean_text(
                row[5]
            ),
            "source_count": safe_integer(
                row[6]
            ),
            "sources": deserialize_json(
                row[7],
                default=[],
            ),
            "evidence": deserialize_json(
                row[8],
                default=[],
            ),
            "model_name": clean_text(
                row[9]
            ),
            "metadata": deserialize_json(
                row[10],
                default={},
            ),
            "created_at": created_at,
        }
# =========================================================
# Default manager
# =========================================================

_default_manager: ChatHistoryManager | None = None


def get_chat_history_manager(
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> ChatHistoryManager:
    """
    Return a reusable ChatHistoryManager instance.
    """

    global _default_manager

    database_path = Path(database_path).resolve()

    if (
        _default_manager is None
        or _default_manager.database_path != database_path
    ):
        _default_manager = ChatHistoryManager(
            database_path=database_path
        )

    return _default_manager


# =========================================================
# Functional API
# =========================================================

def create_chat_table(
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> None:
    """
    Create the chat-history table.
    """

    manager = get_chat_history_manager(
        database_path
    )

    manager.create_chat_table()


def save_chat(
    user_message: str,
    assistant_message: str,
    session_id: str | None = None,
    confidence: dict[str, Any] | None = None,
    sources: list[dict[str, Any]] | None = None,
    evidence: list[dict[str, Any]] | None = None,
    model_name: str | None = None,
    metadata: dict[str, Any] | None = None,
    chat_id: str | None = None,
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> dict[str, Any]:
    """
    Save one chat exchange.
    """

    manager = get_chat_history_manager(
        database_path
    )

    return manager.save_chat(
        user_message=user_message,
        assistant_message=assistant_message,
        session_id=session_id,
        confidence=confidence,
        sources=sources,
        evidence=evidence,
        model_name=model_name,
        metadata=metadata,
        chat_id=chat_id,
    )


def load_chat_history(
    session_id: str | None = None,
    limit: int = 100,
    newest_first: bool = False,
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> list[dict[str, Any]]:
    """
    Load chat history.
    """

    manager = get_chat_history_manager(
        database_path
    )

    return manager.load_chat_history(
        session_id=session_id,
        limit=limit,
        newest_first=newest_first,
    )


def get_chat(
    chat_id: str,
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> dict[str, Any] | None:
    """
    Retrieve one chat record.
    """

    manager = get_chat_history_manager(
        database_path
    )

    return manager.get_chat(chat_id)


def search_chat_history(
    search_text: str,
    session_id: str | None = None,
    limit: int = 50,
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> list[dict[str, Any]]:
    """
    Search chat history.
    """

    manager = get_chat_history_manager(
        database_path
    )

    return manager.search_chat_history(
        search_text=search_text,
        session_id=session_id,
        limit=limit,
    )


def delete_chat(
    chat_id: str,
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> bool:
    """
    Delete one chat.
    """

    manager = get_chat_history_manager(
        database_path
    )

    return manager.delete_chat(chat_id)


def clear_chat_history(
    session_id: str | None = None,
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> int:
    """
    Clear chat history.
    """

    manager = get_chat_history_manager(
        database_path
    )

    return manager.clear_chat_history(
        session_id
    )


def export_chat_history_json(
    output_file: str | Path,
    session_id: str | None = None,
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> Path:
    """
    Export chat history to JSON.
    """

    manager = get_chat_history_manager(
        database_path
    )

    return manager.export_chat_history_json(
        output_file=output_file,
        session_id=session_id,
    )


def export_chat_history_csv(
    output_file: str | Path,
    session_id: str | None = None,
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> Path:
    """
    Export chat history to CSV.
    """

    manager = get_chat_history_manager(
        database_path
    )

    return manager.export_chat_history_csv(
        output_file=output_file,
        session_id=session_id,
    )


def get_chat_statistics(
    session_id: str | None = None,
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> dict[str, Any]:
    """
    Return chat statistics.
    """

    manager = get_chat_history_manager(
        database_path
    )

    return manager.get_chat_statistics(
        session_id
    )


# =========================================================
# Public exports
# =========================================================

__all__ = [
    "ChatHistoryManager",
    "DEFAULT_DATABASE_PATH",
    "DEFAULT_TABLE_NAME",
    "DEFAULT_EXPORT_DIRECTORY",
    "get_chat_history_manager",
    "create_chat_table",
    "save_chat",
    "load_chat_history",
    "get_chat",
    "search_chat_history",
    "delete_chat",
    "clear_chat_history",
    "export_chat_history_json",
    "export_chat_history_csv",
    "get_chat_statistics",
]