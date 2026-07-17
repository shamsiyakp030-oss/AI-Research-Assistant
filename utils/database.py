"""
utils/database.py
Simple & Professional SQLite database helper
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

DB_DIR = Path("database")
DB_DIR.mkdir(exist_ok=True)

DB_PATH = DB_DIR / "research_assistant.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def create_tables() -> None:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS documents(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT UNIQUE,
        filepath TEXT,
        filetype TEXT,
        filesize INTEGER,
        uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS chats(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question TEXT,
        answer TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS notes(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT,
        content TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    conn.commit()
    conn.close()


create_tables()


# ---------------- Documents ---------------- #

def save_document(filename: str,
                  filepath: str,
                  filetype: str,
                  filesize: int) -> int:

    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
    INSERT OR REPLACE INTO documents
    (filename,filepath,filetype,filesize)
    VALUES(?,?,?,?)
    """, (filename, filepath, filetype, filesize))

    conn.commit()
    rid = cur.lastrowid
    conn.close()
    return rid


def get_documents() -> list[dict[str, Any]]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM documents ORDER BY uploaded_at DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_document(filename: str) -> None:
    conn = get_connection()
    conn.execute(
        "DELETE FROM documents WHERE filename=?",
        (filename,)
    )
    conn.commit()
    conn.close()


def count_documents() -> int:
    conn = get_connection()
    value = conn.execute(
        "SELECT COUNT(*) FROM documents"
    ).fetchone()[0]
    conn.close()
    return value


def get_file_types() -> list[str]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT DISTINCT filetype FROM documents ORDER BY filetype"
    ).fetchall()
    conn.close()
    return [r[0] for r in rows]


# ---------------- Chats ---------------- #

def save_chat(question: str, answer: str) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO chats(question,answer) VALUES(?,?)",
        (question, answer),
    )
    conn.commit()
    rid = cur.lastrowid
    conn.close()
    return rid


def get_chats(limit: int = 100) -> list[dict[str, Any]]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM chats ORDER BY created_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def count_chats() -> int:
    conn = get_connection()
    value = conn.execute(
        "SELECT COUNT(*) FROM chats"
    ).fetchone()[0]
    conn.close()
    return value


# ---------------- Notes ---------------- #

def save_note(title: str, content: str) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO notes(title,content) VALUES(?,?)",
        (title, content),
    )
    conn.commit()
    rid = cur.lastrowid
    conn.close()
    return rid


def get_notes() -> list[dict[str, Any]]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM notes ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def count_notes() -> int:
    conn = get_connection()
    value = conn.execute(
        "SELECT COUNT(*) FROM notes"
    ).fetchone()[0]
    conn.close()
    return value


if __name__ == "__main__":
    print("Documents :", count_documents())
    print("Chats     :", count_chats())
    print("Notes     :", count_notes())
