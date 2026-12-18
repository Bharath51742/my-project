import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional


logger = logging.getLogger("documind.db")

DEFAULT_DB_PATH = os.getenv("DOCUMIND_DB_PATH", "documind.db")


class DatabaseError(Exception):
    """Raised when a SQLite database operation fails."""


def _resolve_db_path(db_path: Optional[str] = None) -> str:
    if db_path:
        return db_path
    return os.getenv("DOCUMIND_DB_PATH", DEFAULT_DB_PATH)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db(db_path: Optional[str] = None) -> None:
    resolved = _resolve_db_path(db_path)
    try:
        Path(resolved).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(resolved) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_name TEXT NOT NULL,
                    upload_time TEXT NOT NULL,
                    file_path TEXT,
                    file_hash TEXT
                );
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL,
                    page_number INTEGER,
                    chunk_text TEXT NOT NULL,
                    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS chunk_embeddings (
                    chunk_id INTEGER PRIMARY KEY,
                    embedding TEXT NOT NULL,
                    model TEXT,
                    FOREIGN KEY(chunk_id) REFERENCES document_chunks(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_sources (
                    chat_id INTEGER NOT NULL,
                    document_name TEXT NOT NULL,
                    page_number INTEGER,
                    FOREIGN KEY(chat_id) REFERENCES chat_history(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_document ON document_chunks(document_id);
                CREATE INDEX IF NOT EXISTS idx_history_created ON chat_history(created_at DESC);
                """
            )
    except sqlite3.Error as exc:
        logger.exception("Database initialization failed.")
        raise DatabaseError("Database initialization failed.") from exc


@contextmanager
def get_connection(db_path: Optional[str] = None):
    resolved = _resolve_db_path(db_path)
    conn = None
    try:
        conn = sqlite3.connect(resolved)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn
    except sqlite3.Error as exc:
        logger.exception("Database connection or query error.")
        raise DatabaseError("Database operation failed.") from exc
    finally:
        if conn is not None:
            conn.close()


def register_document(
    file_name: str,
    file_path: str,
    file_hash: str,
    db_path: Optional[str] = None,
) -> Optional[int]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM documents WHERE file_hash = ?",
            (file_hash,),
        ).fetchone()
        if existing:
            return None
        cursor = conn.execute(
            "INSERT INTO documents(file_name, upload_time, file_path, file_hash) "
            "VALUES (?, ?, ?, ?)",
            (file_name, utc_now(), file_path, file_hash),
        )
        conn.commit()
        return int(cursor.lastrowid)


def delete_document(document_id: int, db_path: Optional[str] = None) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        conn.commit()


def store_chunks(
    document_id: int,
    chunks: Iterable[tuple[Optional[int], str]],
    db_path: Optional[str] = None,
) -> int:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = [
            (document_id, page_number, chunk_text.strip())
            for page_number, chunk_text in chunks
            if chunk_text and chunk_text.strip()
        ]
        if not rows:
            return 0
        conn.executemany(
            "INSERT INTO document_chunks(document_id, page_number, chunk_text) "
            "VALUES (?, ?, ?)",
            rows,
        )
        conn.commit()
        return len(rows)


def store_chunk_embeddings(
    embeddings: Iterable[tuple[int, list[float], str]],
    db_path: Optional[str] = None,
) -> int:
    init_db(db_path)
    rows = [
        (int(chunk_id), json.dumps(vector), model)
        for chunk_id, vector, model in embeddings
        if vector
    ]
    if not rows:
        return 0
    with get_connection(db_path) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO chunk_embeddings(chunk_id, embedding, model) "
            "VALUES (?, ?, ?)",
            rows,
        )
        conn.commit()
        return len(rows)


def list_documents(db_path: Optional[str] = None) -> list[dict]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT d.id, d.file_name, d.upload_time, d.file_path, d.file_hash,
                   COUNT(c.id) AS chunk_count
            FROM documents d
            LEFT JOIN document_chunks c ON c.document_id = d.id
            GROUP BY d.id
            ORDER BY d.id DESC
            """
        ).fetchall()
        return [dict(row) for row in rows]


def get_document(document_id: int, db_path: Optional[str] = None) -> Optional[dict]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, file_name, upload_time, file_path, file_hash "
            "FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        return dict(row) if row else None


def get_document_chunks(document_id: int, db_path: Optional[str] = None) -> list[dict]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, document_id, page_number, chunk_text "
            "FROM document_chunks WHERE document_id = ? ORDER BY id ASC",
            (document_id,),
        ).fetchall()
        return [dict(row) for row in rows]


def get_all_chunks(db_path: Optional[str] = None) -> list[dict]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT c.id, c.document_id, c.page_number, c.chunk_text, d.file_name, "
            "e.embedding AS embedding_json, e.model AS embedding_model "
            "FROM document_chunks c "
            "JOIN documents d ON d.id = c.document_id "
            "LEFT JOIN chunk_embeddings e ON e.chunk_id = c.id"
        ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            embedding_json = item.pop("embedding_json", None)
            if embedding_json:
                try:
                    item["embedding"] = json.loads(embedding_json)
                except ValueError:
                    item["embedding"] = None
            else:
                item["embedding"] = None
            results.append(item)
        return results


def save_chat(
    question: str,
    answer: str,
    sources: Iterable[dict],
    db_path: Optional[str] = None,
) -> int:
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO chat_history(question, answer, created_at) VALUES (?, ?, ?)",
            (question, answer, utc_now()),
        )
        chat_id = int(cursor.lastrowid)
        conn.executemany(
            "INSERT INTO chat_sources(chat_id, document_name, page_number) "
            "VALUES (?, ?, ?)",
            [
                (chat_id, source["file_name"], source.get("page_number"))
                for source in sources
                if source.get("file_name")
            ],
        )
        conn.commit()
        return chat_id


def get_history(db_path: Optional[str] = None) -> list[dict]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        chats = conn.execute(
            "SELECT id, question, answer, created_at "
            "FROM chat_history ORDER BY created_at DESC, id DESC"
        ).fetchall()
        history = []
        for chat in chats:
            sources = conn.execute(
                "SELECT document_name, page_number FROM chat_sources "
                "WHERE chat_id = ?",
                (chat["id"],),
            ).fetchall()
            item = dict(chat)
            item["sources"] = [dict(source) for source in sources]
            history.append(item)
        return history
