"""ReliQ - SQLite Database Connection & Schema Management.

Uses standard Python sqlite3 with Write-Ahead Logging (WAL) and foreign keys enabled
for zero external overhead and ACID-compliant local persistence on consumer hardware.
"""

import sqlite3
from pathlib import Path
from typing import Generator
from contextlib import contextmanager
WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
DB_DIR = WORKSPACE_ROOT / "data"
DB_PATH = DB_DIR / "reliq.db"



def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize database tables, indexes, and PRAGMA settings."""
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        cursor = conn.cursor()

        # 1. Sessions table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )

        # 2. Query Logs table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS query_logs (
                query_id TEXT PRIMARY KEY,
                session_id TEXT,
                prompt TEXT NOT NULL,
                response TEXT NOT NULL,
                mode TEXT NOT NULL,
                model_name TEXT NOT NULL,
                has_sufficient_evidence BOOLEAN DEFAULT 1,
                retrieval_latency_ms REAL DEFAULT 0.0,
                generation_latency_ms REAL DEFAULT 0.0,
                total_latency_ms REAL DEFAULT 0.0,
                citations_json TEXT DEFAULT '[]',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );
            """
        )

        # 3. Retrieved Evidence Logs table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS retrieved_evidence_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_id TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                title TEXT NOT NULL,
                source_reference TEXT NOT NULL,
                similarity_score REAL NOT NULL,
                content_snippet TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (query_id) REFERENCES query_logs(query_id) ON DELETE CASCADE
            );
            """
        )

        # 4. User Feedback table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS user_feedback (
                feedback_id TEXT PRIMARY KEY,
                query_id TEXT NOT NULL,
                rating INTEGER NOT NULL CHECK (rating >= 1 AND rating <= 5),
                is_factual BOOLEAN DEFAULT 1,
                notes TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (query_id) REFERENCES query_logs(query_id) ON DELETE CASCADE
            );
            """
        )

        # Create Indexes for fast lookup
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_query_logs_session ON query_logs(session_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_evidence_query ON retrieved_evidence_logs(query_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_feedback_query ON user_feedback(query_id);")

        conn.commit()


@contextmanager
def get_db_connection(db_path: Path = DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    """Context manager yielding an active SQLite connection configured with Row factory."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
