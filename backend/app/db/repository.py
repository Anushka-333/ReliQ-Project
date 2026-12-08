"""ReliQ - Data Access Object (DAO) Repository for Persistence & Audit Logging."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.db.database import DB_PATH, get_db_connection, init_db


class DatabaseRepository:
    """Repository handling all SQLite persistence operations."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        init_db(self.db_path)


    def create_session(self, title: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Create a new chat conversation session."""
        sid = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        now = datetime.now(timezone.utc).isoformat()

        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO sessions (session_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?);
                """,
                (sid, title, now, now),
            )

        return {"session_id": sid, "title": title, "created_at": now, "updated_at": now}

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List all chat sessions ordered by latest update."""
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT session_id, title, created_at, updated_at
                FROM sessions
                ORDER BY updated_at DESC
                LIMIT ?;
                """,
                (limit,),
            )
            rows = cursor.fetchall()

        return [dict(row) for row in rows]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a specific session along with all its recorded query logs and evidence."""
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT session_id, title, created_at, updated_at FROM sessions WHERE session_id = ?;",
                (session_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None

            session_data = dict(row)

            # Retrieve queries in this session
            cursor.execute(
                """
                SELECT query_id, session_id, prompt, response, mode, model_name,
                       has_sufficient_evidence, retrieval_latency_ms, generation_latency_ms,
                       total_latency_ms, citations_json, created_at
                FROM query_logs
                WHERE session_id = ?
                ORDER BY created_at ASC;
                """,
                (session_id,),
            )
            queries = [dict(q) for q in cursor.fetchall()]

            # Fetch evidence chunks for each query
            for q in queries:
                q["has_sufficient_evidence"] = bool(q.get("has_sufficient_evidence", 1))
                q["citations"] = json.loads(q.get("citations_json", "[]"))
                cursor.execute(
                    """
                    SELECT chunk_id, title, source_reference, similarity_score, content_snippet
                    FROM retrieved_evidence_logs
                    WHERE query_id = ?
                    ORDER BY similarity_score DESC;
                    """,
                    (q["query_id"],),
                )
                q["retrieved_chunks"] = [dict(c) for c in cursor.fetchall()]

            session_data["queries"] = queries
            return session_data


    def delete_session(self, session_id: str) -> bool:
        """Delete a chat session and cascade delete all associated logs."""
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM sessions WHERE session_id = ?;", (session_id,))
            return cursor.rowcount > 0

    def log_query(
        self,
        prompt: str,
        response: str,
        mode: str,
        model_name: str,
        session_id: Optional[str] = None,
        has_sufficient_evidence: bool = True,
        retrieval_latency_ms: float = 0.0,
        generation_latency_ms: float = 0.0,
        total_latency_ms: float = 0.0,
        citations: Optional[List[str]] = None,
        retrieved_chunks: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Log a question answering interaction along with retrieved evidence."""
        query_id = f"qry_{uuid.uuid4().hex[:12]}"
        now = datetime.now(timezone.utc).isoformat()
        citations_json = json.dumps(citations or [])

        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()

            # Ensure session exists if specified, otherwise create default session
            if session_id:
                cursor.execute("SELECT session_id FROM sessions WHERE session_id = ?;", (session_id,))
                if not cursor.fetchone():
                    cursor.execute(
                        "INSERT INTO sessions (session_id, title, created_at, updated_at) VALUES (?, ?, ?, ?);",
                        (session_id, prompt[:40] + ("..." if len(prompt) > 40 else ""), now, now),
                    )
                else:
                    cursor.execute(
                        "UPDATE sessions SET updated_at = ? WHERE session_id = ?;",
                        (now, session_id),
                    )

            # Insert Query Log
            cursor.execute(
                """
                INSERT INTO query_logs (
                    query_id, session_id, prompt, response, mode, model_name,
                    has_sufficient_evidence, retrieval_latency_ms, generation_latency_ms,
                    total_latency_ms, citations_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    query_id,
                    session_id,
                    prompt,
                    response,
                    mode,
                    model_name,
                    1 if has_sufficient_evidence else 0,
                    retrieval_latency_ms,
                    generation_latency_ms,
                    total_latency_ms,
                    citations_json,
                    now,
                ),
            )

            # Insert Retrieved Evidence Chunks
            if retrieved_chunks:
                for chunk in retrieved_chunks:
                    cursor.execute(
                        """
                        INSERT INTO retrieved_evidence_logs (
                            query_id, chunk_id, title, source_reference, similarity_score, content_snippet, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            query_id,
                            chunk.get("chunk_id", "unknown"),
                            chunk.get("title", ""),
                            chunk.get("source_reference", ""),
                            float(chunk.get("similarity_score", 0.0)),
                            chunk.get("content", "")[:500],
                            now,
                        ),
                    )

        return query_id

    def list_queries(self, limit: int = 50, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """List recent queries with pagination and optional session filter."""
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            if session_id:
                cursor.execute(
                    """
                    SELECT query_id, session_id, prompt, response, mode, model_name,
                           has_sufficient_evidence, retrieval_latency_ms, generation_latency_ms,
                           total_latency_ms, citations_json, created_at
                    FROM query_logs
                    WHERE session_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?;
                    """,
                    (session_id, limit),
                )
            else:
                cursor.execute(
                    """
                    SELECT query_id, session_id, prompt, response, mode, model_name,
                           has_sufficient_evidence, retrieval_latency_ms, generation_latency_ms,
                           total_latency_ms, citations_json, created_at
                    FROM query_logs
                    ORDER BY created_at DESC
                    LIMIT ?;
                    """,
                    (limit,),
                )
            rows = cursor.fetchall()

        results = []
        for r in rows:
            d = dict(r)
            d["has_sufficient_evidence"] = bool(d.get("has_sufficient_evidence", 1))
            d["citations"] = json.loads(d.get("citations_json", "[]"))
            results.append(d)
        return results

    def add_user_feedback(
        self, query_id: str, rating: int, is_factual: bool = True, notes: str = ""
    ) -> Dict[str, Any]:
        """Record qualitative faculty evaluation feedback on generated response."""
        feedback_id = f"fb_{uuid.uuid4().hex[:12]}"
        now = datetime.now(timezone.utc).isoformat()

        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO user_feedback (feedback_id, query_id, rating, is_factual, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (feedback_id, query_id, rating, 1 if is_factual else 0, notes, now),
            )

        return {
            "feedback_id": feedback_id,
            "query_id": query_id,
            "rating": rating,
            "is_factual": is_factual,
            "notes": notes,
            "created_at": now,
        }

    def list_feedbacks(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List recent user/faculty feedback."""
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT feedback_id, query_id, rating, is_factual, notes, created_at
                FROM user_feedback
                ORDER BY created_at DESC
                LIMIT ?;
                """,
                (limit,),
            )
            rows = cursor.fetchall()

        feedbacks = []
        for r in rows:
            d = dict(r)
            d["is_factual"] = bool(d.get("is_factual", 1))
            feedbacks.append(d)
        return feedbacks



# Global singleton repository instance
repository = DatabaseRepository()
