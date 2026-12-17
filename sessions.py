"""Conversation storage for the service desk assistant (SQLite).

Each conversation belongs to the API key that started it (stored as the short client id from
security.py, never the key itself). Another key cannot read or continue it. Old conversations
expire, and each client can only keep a limited number.
"""
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).parent / "sessions.db"
DEFAULT_TTL_SECONDS = 24 * 60 * 60  # a conversation expires 24 hours after its last message
DEFAULT_MAX_PER_CLIENT = 20


def to_plain(history):
    """Turn a conversation into plain JSON-friendly data.

    Claude's replies hold SDK objects (text blocks and tool-use blocks), which can't be saved as
    JSON directly. Only the fields the API accepts back are kept.
    """
    plain = []
    for message in history:
        content = message["content"]
        if isinstance(content, str):
            plain.append({"role": message["role"], "content": content})
            continue
        blocks = []
        for block in content:
            if isinstance(block, dict):
                blocks.append(block)
            elif block.type == "text":
                blocks.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                blocks.append({"type": "tool_use", "id": block.id, "name": block.name, "input": block.input})
            elif block.type == "thinking":
                # The API expects thinking blocks back unchanged, signature included.
                blocks.append({"type": "thinking", "thinking": block.thinking, "signature": block.signature})
            elif block.type == "redacted_thinking":
                blocks.append({"type": "redacted_thinking", "data": block.data})
            else:
                raise ValueError(f"Cannot save a content block of type {block.type!r}")
        plain.append({"role": message["role"], "content": blocks})
    return plain


class SessionStore:
    def __init__(self, path=None, ttl_seconds=None, max_per_client=None, clock=time.time):
        self.path = Path(path or os.getenv("SESSIONS_DB") or DEFAULT_DB_PATH)
        self.ttl_seconds = ttl_seconds or int(os.getenv("SESSION_TTL_SECONDS", DEFAULT_TTL_SECONDS))
        self.max_per_client = max_per_client or int(os.getenv("MAX_SESSIONS_PER_CLIENT", DEFAULT_MAX_PER_CLIENT))
        self.clock = clock

    def _connect(self):
        connection = sqlite3.connect(self.path)
        connection.execute(
            """CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                client_id TEXT NOT NULL,
                history TEXT NOT NULL,
                updated_at REAL NOT NULL
            )"""
        )
        connection.execute("CREATE INDEX IF NOT EXISTS idx_sessions_client ON sessions (client_id)")
        return connection

    def purge_expired(self):
        """Delete conversations that have not been used within the time limit."""
        cutoff = self.clock() - self.ttl_seconds
        with closing(self._connect()) as connection, connection:
            connection.execute("DELETE FROM sessions WHERE updated_at < ?", (cutoff,))

    def load(self, session_id, client_id):
        """Return the saved conversation, or None if it is missing, expired or belongs to another client.

        All three cases look the same to the caller on purpose, so nobody can find out whether
        someone else's session id exists.
        """
        self.purge_expired()
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT history FROM sessions WHERE session_id = ? AND client_id = ?",
                (session_id, client_id),
            ).fetchone()
        return None if row is None else json.loads(row[0])

    def can_start_new(self, client_id):
        """False once this client already holds the maximum number of conversations."""
        self.purge_expired()
        with closing(self._connect()) as connection:
            (count,) = connection.execute(
                "SELECT COUNT(*) FROM sessions WHERE client_id = ?", (client_id,)
            ).fetchone()
        return count < self.max_per_client

    def save(self, session_id, client_id, history):
        """Create or update a conversation. A client can only overwrite its own sessions."""
        data = json.dumps(to_plain(history))
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """INSERT INTO sessions (session_id, client_id, history, updated_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(session_id) DO UPDATE SET history = excluded.history,
                       updated_at = excluded.updated_at
                   WHERE sessions.client_id = excluded.client_id""",
                (session_id, client_id, data, self.clock()),
            )

    def delete(self, session_id, client_id):
        """Delete one of the client's own conversations. Returns True if something was deleted."""
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "DELETE FROM sessions WHERE session_id = ? AND client_id = ?", (session_id, client_id)
            )
        return cursor.rowcount > 0