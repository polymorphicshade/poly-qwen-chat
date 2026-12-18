"""Chats, messages and attachments: one SQLite file and a folder of uploads."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    reasoning TEXT NOT NULL DEFAULT '',
    attachments TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'done',
    error TEXT,
    stats TEXT NOT NULL DEFAULT '{}',
    created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_chat ON messages(chat_id, id);
CREATE TABLE IF NOT EXISTS files (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL, type TEXT NOT NULL, size INTEGER NOT NULL, created REAL NOT NULL
);
"""
UNTITLED = "New chat"
DAY = 24 * 3600


class Store:
    def __init__(self, folder: Path):
        self.files_dir = folder / "files"
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(folder / "chats.db", check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript(SCHEMA)
        # Replies that were being written when the server last stopped.
        self._run("UPDATE messages SET status = 'stopped' WHERE status = 'running'")
        self._remove_unused_files(time.time() - DAY)

    def close(self) -> None:
        self._db.close()

    def _run(self, sql: str, *values: Any) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, values).fetchall()

    # ------------------------------------------------------------------ chats

    def chats(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._run("SELECT * FROM chats ORDER BY updated DESC")]

    def chat(self, chat_id: str) -> Optional[dict[str, Any]]:
        rows = self._run("SELECT * FROM chats WHERE id = ?", chat_id)
        return dict(rows[0]) if rows else None

    def create_chat(self, title: str = "") -> dict[str, Any]:
        chat_id, now = uuid.uuid4().hex[:12], time.time()
        self._run("INSERT INTO chats VALUES (?, ?, ?, ?)", chat_id, title.strip() or UNTITLED, now, now)
        return self.chat(chat_id)

    def rename_chat(self, chat_id: str, title: str) -> None:
        self._run("UPDATE chats SET title = ? WHERE id = ?", title, chat_id)

    def delete_chat(self, chat_id: str) -> None:
        files = {a["id"] for m in self.messages(chat_id) for a in m["attachments"]}
        self._run("DELETE FROM chats WHERE id = ?", chat_id)
        for file_id in files - self._used_files():
            self._remove_file(file_id)

    # ------------------------------------------------------------------ messages

    def messages(self, chat_id: str) -> list[dict[str, Any]]:
        return [_message(r) for r in self._run("SELECT * FROM messages WHERE chat_id = ? ORDER BY id", chat_id)]

    def add_message(self, chat_id: str, role: str, content: str = "", attachments: Optional[list[dict]] = None,
                    status: str = "done") -> dict[str, Any]:
        now = time.time()
        (row,) = self._run("INSERT INTO messages (chat_id, role, content, attachments, status, created) "
                           "VALUES (?, ?, ?, ?, ?, ?) RETURNING *",
                           chat_id, role, content, json.dumps(attachments or []), status, now)
        self._run("UPDATE chats SET updated = ? WHERE id = ?", now, chat_id)
        return _message(row)

    def finish_message(self, message: dict[str, Any]) -> None:
        self._run("UPDATE messages SET content = ?, reasoning = ?, status = ?, error = ?, stats = ? WHERE id = ?",
                  message["content"], message["reasoning"], message["status"], message["error"], json.dumps(message["stats"]),
                  message["id"])

    def delete_message(self, message_id: int) -> None:
        self._run("DELETE FROM messages WHERE id = ?", message_id)

    # ------------------------------------------------------------------ attachments

    def add_file(self, file_id: str, name: str, kind: str, media_type: str, size: int) -> dict[str, Any]:
        self._run("INSERT INTO files VALUES (?, ?, ?, ?, ?, ?)", file_id, name, kind, media_type, size, time.time())
        return self.file(file_id)

    def file(self, file_id: str) -> Optional[dict[str, Any]]:
        rows = self._run("SELECT id, name, kind, type, size FROM files WHERE id = ?", file_id)
        return dict(rows[0]) if rows else None

    def _used_files(self) -> set[str]:
        rows = self._run("SELECT attachments FROM messages WHERE attachments != '[]'")
        return {a["id"] for r in rows for a in json.loads(r["attachments"])}

    def _remove_file(self, file_id: str) -> None:
        self._run("DELETE FROM files WHERE id = ?", file_id)
        (self.files_dir / file_id).unlink(missing_ok=True)

    def _remove_unused_files(self, before: float) -> None:
        """Uploads that were never sent."""
        used = self._used_files()
        for row in self._run("SELECT id FROM files WHERE created < ?", before):
            if row["id"] not in used:
                self._remove_file(row["id"])


def _message(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row) | {"attachments": json.loads(row["attachments"]), "stats": json.loads(row["stats"])}


def title_from(text: str, attachments: list[dict]) -> str:
    """A chat's title: the start of its first message."""
    line = re.sub(r"\s+", " ", text).strip() or (attachments[0]["name"] if attachments else UNTITLED)
    return line if len(line) <= 60 else line[:60].rsplit(" ", 1)[0].rstrip(",.;:") + "…"
