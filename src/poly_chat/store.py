"""Chats, messages, presets, settings and attachments: one SQLite file and a folder of uploads.

The messages of a chat form a tree. Editing a message or regenerating a reply adds another child to the
same parent, so the old version and everything after it stay. The chat remembers its newest message (its
leaf), and the conversation is the path from there back to the first message.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

# The first version's tables. Changes go in MIGRATIONS, which new databases run through as well.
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
# PRAGMA user_version counts how many of these a database has had.
MIGRATIONS = ["""
ALTER TABLE messages ADD COLUMN parent_id INTEGER;
ALTER TABLE messages ADD COLUMN steps TEXT NOT NULL DEFAULT '[]';
ALTER TABLE messages ADD COLUMN summary TEXT NOT NULL DEFAULT '';
UPDATE messages SET parent_id = (SELECT max(p.id) FROM messages p WHERE p.chat_id = messages.chat_id AND p.id < messages.id);
CREATE TABLE presets (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, text TEXT NOT NULL);
INSERT INTO presets (name, text) VALUES
    ('Coder', 'You are an experienced software engineer. Answer with working code first and keep explanations short. Point out mistakes and risks in code you are shown, and say so when you are not sure.'),
    ('Translator', 'You are a translator. Translate every message into English, or into the language the user asks for. Answer with the translation only, and keep the tone and the formatting of the original.');
ALTER TABLE chats ADD COLUMN leaf_id INTEGER;
ALTER TABLE chats ADD COLUMN preset_id INTEGER REFERENCES presets(id) ON DELETE SET NULL;
UPDATE chats SET leaf_id = (SELECT max(id) FROM messages WHERE chat_id = chats.id);
ALTER TABLE files ADD COLUMN parts TEXT NOT NULL DEFAULT '[]';
ALTER TABLE files ADD COLUMN note TEXT NOT NULL DEFAULT '';
CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""]
UNTITLED = "New chat"
DAY = 24 * 3600


class Store:
    def __init__(self, folder: Path):
        self.files_dir = folder / "files"
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(folder / "chats.db", check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.create_function("fold", 1, str.casefold, deterministic=True)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript(SCHEMA)
        self._migrate()
        # Replies that were being written when the server last stopped.
        self._run("UPDATE messages SET status = 'stopped' WHERE status = 'running'")
        self._remove_unused_files(time.time() - DAY)

    def _migrate(self) -> None:
        done = self._db.execute("PRAGMA user_version").fetchone()[0]
        for number, script in enumerate(MIGRATIONS[done:], done + 1):
            try:
                self._db.executescript(f"BEGIN; {script} PRAGMA user_version = {number}; COMMIT;")
            except sqlite3.Error:
                if self._db.in_transaction:
                    self._db.execute("ROLLBACK")
                raise

    def close(self) -> None:
        self._db.close()

    def _run(self, sql: str, *values: Any) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, values).fetchall()

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        with self._lock:
            self._db.execute("BEGIN")
            try:
                yield
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    # ------------------------------------------------------------------ chats

    def chats(self) -> list[dict[str, Any]]:
        return [_chat(r) for r in self._run("SELECT * FROM chats ORDER BY updated DESC")]

    def chat(self, chat_id: str) -> Optional[dict[str, Any]]:
        rows = self._run("SELECT * FROM chats WHERE id = ?", chat_id)
        return _chat(rows[0]) if rows else None

    def create_chat(self, title: str = "", preset_id: Optional[int] = None) -> dict[str, Any]:
        chat_id, now = uuid.uuid4().hex[:12], time.time()
        self._run("INSERT INTO chats (id, title, created, updated, preset_id) VALUES (?, ?, ?, ?, ?)",
                  chat_id, title.strip() or UNTITLED, now, now, preset_id)
        return self.chat(chat_id)

    def rename_chat(self, chat_id: str, title: str) -> None:
        self._run("UPDATE chats SET title = ? WHERE id = ?", title, chat_id)

    def set_chat_preset(self, chat_id: str, preset_id: Optional[int]) -> None:
        self._run("UPDATE chats SET preset_id = ? WHERE id = ?", preset_id, chat_id)

    def delete_chat(self, chat_id: str) -> None:
        files = {a["id"] for m in self.all_messages(chat_id) for a in m["attachments"]}
        self._run("DELETE FROM chats WHERE id = ?", chat_id)
        for file_id in files - self._used_files():
            self._remove_file(file_id)

    def search(self, query: str) -> list[dict[str, Any]]:
        """The chats with every word of the query in their title or in one of their messages, with that message."""
        words = query.casefold().split()
        if not words:
            return self.chats()
        found: dict[str, dict[str, Any]] = {}
        where = " AND ".join(["instr(fold(content), ?)"] * len(words))
        for row in self._run(f"SELECT id, chat_id, content FROM messages WHERE {where} ORDER BY id DESC", *words):
            found.setdefault(row["chat_id"], {"message_id": row["id"], "snippet": _snippet(row["content"], words[0])})
        return [c | {"match": found.get(c["id"])} for c in self.chats()
                if c["id"] in found or all(w in c["title"].casefold() for w in words)]

    # ------------------------------------------------------------------ messages

    def all_messages(self, chat_id: str) -> list[dict[str, Any]]:
        """Every version of every message, oldest first."""
        messages = [_message(r) for r in self._run("SELECT * FROM messages WHERE chat_id = ? ORDER BY id", chat_id)]
        children: dict[Optional[int], list[int]] = {}
        for m in messages:
            children.setdefault(m["parent_id"], []).append(m["id"])
        return [m | {"versions": children[m["parent_id"]]} for m in messages]

    def messages(self, chat_id: str) -> list[dict[str, Any]]:
        """The conversation: one version of each message, first to last."""
        rows = self._run("SELECT leaf_id FROM chats WHERE id = ?", chat_id)
        by_id, at, path = {m["id"]: m for m in self.all_messages(chat_id)}, rows[0]["leaf_id"] if rows else None, []
        while at in by_id:
            path.append(by_id[at])
            at = by_id[at]["parent_id"]
        return path[::-1]

    def message(self, chat_id: str, message_id: int) -> Optional[dict[str, Any]]:
        rows = self._run("SELECT * FROM messages WHERE id = ? AND chat_id = ?", message_id, chat_id)
        return _message(rows[0]) if rows else None

    def add_message(self, chat_id: str, role: str, content: str = "", attachments: Optional[list[dict]] = None,
                    status: str = "done", summary: str = "") -> dict[str, Any]:
        """Continues the conversation."""
        now = time.time()
        with self._transaction():
            (row,) = self._run("INSERT INTO messages (chat_id, parent_id, role, content, attachments, status, summary, created) "
                               "VALUES (?, (SELECT leaf_id FROM chats WHERE id = ?), ?, ?, ?, ?, ?, ?) RETURNING *",
                               chat_id, chat_id, role, content, json.dumps(attachments or []), status, summary, now)
            self._run("UPDATE chats SET updated = ?, leaf_id = ? WHERE id = ?", now, row["id"], chat_id)
            versions = self._run("SELECT id FROM messages WHERE chat_id = ? AND parent_id IS ? ORDER BY id", chat_id, row["parent_id"])
        return _message(row) | {"versions": [v["id"] for v in versions]}

    def finish_message(self, message: dict[str, Any]) -> None:
        self._run("UPDATE messages SET content = ?, reasoning = ?, steps = ?, status = ?, error = ?, stats = ? WHERE id = ?",
                  message["content"], message["reasoning"], json.dumps(message["steps"]), message["status"], message["error"],
                  json.dumps(message["stats"]), message["id"])

    def set_summary(self, message_id: int, summary: str) -> None:
        """What was said before this message, for when that no longer fits in the model's context."""
        self._run("UPDATE messages SET summary = ? WHERE id = ?", summary, message_id)

    def rewind(self, chat_id: str, message: dict[str, Any], forget: bool = False) -> None:
        """Goes back to just before a message, so that the next one becomes another version of it.
        ``forget``: deletes the message, which must be the last one."""
        with self._transaction():
            self._run("UPDATE chats SET leaf_id = ? WHERE id = ?", message["parent_id"], chat_id)
            if forget:
                self._run("DELETE FROM messages WHERE id = ?", message["id"])

    def show_version(self, chat_id: str, message_id: int) -> None:
        """Makes the conversation go through this message, and on to the newest messages after it."""
        after: dict[Optional[int], int] = {m["parent_id"]: m["id"] for m in self.all_messages(chat_id)}
        while message_id in after:
            message_id = after[message_id]
        self._run("UPDATE chats SET leaf_id = ? WHERE id = ?", message_id, chat_id)

    # ------------------------------------------------------------------ presets and settings

    def presets(self) -> list[dict[str, Any]]:
        default = self.setting("default_preset")
        return [dict(r) | {"default": str(r["id"]) == default} for r in self._run("SELECT * FROM presets ORDER BY name COLLATE NOCASE, id")]

    def preset(self, preset_id: Optional[int]) -> Optional[dict[str, Any]]:
        return next((p for p in self.presets() if p["id"] == preset_id), None)

    def save_preset(self, name: str, text: str, preset_id: Optional[int] = None) -> int:
        """Adds a preset, or changes an existing one."""
        if preset_id is None:
            return self._run("INSERT INTO presets (name, text) VALUES (?, ?) RETURNING id", name, text)[0]["id"]
        self._run("UPDATE presets SET name = ?, text = ? WHERE id = ?", name, text, preset_id)
        return preset_id

    def delete_preset(self, preset_id: int) -> None:
        self._run("DELETE FROM presets WHERE id = ?", preset_id)

    def setting(self, key: str) -> Optional[str]:
        rows = self._run("SELECT value FROM settings WHERE key = ?", key)
        return rows[0]["value"] if rows else None

    def set_setting(self, key: str, value: Optional[str]) -> None:
        if value is None:
            self._run("DELETE FROM settings WHERE key = ?", key)
        else:
            self._run("INSERT INTO settings VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value", key, value)

    # ------------------------------------------------------------------ attachments

    def add_file(self, file_id: str, name: str, kind: str, media_type: str, size: int, parts: Optional[list[dict]] = None,
                 note: str = "") -> dict[str, Any]:
        self._run("INSERT INTO files (id, name, kind, type, size, created, parts, note) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                  file_id, name, kind, media_type, size, time.time(), json.dumps(parts or []), note)
        return self.file(file_id)

    def file(self, file_id: str) -> Optional[dict[str, Any]]:
        rows = self._run("SELECT id, name, kind, type, size, note FROM files WHERE id = ?", file_id)
        return dict(rows[0]) if rows else None

    def document(self, file_id: str) -> list[dict[str, Any]]:
        """A document's contents: {"text": ...} and, for scanned pages, {"image": file name}."""
        rows = self._run("SELECT parts FROM files WHERE id = ?", file_id)
        return json.loads(rows[0]["parts"]) if rows else []

    def _used_files(self) -> set[str]:
        rows = self._run("SELECT attachments FROM messages WHERE attachments != '[]'")
        return {a["id"] for r in rows for a in json.loads(r["attachments"])}

    def _remove_file(self, file_id: str) -> None:
        for part in self.document(file_id):
            if "image" in part:
                (self.files_dir / part["image"]).unlink(missing_ok=True)
        self._run("DELETE FROM files WHERE id = ?", file_id)
        (self.files_dir / file_id).unlink(missing_ok=True)

    def _remove_unused_files(self, before: float) -> None:
        """Uploads that were never sent."""
        used = self._used_files()
        for row in self._run("SELECT id FROM files WHERE created < ?", before):
            if row["id"] not in used:
                self._remove_file(row["id"])


def _chat(row: sqlite3.Row) -> dict[str, Any]:
    return {k: row[k] for k in row.keys() if k != "leaf_id"}


def _message(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row) | {k: json.loads(row[k]) for k in ("attachments", "stats", "steps")}


def _snippet(text: str, word: str) -> str:
    """The text around a word, on one line."""
    text = re.sub(r"\s+", " ", text)
    found = re.search(re.escape(word), text, re.IGNORECASE)
    start = max(0, (found.start() if found else 0) - 30)
    return ("…" if start else "") + text[start:start + 110].strip() + ("…" if start + 110 < len(text) else "")


def title_from(text: str, attachments: list[dict]) -> str:
    """A chat's title: the start of its first message."""
    line = re.sub(r"\s+", " ", text).strip() or (attachments[0]["name"] if attachments else UNTITLED)
    return line if len(line) <= 60 else line[:60].rsplit(" ", 1)[0].rstrip(",.;:") + "…"
