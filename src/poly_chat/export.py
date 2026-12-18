"""Chats as files: Markdown to read, JSON with everything."""

from __future__ import annotations

import json
import re
import time
import zipfile
from pathlib import Path
from typing import Any

from .store import Store


def as_markdown(chat: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    """The conversation as it is shown, without the model's thoughts."""
    out = [f"# {' '.join(chat['title'].split())}", f"*{time.strftime('%Y-%m-%d %H:%M', time.localtime(chat['created']))}*"]
    for m in messages:
        out.append("## You" if m["role"] == "user" else "## Assistant")
        out += [f"*Attached: {a['name']}*" for a in m["attachments"]]
        for step in m["steps"]:
            out += [step["content"]] if step["content"] else []
            out.append("\n".join(f"> {_use(c)}" for c in step["calls"]))
        if m["content"]:
            out.append(m["content"].strip())
        if m["status"] in ("stopped", "error"):
            out.append("*(Stopped)*" if m["status"] == "stopped" else f"*(Failed: {' '.join((m['error'] or '').split())})*")
    return "\n\n".join(out) + "\n"


def _use(call: dict[str, Any]) -> str:
    try:
        values = json.loads(call["arguments"] or "{}").values()
    except (ValueError, AttributeError):
        values = [call["arguments"]]
    what = {"web_search": "Searched the web", "read_page": "Read", "calculate": "Calculated"}.get(call["name"], call["name"])
    result = f" = {call['result']}" if call["name"] == "calculate" and not call["error"] else " (failed)" if call["error"] else ""
    return f"{what}: {' '.join(' '.join(map(str, values)).split())}{result}"


def as_json(store: Store, chat: dict[str, Any]) -> dict[str, Any]:
    """Everything, including other versions of messages. ``current``: the ids of the messages that are shown."""
    return chat | {"current": [m["id"] for m in store.messages(chat["id"])], "messages": store.all_messages(chat["id"])}


def file_name(chat: dict[str, Any], extension: str) -> str:
    name = re.sub(r'[\x00-\x1f<>:"/\\|?*]+', " ", chat["title"])
    return f"{' '.join(name.split())[:80].strip(' .') or 'chat'}.{extension}"


def write_archive(store: Store, path: Path) -> None:
    """A zip with each chat as Markdown, and one JSON file with all of them."""
    used: set[str] = set()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        everything = []
        for chat in store.chats():
            name = file_name(chat, "md")
            if name.casefold() in used:
                name = f"{name[:-3]} ({chat['id']}).md"
            used.add(name.casefold())
            archive.writestr(name, as_markdown(chat, store.messages(chat["id"])))
            everything.append(as_json(store, chat))
        archive.writestr("chats.json", json.dumps({"chats": everything}, ensure_ascii=False, indent=1))
