"""Writing replies: runs the model in the background and passes the text on to whoever is watching.

A reply belongs to the server, not to the request that asked for it: closing the page doesn't lose
it, and the page picks it up again when it is reopened.
"""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Optional

from .engine import Engine, EngineError
from .store import Store

# From the model card.
THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repeat_penalty": 1.0}
NOT_THINKING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repeat_penalty": 1.0}
PING_SECONDS = 15


def build_request(messages: list[dict[str, Any]], effort: str, levels: Optional[list[str]] = None) -> dict[str, Any]:
    """The chat so far as a chat completions request. ``levels``: the efforts the model's template knows."""
    out = []
    for m in messages:
        if m["role"] == "assistant":
            if m["content"] or m["reasoning"]:  # not a reply that failed
                out.append({"role": "assistant", "content": m["content"], "reasoning_content": m["reasoning"]})
            continue
        parts = []
        for a in m["attachments"]:
            kind = "input_video" if a["kind"] == "video" else "image_url"
            parts.append({"type": kind, kind: {"url": f"file://{a['id']}"}})  # relative to --media-path
        if parts and m["content"]:
            parts.append({"type": "text", "text": m["content"]})
        out.append({"role": "user", "content": parts or m["content"]})
    body = {"messages": out, **(NOT_THINKING if effort == "off" else THINKING)}
    if effort == "off" or not levels or effort in levels:  # a template can reject levels it doesn't know
        body["reasoning_effort"] = effort
    return body


class Reply:
    def __init__(self, store: Store, engine: Engine, chat_id: str, effort: str):
        self.store, self.engine, self.effort = store, engine, effort
        self.history = store.messages(chat_id)
        self.message = store.add_message(chat_id, "assistant", status="running")
        self.finished = asyncio.Event()
        self._watchers: set[asyncio.Queue] = set()
        self._status = ""
        release = engine.hold()
        self.task = asyncio.create_task(self._write())
        # Callbacks, because they also run if the task is cancelled before its first step.
        self.task.add_done_callback(release)
        self.task.add_done_callback(self._finish)

    async def _write(self) -> None:
        starting = asyncio.create_task(self.engine.ensure())
        try:
            while not (await asyncio.wait({starting}, timeout=0.5))[0]:
                self._set_status(self.engine.status_text())
            starting.result()
        finally:
            if not starting.done():
                starting.cancel()
                await asyncio.wait({starting})
        self._set_status("")
        self._check_attachments()
        levels = (self.engine.props.get("chat_template_caps") or {}).get("reasoning_effort_levels")
        async for chunk in self.engine.stream(build_request(self.history, self.effort, levels)):
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                self._add("reasoning", delta.get("reasoning_content") or delta.get("reasoning"))
                self._add("content", delta.get("content"))
                if choice.get("finish_reason") == "length":
                    self.message["stats"]["cut_off"] = True
            if timings := chunk.get("timings"):
                self.message["stats"] |= {
                    "tokens": timings.get("predicted_n"),
                    "tokens_per_second": round(timings.get("predicted_per_second") or 0, 1),
                    "context_used": sum(timings.get(k) or 0 for k in ("prompt_n", "cache_n", "predicted_n")),
                }

    def _check_attachments(self) -> None:
        can = self.engine.props.get("modalities") or {}
        kinds = {a["kind"] for m in self.history for a in m["attachments"]}
        if kinds and not can.get("vision"):
            raise EngineError("This model can't look at attachments: no mmproj file (its vision part) was found with it.")
        if "video" in kinds and not can.get("video"):
            raise EngineError("This model can look at images but not at videos.")

    def _finish(self, task: asyncio.Task) -> None:
        status, error = "done", None
        if task.cancelled():
            status = "stopped"
        elif e := task.exception():
            status, error = "error", str(e) if isinstance(e, EngineError) else f"{type(e).__name__}: {e}"
            print(f"Reply failed: {error}", flush=True)
        self.message |= {"status": status, "error": error}
        self.store.finish_message(self.message)
        self.finished.set()
        self._send({"type": "done", "message": self.message})

    # ------------------------------------------------------------------ watching

    def _send(self, event: dict[str, Any]) -> None:
        for queue in self._watchers:
            queue.put_nowait(event)

    def _add(self, field: str, text: Optional[str]) -> None:
        if text:
            self.message[field] += text
            self._send({"type": field, "text": text})

    def _set_status(self, text: str) -> None:
        if text != self._status:
            self._status = text
            self._send({"type": "status", "text": text})

    async def events(self) -> AsyncIterator[Optional[dict[str, Any]]]:
        """What has been written so far, then the rest as it comes. None: nothing new, but still working."""
        queue: asyncio.Queue = asyncio.Queue()
        self._watchers.add(queue)
        # Copied now: whatever is added while this is being sent is already in the queue.
        start = {"type": "start", "message": dict(self.message), "status": self._status}
        finished = self.finished.is_set()
        try:
            yield start
            if finished:
                yield {"type": "done", "message": self.message}
                return
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), PING_SECONDS)
                except asyncio.TimeoutError:
                    yield None
                    continue
                yield event
                if event["type"] == "done":
                    return
        finally:
            self._watchers.discard(queue)


class Replies:
    """The replies being written, at most one per chat."""

    def __init__(self, store: Store, engine: Engine):
        self.store, self.engine = store, engine
        self.running: dict[str, Reply] = {}

    def start(self, chat_id: str, effort: str) -> Reply:
        reply = self.running[chat_id] = Reply(self.store, self.engine, chat_id, effort)
        reply.task.add_done_callback(lambda _: self.running.pop(chat_id))
        return reply

    async def stop(self, chat_id: str) -> Optional[dict[str, Any]]:
        """Cuts a reply short. What has been written is kept."""
        reply = self.running.get(chat_id)
        if reply is None:
            return None
        reply.task.cancel()
        await reply.finished.wait()
        return reply.message

    async def close(self) -> None:
        for chat_id in list(self.running):
            await self.stop(chat_id)
