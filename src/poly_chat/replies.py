"""Writing replies: runs the model in the background and passes the text on to whoever is watching.

A reply belongs to the server, not to the request that asked for it: closing the page doesn't lose
it, and the page picks it up again when it is reopened.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Callable, NamedTuple, Optional

from .engine import Engine, EngineError
from .store import Store
from .tools import ToolError, Tools

# From the model card.
THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repeat_penalty": 1.0}
NOT_THINKING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repeat_penalty": 1.0}
PING_SECONDS = 15
MAX_ROUNDS = 12  # of tool use in one reply
SUMMARIZE = ("Summarize our conversation so far, because the messages above are about to be removed. You will continue from your summary "
             "alone. Keep what I asked for, the decisions and answers, and every name, number, address and piece of code that may "
             "still matter. Leave out pleasantries. Answer with the summary only, in the language of the conversation.")
TRIMMED = "(This result was removed to make room in the chat's context. Run the tool again if it is needed.)"


class Options(NamedTuple):
    """How a reply is written."""

    effort: str = "high"
    tools: bool = True
    utc_offset: Optional[int] = None  # of the reader's clock, in minutes; None: the server's clock


def build_request(messages: list[dict[str, Any]], effort: str, levels: Optional[list[str]] = None, system: str = "",
                  document: Callable[[str], list[dict[str, Any]]] = lambda _: [], vision: bool = True) -> dict[str, Any]:
    """The chat so far as a chat completions request. ``levels``: the efforts the model's template knows.
    ``document``: the parts of an attached document."""
    start = summarized_until(messages)
    if start:
        system = f"{system}\n\nThe start of this conversation was removed to make room. Summary of it:\n\n{messages[start]['summary']}".strip()
    out: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    for m in messages[start:]:
        if m["role"] == "assistant":
            for step in m.get("steps", []):
                out.append({"role": "assistant", "content": step["content"], "reasoning_content": step["reasoning"], "tool_calls": [
                    {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": _valid(c["arguments"])}} for c in step["calls"]]})
                out += [{"role": "tool", "tool_call_id": c["id"], "content": TRIMMED if c.get("trimmed") else c["result"] or ""}
                        for c in step["calls"]]
            if m["content"] or m["reasoning"]:  # not a reply that failed
                out.append({"role": "assistant", "content": m["content"], "reasoning_content": m["reasoning"]})
            continue
        parts: list[dict[str, Any]] = []
        for a in m["attachments"]:
            if a["kind"] == "document":
                parts += _document_parts(a["name"], document(a["id"]), vision)
            else:
                parts.append(_media_part("input_video" if a["kind"] == "video" else "image_url", a["id"]))
        if parts and m["content"]:
            parts.append({"type": "text", "text": m["content"]})
        out.append({"role": "user", "content": parts or m["content"]})
    body = {"messages": out, **(NOT_THINKING if effort == "off" else THINKING)}
    if effort == "off" or not levels or effort in levels:  # a template can reject levels it doesn't know
        body["reasoning_effort"] = effort
    return body


def _valid(arguments: str) -> str:
    """A tool call's arguments for the history. The server rejects a chat with any that the model wrote wrong."""
    try:
        return arguments if isinstance(json.loads(arguments), dict) else "{}"
    except ValueError:
        return "{}"


def _media_part(kind: str, file_id: str) -> dict[str, Any]:
    return {"type": kind, kind: {"url": f"file://{file_id}"}}  # relative to --media-path


def _document_parts(name: str, contents: list[dict[str, Any]], vision: bool) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = [{"type": "text", "text": f'<document name="{name}">\n'}]
    for part in [*contents, {"text": "\n</document>\n"}]:
        if "image" in part and vision:
            parts.append(_media_part("image_url", part["image"]))
            continue
        text = part.get("text", "(This page is a scan, and this model can't look at pictures.)")
        if parts[-1]["type"] == "text":
            parts[-1]["text"] += text
        else:
            parts.append({"type": "text", "text": text})
    return parts


def summarized_until(messages: list[dict[str, Any]]) -> int:
    """Where the part of a chat starts that the model still gets word for word."""
    return next((i for i in range(len(messages) - 1, 0, -1) if messages[i].get("summary")), 0)


class Reply:
    def __init__(self, store: Store, engine: Engine, tools: Tools, chat_id: str, options: Options):
        self.store, self.engine, self.tools, self.options = store, engine, tools, options
        self.history = store.messages(chat_id)
        preset = store.preset(store.chat(chat_id)["preset_id"])
        self.instructions = preset["text"] if preset else ""
        self.message = store.add_message(chat_id, "assistant", status="running")
        self.finished = asyncio.Event()
        self._watchers: set[asyncio.Queue] = set()
        self._status = ""
        self._seconds = 0.0  # spent writing, over all rounds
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
        for number in range(MAX_ROUNDS + 1):
            body = await self._fitting_request()
            if "tools" in body and number == MAX_ROUNDS:
                body["tool_choice"] = "none"  # time to answer
            calls = await self._round(body)
            if not calls:
                return
            await self._use_tools(calls)

    async def _round(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        """One answer from the model: text, or the tools it wants to use."""
        calls: dict[int, dict[str, Any]] = {}
        stats = self.message["stats"]
        async for chunk in self.engine.stream(body):
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                self._add("reasoning", delta.get("reasoning_content") or delta.get("reasoning"))
                self._add("content", delta.get("content"))
                for part in delta.get("tool_calls") or []:
                    self._set_status("Preparing to use a tool…")
                    call = calls.setdefault(part.get("index") or 0, {"id": "", "name": "", "arguments": ""})
                    function = part.get("function") or {}
                    call["id"] = call["id"] or part.get("id") or ""
                    call["name"] += function.get("name") or ""
                    call["arguments"] += function.get("arguments") or ""
                if choice.get("finish_reason") == "length":
                    stats["cut_off"] = True
            if timings := chunk.get("timings"):
                count = timings.get("predicted_n") or 0
                self._seconds += count / (timings.get("predicted_per_second") or 1e9)
                stats["tokens"] = stats.get("tokens", 0) + count
                stats["tokens_per_second"] = round(stats["tokens"] / self._seconds, 1) if self._seconds else 0
                stats["context_used"] = sum(timings.get(k) or 0 for k in ("prompt_n", "cache_n", "predicted_n"))
        self._set_status("")
        return [calls[i] for i in sorted(calls)] if body.get("tools") else []

    async def _use_tools(self, calls: list[dict[str, Any]]) -> None:
        """Runs the tools. What was written up to here becomes a step of the reply, and its text starts over."""
        before = sum(len(s["calls"]) for s in self.message["steps"])
        calls = [c | {"id": c["id"] or f"call_{before + i}", "result": None, "error": False} for i, c in enumerate(calls)]
        step = {"reasoning": self.message["reasoning"], "content": self.message["content"], "calls": calls}
        self.message["steps"] = [*self.message["steps"], step]  # a new list: viewers may hold the old one
        self.message |= {"reasoning": "", "content": ""}
        self._send({"type": "step", "step": step | {"calls": [dict(c) for c in calls]}})

        async def use(call: dict[str, Any]) -> None:
            try:
                call["result"] = await self.tools.run(call["name"], call["arguments"])
            except ToolError as e:
                call |= {"result": f"Error: {e}", "error": True}
            self._send({"type": "tool", "call": dict(call)})

        await asyncio.gather(*map(use, calls))

    # ------------------------------------------------------------------ making it fit

    def _system(self) -> str:
        if not self._offers_tools():
            return self.instructions
        offset = self.options.utc_offset
        now = datetime.now().astimezone() if offset is None else datetime.now(timezone(timedelta(minutes=offset)))
        return f"{self.instructions}\n\nToday is {now:%A}, {now.day} {now:%B %Y}.".strip()

    def _offers_tools(self) -> bool:
        caps = self.engine.props.get("chat_template_caps") or {}
        return self.options.tools and caps.get("supports_tools", True) and caps.get("supports_tool_calls", True)

    def _request(self, messages: list[dict[str, Any]], effort: str) -> dict[str, Any]:
        props = self.engine.props
        levels = (props.get("chat_template_caps") or {}).get("reasoning_effort_levels")
        body = build_request(messages, effort, levels, self._system(), self.store.document, bool((props.get("modalities") or {}).get("vision")))
        return body | ({"tools": self.tools.definitions()} if self._offers_tools() else {})

    async def _fitting_request(self) -> dict[str, Any]:
        """The next request to the model. Near the end of the context, the oldest messages are summarized first."""
        context = self.engine.context
        limit = context - min(context // 4, 16384)  # leaves room for the reply

        async def request() -> tuple[dict[str, Any], int]:
            body = self._request([*self.history, self.message], self.options.effort)
            size = self._rough_size()
            return body, size if size <= limit else await self.engine.count_tokens(body) or size

        body, size = await request()
        if size > limit and await self._summarize(context):
            body, size = await request()
        # Still too much: this reply's own tool results, oldest first, but not those it hasn't seen yet.
        for call in [c for step in self.message["steps"][:-1] for c in step["calls"] if not c.get("trimmed")]:
            if size <= limit:
                break
            call["trimmed"] = True
            self.message["stats"].pop("context_used", None)  # no longer true
            body, size = await request()
        return body

    def _rough_size(self) -> int:
        """The next request's tokens, rather too many than too few. Cheap: counts only what is new since the last reply."""
        size = 0
        messages = [*self.history, self.message]
        start = summarized_until(messages)
        for m in reversed(messages[start:]):
            used = m["stats"].get("context_used")
            if used and m["status"] in ("done", "running"):
                # A running reply's last results came after the count.
                return size + used + (sum(_weight(c["result"]) for c in m["steps"][-1]["calls"]) if m["status"] == "running" and m["steps"] else 0)
            size += self._message_size(m)
        return size + _weight(self._system()) + _weight(messages[start].get("summary")) + 1500 * self._offers_tools()

    def _message_size(self, m: dict[str, Any]) -> int:
        size = 10 + _weight(m["content"]) + _weight(m["reasoning"])
        for step in m["steps"]:
            size += _weight(step["content"]) + _weight(step["reasoning"])
            size += sum(_weight(c["arguments"]) + _weight(None if c.get("trimmed") else c["result"]) for c in step["calls"])
        for a in m["attachments"]:
            parts = self.store.document(a["id"]) if a["kind"] == "document" else [{a["kind"]: a["id"]}]
            size += sum(_weight(p["text"]) if "text" in p else 20000 if "video" in p else 4000 for p in parts)
        return size

    async def _summarize(self, context: int) -> bool:
        """Replaces the older messages with a summary, for the model only: the chat keeps them. False: there are none."""
        start = summarized_until(self.history)
        turns = [i for i, m in enumerate(self.history) if i > start and m["role"] == "user"]
        if not turns:
            return False
        # Keeps the last message, and what came before it as far as it takes up less than a third of the context.
        keep = turns[-1]
        for i in reversed(turns):
            if sum(map(self._message_size, self.history[i:])) > context // 3:
                break
            keep = i
        self._set_status("Summarizing the start of the chat…")
        room = min(2048, context // 8)
        while (start := summarized_until(self.history)) < keep:
            # As many messages at once as fit. They were just read, so the model still has them in its cache.
            for end in [i for i in reversed(turns) if start < i <= keep]:
                body = self._request(self.history[:end], "off")
                body["messages"].append({"role": "user", "content": SUMMARIZE})
                if (await self.engine.count_tokens(body) or 0) + room <= context:
                    break
            else:  # a single message is too long already, so only its beginning counts
                end = next(i for i in turns if i > start)
                text = "\n\n".join(f"{m['role']}: {m['content']}" for m in self.history[start:end])
                earlier = self.history[start].get("summary") or ""
                body = build_request([], "off", system=self.instructions)
                body["messages"].append({"role": "user", "content": f"{earlier}\n\n{text}"[:context // 2] + f"\n\n{SUMMARIZE}"})
            if "tools" in body:
                body["tool_choice"] = "none"
            pieces = [(choice.get("delta") or {}).get("content") or ""
                      async for chunk in self.engine.stream(body | {"max_tokens": room}) for choice in chunk.get("choices") or []]
            summary = "".join(pieces).strip() or "(no summary)"
            self.history[end]["summary"] = summary
            self.store.set_summary(self.history[end]["id"], summary)
        self._set_status("")
        return True

    # ------------------------------------------------------------------

    def _check_attachments(self) -> None:
        can = self.engine.props.get("modalities") or {}
        kinds = {a["kind"] for m in self.history for a in m["attachments"]} - {"document"}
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
        for call in [c for step in self.message["steps"] for c in step["calls"] if c["result"] is None]:
            call |= {"result": "Error: stopped before it was done", "error": True}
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


def _weight(text: Optional[str]) -> int:
    """More tokens than the text can have in practice."""
    return len((text or "").encode("utf-8", "replace")) // 2


class Replies:
    """The replies being written, at most one per chat."""

    def __init__(self, store: Store, engine: Engine, tools: Tools):
        self.store, self.engine, self.tools = store, engine, tools
        self.running: dict[str, Reply] = {}

    def start(self, chat_id: str, options: Options) -> Reply:
        reply = self.running[chat_id] = Reply(self.store, self.engine, self.tools, chat_id, options)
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
