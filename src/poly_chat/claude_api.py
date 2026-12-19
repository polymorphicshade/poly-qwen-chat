"""Anthropic's Messages API, so that Claude Code and other programs made for Claude can use the model.

llama-server has this API too, and does the translation to and from the model. What is here makes up for
what it leaves out: it ignores some fields, loses documents, puts text before the tool results that came
with it, and reports errors in a form of its own. It also doesn't have the one tool that Anthropic's servers
run themselves and Claude Code relies on: web search. Here, SearXNG does that.
"""

from __future__ import annotations

import base64
import json
import tempfile
import uuid
from contextlib import aclosing
from functools import lru_cache
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

import httpx

from .documents import DocumentError, read_document
from .engine import error_message, sse_lines
from .tools import WEB_SEARCH, Found, TooManySearches, ToolError

# Passed on as they are. Anything else that isn't handled below is for Anthropic's servers, e.g. cache_control.
PLAIN = ("max_tokens", "stop_sequences", "stream", "temperature", "top_k", "top_p", "chat_template_kwargs")
# What to use instead of a level of effort that the model doesn't have.
NEAREST = {"medium": ("high", "low"), "xhigh": ("high",), "max": ("xhigh", "high")}
ERROR_TYPES = {400: "invalid_request_error", 404: "not_found_error", 413: "request_too_large", 429: "rate_limit_error"}
PING = {"type": "ping"}
SEARCH = "web_search"
SEARCH_TOOL = {"name": SEARCH, "input_schema": WEB_SEARCH["function"]["parameters"], "description":
               "Search the web. Returns titles, addresses and short extracts. Link to the pages you used in your answer."}
MAX_ROUNDS = 12  # of searching in one answer
OURS = "searxng:"  # starts what a search result has for the model

Block = dict[str, Any]


Find = Callable[..., Awaitable[Found]]  # (query, time range, allowed sites, blocked sites)


class RequestError(Exception):
    """The request can't be answered. The message is for the caller."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------------------- the request


def to_llama(body: dict[str, Any], levels: Optional[list[str]], max_document: int) -> dict[str, Any]:
    """The request as llama-server handles it right. ``levels``: the efforts the model's template knows.
    ``max_document``: the longest document, in tokens."""
    out: dict[str, Any] = {key: body[key] for key in PLAIN if body.get(key) is not None}
    extra = dict(body.get("extra_params") or {})  # fields that llama-server adds to the translated request
    out["messages"] = _messages(body["messages"], max_document)
    system = _system(body.get("system"))

    tools = _tools(body.get("tools") or [], body["messages"])
    choice = body.get("tool_choice") or {}
    if choice.get("type") == "none":
        extra["tool_choice"] = "none"
    elif choice:
        out["tool_choice"] = choice
    if choice.get("disable_parallel_tool_use"):
        extra["parallel_tool_calls"] = False
    if tools:
        out["tools"] = tools

    config = body.get("output_config") or {}
    answer = config.get("format") or body.get("output_format") or {}
    if answer.get("type") == "json_schema":
        schema = answer.get("schema") or {}
        if tools and choice.get("type") != "none":  # llama.cpp can't enforce a schema next to tools
            system += f"\n\nYour final answer must be JSON only, without a code block, matching this schema:\n{json.dumps(schema)}"
        else:
            extra["response_format"] = {"type": "json_schema", "json_schema": {"schema": schema}}

    if effort := _effort(body, levels):
        out["output_config"] = {"effort": effort}
    if (body.get("thinking") or {}).get("type") == "enabled":
        out["thinking"] = body["thinking"]  # with its budget
    if system.strip():
        out["system"] = system.strip()
    if extra:
        out["extra_params"] = extra
    return out


def _effort(body: dict[str, Any], levels: Optional[list[str]]) -> Optional[str]:
    """How much to think. None: the model has no such setting."""
    wanted = (body.get("output_config") or {}).get("effort")
    for m in body["messages"]:  # it can also change on the way
        if m.get("role") == "system":
            wanted = (m.get("output_config") or {}).get("effort") or wanted
    thinking = (body.get("thinking") or {}).get("type")
    if thinking in ("disabled", "between_tools") or not (thinking or wanted):
        return "off"
    wanted = wanted or "high"
    return next((level for level in (wanted, *NEAREST.get(wanted, ())) if not levels or level in levels), None)


def _system(system: Any) -> str:
    blocks = [{"text": system}] if isinstance(system, str) else system or []
    # Claude Code's first block only identifies it to Anthropic. It differs between conversations, so with
    # it none of them could reuse what llama.cpp has kept of the long instructions that follow.
    return "\n\n".join(b["text"] for b in blocks if b.get("text") and not b["text"].startswith("x-anthropic-billing-header:"))


def is_search(tool: Block) -> bool:
    return str(tool.get("type")).startswith("web_search_")


def _tools(tools: list[Block], messages: list[Block]) -> list[Block]:
    found = {part.get("tool_name") for m in messages if isinstance(m.get("content"), list) for block in m["content"]
             if block.get("type") == "tool_result" and isinstance(block.get("content"), list)
             for part in block["content"] if part.get("type") == "tool_reference"}
    out = []
    for i, tool in enumerate(tools):
        if is_search(tool):
            out.append(SEARCH_TOOL)
            continue
        if tool.get("type") not in (None, "custom"):  # one that Anthropic's servers run. Worded like theirs: programs react to it
            raise RequestError(f"tools.{i}: Input tag '{tool['type']}' found using 'type' does not match any of the expected tags: 'custom'")
        if not tool.get("defer_loading") or tool.get("name") in found:  # the others are only known to the caller's tool search
            out.append({"name": tool.get("name", ""), "description": tool.get("description") or "",
                        "input_schema": tool.get("input_schema") or {"type": "object", "properties": {}}})
    return out


def _messages(messages: list[Block], max_document: int) -> list[Block]:
    out: list[Block] = []

    def add(role: str, blocks: list[Block]) -> None:
        if not blocks:
            return
        last = out[-1] if out else None
        # Messages of one role in a row are one turn, but tool results stay apart from what follows them.
        if last and last["role"] == role and (last["content"][0]["type"] == "tool_result") == (blocks[0]["type"] == "tool_result"):
            last["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})

    for i, m in enumerate(messages):
        role, content = m.get("role"), m.get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        if role not in ("user", "assistant", "system") or not isinstance(blocks, list):
            raise RequestError(f"messages.{i}: a message needs a role (user, assistant or system) and content")
        if role == "assistant":
            searched = {b.get("tool_use_id") for b in blocks if b.get("type") == "web_search_tool_result"}
            for b in blocks:  # the rest is something that only Anthropic's servers can read
                if b.get("type") in ("text", "thinking", "tool_use"):
                    add(role, [b])
                elif b.get("type") == "server_tool_use" and b.get("id") in searched:
                    add(role, [b | {"type": "tool_use"}])
                elif b.get("type") == "web_search_tool_result":
                    add("user", [{"type": "tool_result", "tool_use_id": b.get("tool_use_id"), "content": _search_text(b.get("content"))}])
        elif role == "system":  # many templates only take one, at the start
            text = "\n\n".join(b["text"] for b in blocks if b.get("text"))
            add("user", [{"type": "text", "text": f"<system-reminder>\n{text}\n</system-reminder>"}] if text.strip() else [])
        else:
            add(role, [b | {"content": _result(b.get("content"), max_document)} for b in blocks if b.get("type") == "tool_result"])
            add(role, _content([b for b in blocks if b.get("type") != "tool_result"], max_document))
    return out


def _search_text(content: Any) -> str:
    """What the model got to see of a search."""
    if not isinstance(content, list):
        return f"The search failed: {(content or {}).get('error_code')}"
    return "\n\n".join(_decoded(r.get("encrypted_content")) or f"{r.get('title')}\n{r.get('url')}" for r in content) or "Nothing was found."


def _decoded(content: Any) -> str:
    """Text of ours, or nothing if it is from Anthropic's servers."""
    try:
        return base64.b64decode(content[len(OURS):]).decode() if str(content).startswith(OURS) else ""
    except ValueError:
        return ""


def _result(content: Any, max_document: int) -> Any:
    return _content(content, max_document) if isinstance(content, list) else content or ""


def _content(blocks: list[Block], max_document: int) -> list[Block]:
    """Text and images only."""
    out: list[Block] = []
    for block in blocks:
        kind, source = block.get("type"), block.get("source") or {}
        if kind == "text":
            out.append({"type": "text", "text": block.get("text") or ""})
        elif kind == "image" and source.get("type") in ("base64", "url"):
            out.append({"type": "image", "source": source})
        elif kind == "document" and source.get("type") in ("base64", "text", "content"):
            out.append({"type": "text", "text": f'<document name="{block.get("title") or "document"}">\n'})
            if source["type"] == "base64":
                out += _read_document(source.get("data") or "", max_document)
            else:
                inner = source.get("data") if source["type"] == "text" else source.get("content")
                out += _content([{"type": "text", "text": inner}] if isinstance(inner, str) else inner or [], max_document)
            out.append({"type": "text", "text": "\n</document>\n"})
        elif kind == "search_result":
            out.append({"type": "text", "text": f"{block.get('title')} ({source or block.get('source')})\n"})
            out += _content(block.get("content") or [], max_document)
        elif kind == "tool_reference":
            out.append({"type": "text", "text": f"The tool {block.get('tool_name')} can be used now."})
        else:
            name = f"{kind} with a source of type {source.get('type')}" if source else kind
            raise RequestError(f"This server can't read content of type {name}")
    return out


@lru_cache(maxsize=8)  # every request of a conversation has all of its documents again
def _read_document(data: str, max_tokens: int) -> list[Block]:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "document"
        try:
            path.write_bytes(base64.b64decode(data))
            parts = read_document(path, path.name, max_tokens).parts
        except (DocumentError, ValueError) as e:
            raise RequestError(str(e)) from e
        return [{"type": "text", "text": part["text"]} if "text" in part else
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": base64.b64encode(path.with_name(part["image"]).read_bytes()).decode()}}
                for part in parts]


# ---------------------------------------------------------------------------- the answer


def error(message: str, status: int) -> dict[str, Any]:
    return {"type": "error", "error": {"type": ERROR_TYPES.get(status, "api_error"), "message": message}}


def llama_error(body: bytes, status: int) -> RequestError:
    """llama-server's error answer. Claude Code shortens a conversation when it recognizes that it is too long."""
    try:
        details = json.loads(body)
        details = details.get("error", details)  # on its own in a stream
        body = json.dumps({"error": details}).encode()
        if details["type"] == "exceed_context_size_error":
            return RequestError(f"prompt is too long: {details['n_prompt_tokens']} tokens > {details['n_ctx']} maximum")
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    return RequestError(error_message(body), status)


def sse(event: dict[str, Any]) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


async def events(response: httpx.Response, model: str) -> AsyncIterator[dict[str, Any]]:
    """The events of a streamed answer, completed where llama-server leaves something out."""
    name, started = "", False
    async for line in sse_lines(response):
        if line.startswith(":"):  # llama-server's sign of life. Programs may only count real events
            yield PING
        elif line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            if name == "error":
                raise llama_error(line[5:].encode(), 500)
            event = json.loads(line[5:])
            if not started and event["type"] != "message_start":  # left out if the first token doesn't show any text
                yield {"type": "message_start", "message": {
                    "id": f"msg_{uuid.uuid4().hex}", "type": "message", "role": "assistant", "content": [], "model": model,
                    "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}}
            started = True
            if event["type"] == "content_block_start" and event["content_block"]["type"] == "tool_use":
                event["content_block"].setdefault("input", {})
            yield event
            if event["type"] == "message_stop":
                return
    raise httpx.ReadError("the reply was cut off")


class Answer:
    """Puts a message together from its events."""

    def __init__(self) -> None:
        self.message: dict[str, Any] = {"content": [], "usage": {}}
        self._blocks: dict[int, Block] = {}
        self._inputs: dict[int, list[str]] = {}

    @property
    def blocks(self) -> list[Block]:
        return self.message["content"]

    def take(self, event: dict[str, Any]) -> None:
        kind, index = event["type"], event.get("index", 0)
        if kind == "message_start":
            self.message = event["message"] | {"content": []}
        elif kind == "content_block_start":
            self._blocks[index] = dict(event["content_block"])
            self.blocks.append(self._blocks[index])
        elif kind == "content_block_delta":
            delta = event["delta"]
            if delta["type"] == "input_json_delta":
                self._inputs.setdefault(index, []).append(delta["partial_json"])
            else:
                field = delta["type"].removesuffix("_delta")
                self._blocks[index][field] = self._blocks[index].get(field, "") + delta[field]
        elif kind == "content_block_stop" and index in self._inputs:
            try:
                given = json.loads("".join(self._inputs.pop(index)))
            except ValueError:  # cut off, or written wrong
                given = None
            self._blocks[index]["input"] = given if isinstance(given, dict) else {}
        elif kind == "message_delta":
            self.message |= event["delta"] | {"usage": self.message["usage"] | event["usage"]}


async def with_searches(request: dict[str, Any], send: Callable[[dict[str, Any]], AsyncIterator[dict[str, Any]]], tool: Block,
                        find: Find) -> AsyncIterator[dict[str, Any]]:
    """The events of an answer during which the model can search the web. To the caller, what may take several
    requests to the model looks like one message."""
    allowed, blocked = tool.get("allowed_domains") or [], tool.get("blocked_domains") or []
    searches, written, offset = 0, 0, 0

    async def run(given: dict[str, Any]) -> tuple[Any, str]:
        """The content of the result, and what the model sees of it."""
        nonlocal searches
        query = str(given.get("query") or "").strip()
        if not query:
            return _search_error("invalid_tool_input"), "The query is missing"
        if tool.get("max_uses") is not None and searches >= tool["max_uses"]:
            return _search_error("max_uses_exceeded"), "There are no searches left. Answer with what you have."
        searches += 1
        try:
            found = await find(query, given.get("time_range"), allowed, blocked)
        except ToolError as e:
            return _search_error("too_many_requests" if isinstance(e, TooManySearches) else "unavailable"), f"The search failed: {e}"
        seen = found.lines()
        if seen:
            seen[0] = "\n\n".join([*found.notes, seen[0]])
        return [{"type": "web_search_result", "title": r["title"], "url": r["url"], "page_age": r["date"] or None,
                 "encrypted_content": OURS + base64.b64encode(text.encode()).decode()} for r, text in zip(found.results, seen)], found.text()

    for number in range(MAX_ROUNDS):
        answer, end = Answer(), {}
        async with aclosing(send(request)) as stream:
            async for event in stream:
                kind = event["type"]
                if kind == "content_block_start" and event["content_block"].get("name") == SEARCH:
                    event["content_block"] |= {"type": "server_tool_use", "id": f"srvtoolu_{uuid.uuid4().hex}"}
                answer.take(event)
                if kind == "message_delta":
                    end = event
                elif kind != "message_stop" and (kind != "message_start" or number == 0):
                    yield event | ({"index": event["index"] + offset} if "index" in event else {})
        written += end["usage"].get("output_tokens", 0)
        offset += len(answer.blocks)
        reason = end["delta"]["stop_reason"]
        asked = [b for b in answer.blocks if b["type"] == "server_tool_use"] if reason == "tool_use" else []
        results = []
        for block in asked:
            content, text = await run(block.get("input") or {})
            results.append({"type": "tool_result", "tool_use_id": block["id"], "content": text})
            yield {"type": "content_block_start", "index": offset,
                   "content_block": {"type": "web_search_tool_result", "tool_use_id": block["id"], "content": content}}
            yield {"type": "content_block_stop", "index": offset}
            offset += 1
        if not asked or any(b["type"] == "tool_use" for b in answer.blocks):  # the caller has to run those first
            break
        request = {k: v for k, v in request.items() if k != "tool_choice"} | {"messages": [  # it has used the tool it had to
            *request["messages"], {"role": "assistant", "content": [b | {"type": "tool_use"} if b in asked else b for b in answer.blocks]},
            {"role": "user", "content": results}]}
        end["delta"]["stop_reason"] = "pause_turn"  # if this was the last round
    end["usage"] |= {"output_tokens": written, "server_tool_use": {"web_search_requests": searches}}
    yield end
    yield {"type": "message_stop"}


def _search_error(code: str) -> dict[str, str]:
    return {"type": "web_search_tool_result_error", "error_code": code}
