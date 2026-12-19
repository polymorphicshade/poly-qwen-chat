"""The web server: the chat API under /api, OpenAI- and Anthropic-compatible APIs under /v1, and the web UI."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import uuid
from contextlib import aclosing, asynccontextmanager
from pathlib import Path, PurePath
from typing import Any, AsyncIterator, Literal, Optional
from urllib.parse import quote

import httpx
from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask

from . import __version__, claude_api, export
from .config import Settings
from .documents import DocumentError, read_document
from .engine import Busy, Engine, EngineError, read_vram
from .replies import Options, Replies, Reply
from .store import UNTITLED, Store, title_from
from .tools import ToolError, Tools, clean_search_url, find as find_on_web, search

WEB_DIR = Path(__file__).parent / "web"
# What can be attached: extension -> (kind, media type)
MEDIA = {
    ".jpg": ("image", "image/jpeg"), ".jpeg": ("image", "image/jpeg"), ".png": ("image", "image/png"),
    ".gif": ("image", "image/gif"), ".webp": ("image", "image/webp"), ".bmp": ("image", "image/bmp"),
    ".mp4": ("video", "video/mp4"), ".m4v": ("video", "video/mp4"), ".webm": ("video", "video/webm"),
    ".mov": ("video", "video/quicktime"), ".mkv": ("video", "video/x-matroska"),
}
EXTENSIONS = {media_type: ext for ext, (_, media_type) in reversed(MEDIA.items())}
Effort = Literal["off", "low", "high", "xhigh"]
FIRST_PING, PING = 5, 15  # seconds without anything to send


class NewChat(BaseModel):
    title: str = Field("", max_length=200, description="Empty: taken from the first message")
    preset_id: int | None = Field(None, description="The preset with its instructions. Left out: the default preset. null: none")


class ChatChanges(BaseModel):
    """Only the fields that are given change."""

    title: str | None = Field(None, min_length=1, max_length=200)
    preset_id: int | None = Field(None, description="null: no instructions")


class Version(BaseModel):
    message_id: int = Field(description="One of the message's `versions`")


class Preset(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    text: str = Field(min_length=1, max_length=20000, description="Instructions for the model, e.g. \"Answer in French\"")
    default: bool = Field(False, description="Use it for new chats")


class SettingsChanges(BaseModel):
    """Only the fields that are given change."""

    searxng_url: str | None = Field(None, max_length=500, description="Where SearXNG is, for web search. Empty: off. null: what is set in .env")


class SearchTest(BaseModel):
    searxng_url: str = Field("", max_length=500, description="Empty: the one in use")


class Again(BaseModel):
    effort: Effort = Field("high", description="How much the model thinks before it answers")
    tools: bool = Field(True, description="Let the model search the web, read web pages and calculate")
    utc_offset: int | None = Field(None, ge=-14 * 60, le=14 * 60, description="Your clock's offset from UTC in minutes, so that the model knows today's date")
    stream: bool = Field(True, description="Send the reply as it is written, as server-sent events. Off: the finished reply, as JSON")


class NewMessage(Again):
    text: str = ""
    attachments: list[str] = Field([], max_length=20, description="Ids of files uploaded with POST /api/files")
    edit_of: int | None = Field(None, description="An earlier message of yours that this one replaces. The old version is kept, with everything after it")


class ChatCompletion(BaseModel):
    """Passed on to llama.cpp as it is. Any other field it knows works too."""

    model_config = ConfigDict(extra="allow")
    messages: list[dict[str, Any]]
    stream: bool = False
    reasoning_effort: str | None = Field(None, description="How much the model thinks: off, low, high or xhigh")
    max_tokens: int | None = Field(None, description="Longest reply, thinking included")
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    presence_penalty: float | None = None


class Message(BaseModel):
    """Anthropic's Messages request. Fields that only concern Anthropic's servers are ignored."""

    model_config = ConfigDict(extra="allow")
    model: str = Field("", description="Any name: the configured model answers")
    messages: list[dict[str, Any]]
    system: str | list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None
    thinking: dict[str, Any] | None = Field(None, description="`{\"type\": \"adaptive\"}` to think, `{\"type\": \"disabled\"}` not to. Left out: only if there is an effort")
    output_config: dict[str, Any] | None = Field(None, description="`effort`: low, medium, high, xhigh or max. `format`: a JSON schema for the answer")


class NewClaudeMessage(Message):
    max_tokens: int | None = Field(None, description="Longest reply, thinking included")
    stream: bool = False


class Held(StreamingResponse):
    """A response with something to clean up once it has been sent, or the client has gone."""

    def __init__(self, *args: Any, cleanup: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.cleanup = cleanup

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.cleanup()


def _remove_upload(path: Path) -> None:
    """The file, and any pages of it that were saved as pictures."""
    for part in path.parent.glob(f"{path.stem}*"):
        part.unlink(missing_ok=True)


def _without_password(url: str) -> str:
    """For showing: whoever can open the page can't read the password from it."""
    parsed = httpx.URL(url)
    return str(parsed.copy_with(username=parsed.username, password="***")).replace(":%2A%2A%2A@", ":***@") if parsed.password else url


def _event_stream(reply: Reply) -> StreamingResponse:
    async def lines() -> AsyncIterator[str]:
        async for event in reply.events():
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n" if event else ": still working\n\n"

    return StreamingResponse(lines(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def create_app(settings: Optional[Settings] = None, engine: Optional[Engine] = None, preload: bool = False) -> FastAPI:
    settings = settings or Settings.from_env()
    engine = engine or Engine(settings)
    store: Store
    replies: Replies

    async def load() -> None:
        release = engine.hold()
        try:
            await engine.ensure()
        finally:
            release()

    async def preload_model() -> None:
        try:
            await load()
        except EngineError as e:
            print(f"The model could not be loaded: {e}", flush=True)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        nonlocal store, replies
        store = Store(settings.data_dir)
        # A result takes at most about a sixth of the context.
        replies = Replies(store, engine, Tools(search_url, min(20000, settings.context // 2)))
        preloading = asyncio.create_task(preload_model()) if preload else None
        yield
        if preloading:
            preloading.cancel()
            await asyncio.wait({preloading})
        await replies.close()
        await engine.close()
        store.close()

    app = FastAPI(title="Qwen Chat", version=__version__, lifespan=lifespan,
                  description="Chat with Qwen4-35B-A3B and similar models. `/api/chats` keeps the history; "
                              "`/v1/chat/completions` (like OpenAI's API) and `/v1/messages` (like Anthropic's, for Claude Code) keep nothing.")
    app.state.engine = engine

    def search_url() -> str:
        saved = store.setting("searxng_url")
        return settings.searxng_url if saved is None else saved

    def find(chat_id: str) -> dict[str, Any]:
        chat = store.chat(chat_id)
        if not chat:
            raise HTTPException(404, f"No chat {chat_id}")
        return chat

    def find_idle(chat_id: str) -> dict[str, Any]:
        chat = find(chat_id)
        if chat_id in replies.running:
            raise HTTPException(409, "This chat is still getting a reply")
        return chat

    def find_preset(preset_id: int) -> dict[str, Any]:
        preset = store.preset(preset_id)
        if not preset:
            raise HTTPException(404, f"No preset {preset_id}")
        return preset

    # ------------------------------------------------------------------ the model

    @app.get("/api/health", tags=["model"], summary="Whether the server is up, and what the model is doing")
    async def health():
        return {"ok": True, "version": __version__, **engine.status()}

    @app.post("/api/load", tags=["model"], summary="Load the model now instead of with the next message",
              description="Downloads it first if needed. Answers when the model is ready.")
    async def load_model():
        try:
            await load()
        except EngineError as e:
            raise HTTPException(e.status, str(e)) from e
        return engine.status()

    @app.post("/api/unload", tags=["model"], summary="Free the GPU memory",
              description="The model loads again with the next message. Never interrupts a reply.")
    async def unload(wait: bool = Query(False, description="Let a running reply finish first instead of answering 409")):
        try:
            unloaded = await engine.unload(wait)
        except Busy:
            raise HTTPException(409, "The model is in use. Try again when it is done, or use wait=true.") from None
        return {"unloaded": unloaded, "vram": await asyncio.to_thread(read_vram)}

    # ------------------------------------------------------------------ chats

    @app.get("/api/chats", tags=["chats"], summary="All chats, most recent first, or those that match a search",
             description="A chat found by one of its messages has a `match` with the message's id and an extract.")
    async def list_chats(q: str = Query("", max_length=200, description="Words to look for in titles and messages")):
        found = await asyncio.to_thread(store.search, q)
        return {"chats": [c | {"running": c["id"] in replies.running} for c in found]}

    @app.post("/api/chats", tags=["chats"], summary="Start a chat")
    async def create_chat(body: NewChat = Body(default_factory=NewChat)):
        if "preset_id" not in body.model_fields_set:
            body.preset_id = next((p["id"] for p in store.presets() if p["default"]), None)
        elif body.preset_id is not None:
            find_preset(body.preset_id)
        return store.create_chat(body.title, body.preset_id)

    @app.get("/api/chats/{chat_id}", tags=["chats"], summary="A chat with its messages",
             description="`versions` lists the ids of all versions of a message, if you edited it or asked for another reply. `steps` are "
                         "the tools a reply used on the way, with what was written before each. A `summary` means that the model "
                         "gets that text instead of the messages before this one.")
    async def get_chat(chat_id: str):
        chat, messages = find(chat_id), store.messages(chat_id)
        reply = replies.running.get(chat_id)
        if reply:  # the store only gets the text at the end
            messages = [reply.message if m["id"] == reply.message["id"] else m for m in messages]
        return chat | {"running": reply is not None, "messages": messages}

    @app.patch("/api/chats/{chat_id}", tags=["chats"], summary="Rename a chat, or change its preset")
    async def change_chat(chat_id: str, body: ChatChanges):
        find(chat_id)
        if body.title is not None:
            store.rename_chat(chat_id, body.title.strip() or UNTITLED)
        if "preset_id" in body.model_fields_set:
            if body.preset_id is not None:
                find_preset(body.preset_id)
            store.set_chat_preset(chat_id, body.preset_id)
        return store.chat(chat_id)

    @app.delete("/api/chats/{chat_id}", tags=["chats"], summary="Delete a chat and its attachments")
    async def delete_chat(chat_id: str):
        find(chat_id)
        await replies.stop(chat_id)
        store.delete_chat(chat_id)
        return {"deleted": chat_id}

    @app.post("/api/chats/{chat_id}/version", tags=["chats"], summary="Go to another version of a message",
              description="Also brings back the messages that came after that version.")
    async def show_version(chat_id: str, body: Version):
        find_idle(chat_id)
        if not store.message(chat_id, body.message_id):
            raise HTTPException(404, f"No message {body.message_id} in this chat")
        store.show_version(chat_id, body.message_id)
        return await get_chat(chat_id)

    @app.get("/api/chats/{chat_id}/export", tags=["chats"], summary="Download a chat", response_class=Response,
             description="Markdown has the conversation, JSON has everything: thoughts, tool results and other versions of messages.")
    async def export_chat(chat_id: str, format: Literal["markdown", "json"] = "markdown"):
        chat = find(chat_id)
        if format == "json":
            text, kind, extension = json.dumps(export.as_json(store, chat), ensure_ascii=False, indent=1), "application/json", "json"
        else:
            text, kind, extension = export.as_markdown(chat, store.messages(chat_id)), "text/markdown; charset=utf-8", "md"
        name = quote(export.file_name(chat, extension))
        return Response(text, media_type=kind, headers={"Content-Disposition": f"attachment; filename*=UTF-8''{name}"})

    @app.get("/api/export", tags=["chats"], summary="Download all chats", response_class=FileResponse,
             description="A zip with each chat as Markdown, and all of them in `chats.json`. Attachments are not included.")
    async def export_all():
        handle, path = tempfile.mkstemp(suffix=".zip")
        os.close(handle)
        remove = BackgroundTask(Path(path).unlink, missing_ok=True)
        try:
            await asyncio.to_thread(export.write_archive, store, Path(path))
        except BaseException:
            await remove()
            raise
        return FileResponse(path, media_type="application/zip", filename="chats.zip", background=remove)

    # ------------------------------------------------------------------ replies

    async def respond(chat_id: str, body: Again) -> Any:
        reply = replies.start(chat_id, Options(body.effort, body.tools, body.utc_offset))
        if body.stream:
            return _event_stream(reply)
        await reply.finished.wait()
        return reply.message

    @app.post("/api/chats/{chat_id}/messages", tags=["replies"], summary="Send a message and get the reply",
              description="The events are `start` (the reply so far), `status` (while the model loads, for example), `reasoning` and "
                          "`content` (more text), `step` (what was written so far led to using tools; the text starts over), `tool` (a "
                          "tool call with its result) and `done` (the finished reply). The reply is finished and saved even if you stop listening.")
    async def send_message(chat_id: str, body: NewMessage):
        chat = find_idle(chat_id)
        attachments = [store.file(file_id) for file_id in body.attachments]
        if None in attachments:
            raise HTTPException(400, f"No file {body.attachments[attachments.index(None)]}")
        if not body.text.strip() and not attachments:
            raise HTTPException(400, "The message is empty")
        edited = None
        if body.edit_of is not None:
            edited = store.message(chat_id, body.edit_of)
            if not edited or edited["role"] != "user":
                raise HTTPException(400, f"No message {body.edit_of} of yours in this chat")
            store.rewind(chat_id, edited)
        # What came before is the same, and so is its summary.
        store.add_message(chat_id, "user", body.text, attachments, summary=edited["summary"] if edited else "")
        if chat["title"] == UNTITLED:
            store.rename_chat(chat_id, title_from(body.text, attachments))
        return await respond(chat_id, body)

    @app.post("/api/chats/{chat_id}/regenerate", tags=["replies"], summary="Write the last reply again",
              description="The old reply is kept as another version, unless it was empty.")
    async def regenerate(chat_id: str, body: Again = Body(default_factory=Again)):
        find_idle(chat_id)
        messages = store.messages(chat_id)
        if not messages:
            raise HTTPException(400, "This chat has no messages")
        last = messages[-1]
        if last["role"] == "assistant":
            store.rewind(chat_id, last, forget=not last["content"])
        return await respond(chat_id, body)

    @app.get("/api/chats/{chat_id}/stream", tags=["replies"], summary="Follow the reply that is being written",
             description="The same events as when sending a message. 204 if no reply is being written.")
    async def follow(chat_id: str):
        find(chat_id)
        reply = replies.running.get(chat_id)
        return _event_stream(reply) if reply else Response(status_code=204)

    @app.post("/api/chats/{chat_id}/stop", tags=["replies"], summary="Stop the reply, keeping what has been written")
    async def stop(chat_id: str):
        find(chat_id)
        return {"stopped": await replies.stop(chat_id)}

    # ------------------------------------------------------------------ attachments

    @app.post("/api/files", tags=["attachments"], summary="Upload a file to attach to a message",
              description="PDFs and text files are turned into text. Scanned pages go to the model as pictures.")
    async def upload(file: UploadFile = File(description="An image (JPEG, PNG, GIF, WebP, BMP), a video (MP4, WebM, MOV, MKV), a PDF or "
                                                         "any text file (code, CSV, Markdown, ...)")):
        name = PurePath((file.filename or "file").replace("\\", "/")).name[:200]
        ext = PurePath(name).suffix.lower()
        if ext not in MEDIA:
            ext = EXTENSIONS.get(file.content_type or "", "")
        # Without an extension of its own: a text file is never served as anything but text.
        file_id = uuid.uuid4().hex + ext
        path, size, document = store.files_dir / file_id, 0, None
        try:
            with open(path, "wb") as f:
                while chunk := await file.read(4 * 1024 * 1024):
                    size += len(chunk)
                    await asyncio.to_thread(f.write, chunk)
            if not size:
                raise HTTPException(400, "The file is empty")
            if not ext:
                # The rest of the context is for the reply and the question.
                document = await asyncio.to_thread(read_document, path, name, engine.context * 7 // 10)
        except DocumentError as e:
            _remove_upload(path)
            raise HTTPException(415, str(e)) from e
        except BaseException:
            _remove_upload(path)
            raise
        if document:
            return store.add_file(file_id, name, "document", document.media_type, size, document.parts, document.note)
        return store.add_file(file_id, name, *MEDIA[ext], size)

    @app.get("/api/files/{file_id}", tags=["attachments"], summary="An attachment", response_class=FileResponse)
    async def get_file(file_id: str):
        file = store.file(file_id)
        if not file or not (store.files_dir / file_id).exists():
            raise HTTPException(404, f"No file {file_id}")
        return FileResponse(store.files_dir / file_id, media_type=file["type"], filename=file["name"], content_disposition_type="inline",
                            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=31536000, immutable"})

    # ------------------------------------------------------------------ presets and settings

    def save_preset(body: Preset, preset_id: Optional[int] = None) -> dict[str, Any]:
        if not body.name.strip() or not body.text.strip():
            raise HTTPException(400, "A preset needs a name and instructions")
        was_default = preset_id is not None and store.setting("default_preset") == str(preset_id)
        preset_id = store.save_preset(body.name.strip(), body.text.strip(), preset_id)
        if body.default or was_default:
            store.set_setting("default_preset", str(preset_id) if body.default else None)
        return store.preset(preset_id)

    @app.get("/api/presets", tags=["settings"], summary="Saved instructions for the model")
    async def list_presets():
        return {"presets": store.presets()}

    @app.post("/api/presets", tags=["settings"], summary="Add a preset")
    async def add_preset(body: Preset):
        return save_preset(body)

    @app.put("/api/presets/{preset_id}", tags=["settings"], summary="Change a preset",
             description="Chats that use it follow the new instructions from their next reply.")
    async def change_preset(preset_id: int, body: Preset):
        find_preset(preset_id)
        return save_preset(body, preset_id)

    @app.delete("/api/presets/{preset_id}", tags=["settings"], summary="Delete a preset",
                description="Chats that use it go on without instructions.")
    async def delete_preset(preset_id: int):
        if find_preset(preset_id)["default"]:
            store.set_setting("default_preset", None)
        store.delete_preset(preset_id)
        return {"deleted": preset_id}

    @app.get("/api/settings", tags=["settings"], summary="What can be changed while the server runs")
    async def get_settings():
        saved = store.setting("searxng_url")
        return {"searxng_url": _without_password(search_url()), "searxng_url_from_env": saved is None,
                "searxng_url_in_env": _without_password(settings.searxng_url)}

    @app.patch("/api/settings", tags=["settings"], summary="Change settings")
    async def change_settings(body: SettingsChanges):
        # The address as it was shown, with its password hidden, means no change.
        if "searxng_url" in body.model_fields_set and (body.searxng_url is None or body.searxng_url != _without_password(search_url())):
            try:
                store.set_setting("searxng_url", None if body.searxng_url is None else clean_search_url(body.searxng_url))
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
        return await get_settings()

    @app.post("/api/settings/test-search", tags=["settings"], summary="Try a web search")
    async def test_search(body: SearchTest = Body(default_factory=SearchTest)):
        try:
            url = clean_search_url(body.searxng_url)
            if not url or url == _without_password(search_url()):
                url = search_url()
            if not url:
                raise ToolError("No SearXNG address is set")
            found = await search(url, "weather")
        except (ToolError, ValueError) as e:
            raise HTTPException(400, str(e)) from e
        if found.startswith("Nothing was found"):
            raise HTTPException(400, f"SearXNG answered, but without results. {found}")
        return {"ok": True}

    # ------------------------------------------------------------------ OpenAI-compatible

    @app.get("/v1/models", tags=["openai"], summary="The configured model", description="In OpenAI's and Anthropic's format at once.")
    async def models():
        name = engine.loaded or engine.status()["model"]
        return {"object": "list", "has_more": False, "first_id": name, "last_id": name, "data": [
            {"id": name, "object": "model", "owned_by": "local", "type": "model", "display_name": name,
             "created_at": "1970-01-01T00:00:00Z", "max_input_tokens": engine.context, "max_tokens": engine.context}]}

    @app.post("/v1/chat/completions", tags=["openai"], summary="OpenAI-compatible chat completions",
              description="For other programs. Loads the model if needed and passes the request on to llama.cpp, so its own fields "
                          "(`reasoning_effort`, `top_k`, ...) work too. Images go in as `image_url`: a link or a data URL. Not saved as a chat.")
    async def completions(body: ChatCompletion):
        release = engine.hold()
        try:
            await engine.ensure()
            request = engine.request(body.model_dump(exclude_unset=True))
            response = await request.__aenter__()
        except EngineError as e:
            release()
            return JSONResponse({"error": {"message": str(e), "type": "engine_error"}}, e.status)
        except BaseException:
            release()
            raise

        async def cleanup() -> None:
            try:
                await request.__aexit__(None, None, None)
            finally:
                release()

        return Held(response.aiter_raw(), status_code=response.status_code, media_type=response.headers.get("content-type"),
                    cleanup=cleanup)

    # ------------------------------------------------------------------ Anthropic-compatible

    async def ask(body: Message, count: bool = False) -> Response:
        stream = not count and body.stream
        search_tool = next((t for t in body.tools or [] if claude_api.is_search(t)), None)
        if search_tool and not count and not search_url():
            return JSONResponse(claude_api.error("Web search isn't set up. Enter the address of a SearXNG server on the settings page of "
                                                 "Qwen Chat, or set POLY_CHAT_SEARXNG_URL.", 400), 400)

        async def send(request: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
            async with engine.request(request, "/v1/messages") as response:
                if response.status_code != 200:
                    raise claude_api.llama_error(await response.aread(), response.status_code)
                async for event in claude_api.events(response, engine.loaded or ""):
                    yield event

        async def on_web(query: str, time_range: Any, allowed: list[str], blocked: list[str]) -> Any:
            return await find_on_web(search_url(), query, time_range, allowed=allowed, blocked=blocked)

        async def run() -> AsyncIterator[dict[str, Any]]:
            """The events if the answer is streamed, or else all of it at once."""
            await engine.ensure()
            request = await asyncio.to_thread(claude_api.to_llama, body.model_dump(exclude_unset=True), engine.efforts, engine.context * 7 // 10)
            if count:
                async with engine.request(request, "/v1/messages/count_tokens") as response:
                    if response.status_code != 200:
                        raise claude_api.llama_error(await response.aread(), response.status_code)
                    yield json.loads(await response.aread())
                return
            request["stream"] = True
            answer = claude_api.Answer()
            async with aclosing(claude_api.with_searches(request, send, search_tool, on_web) if search_tool else send(request)) as events:
                async for event in events:
                    if stream:
                        yield event
                    else:
                        answer.take(event)
            if not stream:
                yield answer.message

        release, pieces = engine.hold(), run()
        first = asyncio.ensure_future(pieces.__anext__())

        async def cleanup() -> None:
            try:
                first.cancel()
                await asyncio.wait({first})
                if not first.cancelled():
                    first.exception()  # seen, or asyncio complains
                await pieces.aclose()
            finally:
                release()

        async def lines() -> AsyncIterator[str]:
            try:
                while not first.done():  # loading the model, or waiting for another reply
                    yield claude_api.sse(claude_api.PING)
                    await asyncio.wait({first}, timeout=PING)
                yield claude_api.sse(first.result())
                async for event in pieces:
                    yield claude_api.sse(event)
            except (EngineError, claude_api.RequestError) as e:
                yield claude_api.sse(claude_api.error(str(e), e.status))

        try:
            # An error in the first seconds still gets its own status code.
            await asyncio.wait({first}, timeout=FIRST_PING if stream else None)
            whole = first.result() if first.done() else None
        except (EngineError, claude_api.RequestError) as e:
            await cleanup()
            # Trying again doesn't help if the model can't be loaded.
            headers = {"x-should-retry": "false"} if e.status == 503 else None
            return JSONResponse(claude_api.error(str(e), e.status), e.status, headers)
        except BaseException:
            await cleanup()
            raise
        if not stream:
            await cleanup()
            return JSONResponse(whole)
        return Held(lines(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}, cleanup=cleanup)

    @app.post("/v1/messages", tags=["anthropic"], summary="Anthropic-compatible messages",
              description="For Claude Code and other programs made for Claude. Loads the model if needed. Tools are run by the caller, as with "
                          "Anthropic's API. Of those that Anthropic's servers run, `web_search` works, through SearXNG. Not saved as a chat.")
    async def messages(body: NewClaudeMessage):
        return await ask(body)

    @app.post("/v1/messages/count_tokens", tags=["anthropic"], summary="How many tokens a message request has",
              description="Loads the model if needed, because only the model can tell.")
    async def count_tokens(body: Message):
        return await ask(body, count=True)

    # ------------------------------------------------------------------ web UI

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app
