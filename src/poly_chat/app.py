"""The web server: the chat API under /api, an OpenAI-compatible API under /v1, and the web UI."""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path, PurePath
from typing import Any, AsyncIterator, Literal, Optional

from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .config import Settings
from .engine import Busy, Engine, EngineError, read_vram
from .replies import Replies, Reply
from .store import UNTITLED, Store, title_from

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


class NewChat(BaseModel):
    title: str = Field("", max_length=200, description="Empty: taken from the first message")


class Rename(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class Again(BaseModel):
    effort: Effort = Field("high", description="How much the model thinks before it answers")
    stream: bool = Field(True, description="Send the reply as it is written, as server-sent events. Off: the finished reply, as JSON")


class NewMessage(Again):
    text: str = ""
    attachments: list[str] = Field([], max_length=20, description="Ids of files uploaded with POST /api/files")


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
        replies = Replies(store, engine)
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
                              "`/v1/chat/completions` is OpenAI-compatible and keeps nothing.")
    app.state.engine = engine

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

    @app.get("/api/chats", tags=["chats"], summary="All chats, most recent first")
    async def list_chats():
        return {"chats": [c | {"running": c["id"] in replies.running} for c in store.chats()]}

    @app.post("/api/chats", tags=["chats"], summary="Start a chat")
    async def create_chat(body: NewChat = Body(default_factory=NewChat)):
        return store.create_chat(body.title)

    @app.get("/api/chats/{chat_id}", tags=["chats"], summary="A chat with its messages")
    async def get_chat(chat_id: str):
        chat, messages = find(chat_id), store.messages(chat_id)
        reply = replies.running.get(chat_id)
        if reply:  # the store only gets the text at the end
            messages = [reply.message if m["id"] == reply.message["id"] else m for m in messages]
        return chat | {"running": reply is not None, "messages": messages}

    @app.patch("/api/chats/{chat_id}", tags=["chats"], summary="Rename a chat")
    async def rename_chat(chat_id: str, body: Rename):
        find(chat_id)
        store.rename_chat(chat_id, body.title.strip() or UNTITLED)
        return store.chat(chat_id)

    @app.delete("/api/chats/{chat_id}", tags=["chats"], summary="Delete a chat and its attachments")
    async def delete_chat(chat_id: str):
        find(chat_id)
        await replies.stop(chat_id)
        store.delete_chat(chat_id)
        return {"deleted": chat_id}

    # ------------------------------------------------------------------ replies

    async def respond(chat_id: str, body: Again) -> Any:
        reply = replies.start(chat_id, body.effort)
        if body.stream:
            return _event_stream(reply)
        await reply.finished.wait()
        return reply.message

    @app.post("/api/chats/{chat_id}/messages", tags=["replies"], summary="Send a message and get the reply",
              description="The events are `start` (the reply so far), `status` (while the model loads), `reasoning`, `content` and "
                          "`done` (the finished reply). The reply is finished and saved even if you stop listening.")
    async def send_message(chat_id: str, body: NewMessage):
        chat = find_idle(chat_id)
        attachments = [store.file(file_id) for file_id in body.attachments]
        if None in attachments:
            raise HTTPException(400, f"No file {body.attachments[attachments.index(None)]}")
        if not body.text.strip() and not attachments:
            raise HTTPException(400, "The message is empty")
        store.add_message(chat_id, "user", body.text, attachments)
        if chat["title"] == UNTITLED:
            store.rename_chat(chat_id, title_from(body.text, attachments))
        return await respond(chat_id, body)

    @app.post("/api/chats/{chat_id}/regenerate", tags=["replies"], summary="Replace the last reply with a new one")
    async def regenerate(chat_id: str, body: Again = Body(default_factory=Again)):
        find_idle(chat_id)
        messages = store.messages(chat_id)
        if not messages:
            raise HTTPException(400, "This chat has no messages")
        if messages[-1]["role"] == "assistant":
            store.delete_message(messages[-1]["id"])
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

    @app.post("/api/files", tags=["attachments"], summary="Upload an image or a video to attach to a message")
    async def upload(file: UploadFile = File(description="JPEG, PNG, GIF, WebP, BMP, MP4, WebM, MOV or MKV")):
        name = PurePath((file.filename or "file").replace("\\", "/")).name[:200]
        ext = PurePath(name).suffix.lower()
        if ext not in MEDIA:
            ext = EXTENSIONS.get(file.content_type or "", "")
        if not ext:
            raise HTTPException(415, "Only images (JPEG, PNG, GIF, WebP, BMP) and videos (MP4, WebM, MOV, MKV) can be attached")
        file_id = uuid.uuid4().hex + ext
        path, size = store.files_dir / file_id, 0
        try:
            with open(path, "wb") as f:
                while chunk := await file.read(4 * 1024 * 1024):
                    size += len(chunk)
                    await asyncio.to_thread(f.write, chunk)
            if not size:
                raise HTTPException(400, "The file is empty")
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return store.add_file(file_id, name, *MEDIA[ext], size)

    @app.get("/api/files/{file_id}", tags=["attachments"], summary="An attachment", response_class=FileResponse)
    async def get_file(file_id: str):
        file = store.file(file_id)
        if not file or not (store.files_dir / file_id).exists():
            raise HTTPException(404, f"No file {file_id}")
        return FileResponse(store.files_dir / file_id, media_type=file["type"], filename=file["name"], content_disposition_type="inline",
                            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=31536000, immutable"})

    # ------------------------------------------------------------------ OpenAI-compatible

    @app.get("/v1/models", tags=["openai"], summary="The configured model")
    async def models():
        return {"object": "list", "data": [{"id": engine.loaded or engine.status()["model"], "object": "model", "owned_by": "local"}]}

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

    # ------------------------------------------------------------------ web UI

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app
