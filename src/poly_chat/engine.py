"""The model server: llama.cpp's llama-server, run as a child process.

It starts when a reply needs it and is stopped to unload the model. Ending the process is what
really returns all of its GPU memory.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Optional

import httpx

from .config import Settings
from .models import GB, ModelError, ModelFiles, Resolver, describe
from .winjob import end_with_this_process

VRAM_QUERY = ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"]


class EngineError(Exception):
    """The model couldn't answer. The message is for the user."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


class Busy(Exception):
    """A reply is being written."""


def read_vram() -> Optional[dict[str, float]]:
    """The first GPU's memory in GB, or None without nvidia-smi."""
    try:
        out = subprocess.run(VRAM_QUERY, capture_output=True, text=True, timeout=5, check=True).stdout
        free, total = (float(x) / 1024 for x in out.splitlines()[0].split(","))
        return {"free_gb": round(free, 2), "total_gb": round(total, 2)}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def build_command(settings: Settings, files: ModelFiles, port: int) -> list[str]:
    """The llama-server command. A flag given in POLY_CHAT_ENGINE_ARGS replaces the one set here."""
    given = {a.split("=", 1)[0] for a in settings.engine_args}
    # Absolute paths, because the server runs in its own folder.
    server = str(Path(settings.tool("llama-server") or "llama-server").resolve())
    command = [server, "--model", str(files.model.resolve()), "--alias", files.name, "--host", "127.0.0.1", "--port", str(port),
               "--no-ui", "--media-path", str((settings.data_dir / "files").resolve())]

    def default(names: str, *values: str) -> None:
        if not given & set(names.split()):
            command.extend([names.split()[0], *values])

    if files.mmproj:
        default("--mmproj -mm --no-mmproj", str(files.mmproj.resolve()))
    default("--ctx-size -c", str(settings.context))
    default("--parallel -np", "1")
    # 8-bit context memory takes half the space of the default 16-bit.
    default("--cache-type-k -ctk", "q8_0")
    default("--cache-type-v -ctv", "q8_0")
    # Everything on the GPU if it fits. If not, the experts stay in RAM and the GPU caches the busiest ones.
    # Not next to flags that place the experts by hand: llama.cpp then picks wrong and runs out of memory.
    default("--moe-cache-fit --moe-cache-mib --n-cpu-moe -ncmoe --cpu-moe -cmoe --override-tensor -ot")
    if files.mtp and "--spec-type" not in given:
        command += ["--spec-type", "draft-mtp"]
        default("--spec-draft-n-max", "2")
        if files.draft:
            default("--spec-draft-model -md --model-draft", str(files.draft.resolve()))
    default("--video-fps", "2")
    # The model card's sampling settings, for API requests that don't set their own.
    for name, value in (("--temp", "1.0"), ("--top-p", "0.95"), ("--top-k", "20"), ("--min-p", "0")):
        default(name, value)
    return command + settings.engine_args


class Engine:
    def __init__(self, settings: Settings, resolver: Optional[Resolver] = None):
        self.settings = settings
        self.resolver = resolver or Resolver(settings)
        self.state = "stopped"  # stopped, preparing, loading or ready
        self.step = ""          # what it is doing while preparing
        self.progress: Optional[tuple[int, int]] = None
        self.error = ""         # why the last start failed, or why the server stopped
        self.files: Optional[ModelFiles] = None
        self.props: dict[str, Any] = {}
        self.active = 0
        self._idle = asyncio.Event()
        self._lock = asyncio.Lock()  # held while starting or stopping
        self._process: Optional[asyncio.subprocess.Process] = None
        self._log: deque[str] = deque(maxlen=60)
        self._reader: Optional[asyncio.Task] = None
        self._client: Optional[httpx.AsyncClient] = None

    # ------------------------------------------------------------------ status

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    @property
    def loaded(self) -> Optional[str]:
        return self.files.name if self.running and self.files else None

    @property
    def efforts(self) -> Optional[list[str]]:
        """The levels of thinking that the model's template knows, if it says."""
        return (self.props.get("chat_template_caps") or {}).get("reasoning_effort_levels")

    @property
    def context(self) -> int:
        """How many tokens a chat can hold."""
        return (self.props.get("default_generation_settings") or {}).get("n_ctx") or self.settings.context

    def status_text(self) -> str:
        if self.state == "loading":
            return "Loading the model…"
        if self.state == "preparing":
            if self.progress:
                done, total = self.progress
                return f"{self.step}: {done / GB:.1f} of {total / GB:.1f} GB ({100 * done // total}%)"
            return f"{self.step or 'Preparing the model'}…"
        return ""

    def status(self) -> dict[str, Any]:
        modalities = self.props.get("modalities") or {}
        return {"engine": "mock" if self.settings.mock else "llama.cpp", "model": describe(self.settings),
                "state": self.state, "status": self.status_text(), "loaded": self.loaded, "busy": self.active > 0,
                "error": self.error or None,
                "context": self.context,
                "images": modalities.get("vision"), "video": modalities.get("video")}

    def _report(self, step: str, done: int = 0, total: int = 0) -> None:
        if step != self.step:
            print(f"{step}…", flush=True)
        self.step, self.progress = step, (done, total) if total else None

    # ------------------------------------------------------------------ in use or not

    def hold(self) -> Callable[..., None]:
        """Marks the engine as in use until the returned function is called, so that it isn't unloaded."""
        self.active += 1
        self._idle.clear()
        held = True

        def release(*_: Any) -> None:
            nonlocal held
            if held:
                held = False
                self.active -= 1
                if not self.active:
                    self._idle.set()

        return release

    async def unload(self, wait: bool = False) -> list[str]:
        """Stops the server, which frees its memory. Never interrupts a reply."""
        while True:
            while self.active:
                if not wait:
                    raise Busy
                await self._idle.wait()
            async with self._lock:
                if self.active:  # a reply got in first
                    continue
                name = self.loaded
                await self._stop()
                return [name] if name else []

    async def close(self) -> None:
        async with self._lock:
            await self._stop()

    # ------------------------------------------------------------------ starting and stopping

    async def ensure(self) -> None:
        """Starts the server if it isn't running, downloading the model first if needed."""
        async with self._lock:
            if self.running:
                return
            await self._stop()  # tidies up after a crash
            self.error, self.step, self.state = "", "", "preparing"
            try:
                files = ModelFiles("mock", Path("mock")) if self.settings.mock else await self.resolver.prepare(self._report)
                await self._start(files)
            except (ModelError, EngineError, OSError) as e:
                self.error = f"Could not start the model: {e}" if isinstance(e, OSError) else str(e)
                raise EngineError(self.error, 503) from e
            finally:
                if self.state != "ready":  # failed or cancelled
                    await self._stop()

    async def _start(self, files: ModelFiles) -> None:
        self.state = "loading"
        (self.settings.data_dir / "files").mkdir(parents=True, exist_ok=True)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        env, cwd = dict(os.environ), None
        if self.settings.mock:
            command = [sys.executable, "-m", "poly_chat.mock_server", "--port", str(port), "--ctx-size", str(self.settings.context)]
        else:
            command = build_command(self.settings, files, port)
            # llama.cpp looks for its libraries and GPU backends next to the program.
            cwd = str(Path(command[0]).parent)
            env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [cwd, env.get("LD_LIBRARY_PATH")]))
        print("Starting:", subprocess.list2cmdline(command), flush=True)
        self._log.clear()
        self._process = await asyncio.create_subprocess_exec(
            *command, cwd=cwd, env=env, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT, limit=2**20)
        end_with_this_process(self._process.pid)
        self._reader = asyncio.create_task(self._read_log(self._process))
        self._client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=httpx.Timeout(None, connect=10),
                                         headers={"accept-encoding": "identity"}, trust_env=False)
        while True:  # no time limit: a big model on a slow disk takes minutes
            if not self.running:
                await self._reader  # the rest of the log, which says why
                raise EngineError(self._explain_exit())
            try:
                if (await self._client.get("/health", timeout=5)).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.1)
        try:
            self.props = (await self._client.get("/props", timeout=30)).json()
        except (httpx.HTTPError, ValueError) as e:
            raise EngineError(f"The model server started but doesn't answer: {e or type(e).__name__}") from e
        self.files, self.state = files, "ready"

    async def _read_log(self, process: asyncio.subprocess.Process) -> None:
        while True:
            try:
                line = await process.stdout.readline()
            except ValueError:  # longer than the limit
                continue
            if not line:
                break
            text = line.decode("utf-8", "replace").rstrip()
            self._log.append(text)
            print(text, flush=True)
        await process.wait()
        if process is self._process and self.state == "ready":
            self.state, self.error = "stopped", self._explain_exit()

    def _explain_exit(self) -> str:
        log = "\n".join(self._log).lower()
        if any(s in log for s in ("out of memory", "failed to allocate", "unable to allocate")):
            return ("The model ran out of memory. Free the GPU, or set a smaller quant in POLY_CHAT_MODEL "
                    "or a smaller POLY_CHAT_CONTEXT.")
        code = self._process.returncode if self._process else None
        return f"The model server stopped (exit code {code}). The end of its log:\n" + "\n".join(list(self._log)[-8:])

    async def _stop(self) -> None:
        process, self._process = self._process, None
        client, self._client = self._client, None
        reader, self._reader = self._reader, None
        self.state, self.progress, self.props = "stopped", None, {}
        try:
            if process and process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 10)
                except asyncio.TimeoutError:
                    pass
        finally:  # also when cancelled while waiting
            if process and process.returncode is None:
                process.kill()
                await process.wait()
        if reader:
            await asyncio.wait({reader}, timeout=5)
            reader.cancel()
        if client:
            await client.aclose()

    # ------------------------------------------------------------------ requests

    @asynccontextmanager
    async def request(self, body: dict[str, Any], path: str = "/v1/chat/completions") -> AsyncIterator[httpx.Response]:
        """Sends a request to the running server. The response's body is still to be read."""
        if self._client is None:
            raise EngineError(self.error or "The model is not loaded", 503)
        reader = self._reader
        try:
            async with self._client.stream("POST", path, json=body) as response:
                yield response
        except httpx.HTTPError as e:
            if reader:  # if the server died, its log says why
                await asyncio.wait({reader}, timeout=1)
            raise EngineError(self.error or f"The model server stopped answering: {e or type(e).__name__}") from e

    async def stream(self, body: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        """The chunks of a streamed chat completion."""
        async with self.request(body | {"stream": True}) as response:
            if response.status_code != 200:
                raise EngineError(error_message(await response.aread()), response.status_code)
            async for line in sse_lines(response):
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                chunk = json.loads(data)
                if "error" in chunk:
                    raise EngineError(error_message(data.encode()))
                yield chunk
            raise httpx.ReadError("the reply was cut off")

    async def count_tokens(self, body: dict[str, Any]) -> Optional[int]:
        """How many tokens a chat completions request has, or None if the server can't say."""
        if self._client is None:
            return None
        try:
            response = await self._client.post("/v1/chat/completions/input_tokens", json=body)
            return int(response.json()["input_tokens"])
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None


async def sse_lines(response: httpx.Response) -> AsyncIterator[str]:
    """Like aiter_lines(), which also splits at characters that can be in the text, such as U+2028."""
    rest = b""
    async for chunk in response.aiter_bytes():
        *lines, rest = (rest + chunk).split(b"\n")
        for line in lines:
            yield line.decode("utf-8", "replace").rstrip("\r")


def error_message(body: bytes) -> str:
    """What llama-server's error answer says, for the user."""
    try:
        error = json.loads(body)["error"]
        message = error["message"] if isinstance(error, dict) else str(error)
    except (ValueError, KeyError, TypeError):
        message = body.decode("utf-8", "replace")[:500] or "The model server answered with an error"
    if "context size" in message:
        message += ". Start a new chat, or raise POLY_CHAT_CONTEXT."
    return message
