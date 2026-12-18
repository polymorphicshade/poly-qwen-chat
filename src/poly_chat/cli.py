"""The poly-chat command."""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Optional

from .config import Settings


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="poly-chat", description="Chat with Qwen4-35B-A3B and similar models. "
                                     "Settings come from POLY_CHAT_* environment variables; see README.md.")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="run the web UI and API")
    serve.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow other machines (default: %(default)s)")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--preload", action="store_true", help="load the model at startup instead of with the first message")
    download = commands.add_parser("download", help="download (and convert) the model without loading it")
    for command in (serve, download):
        command.add_argument("--model", help="instead of POLY_CHAT_MODEL")
    args = parser.parse_args(argv)

    try:
        settings = Settings.from_env()
    except ValueError as e:
        sys.exit(str(e))
    if args.model:
        settings.model = args.model

    if args.command == "download":
        return asyncio.run(_download(settings))

    import uvicorn

    from .app import create_app

    if settings.mock:
        why = "No llama-server found: using" if settings.engine == "auto" else "Using"
        print(f"{why} the mock engine, which only gives canned answers. See README.md.", flush=True)
    uvicorn.run(create_app(settings, preload=args.preload), host=args.host, port=args.port, timeout_graceful_shutdown=5)


async def _download(settings: Settings) -> None:
    from .models import GB, ModelError, Resolver

    shown = ""

    def report(step: str, done: int = 0, total: int = 0) -> None:
        nonlocal shown
        text = f"{step}: {100 * done // total}% of {total / GB:.1f} GB" if total else step
        if text != shown:
            shown = text
            print(text, flush=True)

    try:
        files = await Resolver(settings).prepare(report)
    except ModelError as e:
        sys.exit(str(e))
    print(f"Ready: {files.model}\n" + (f"Vision: {files.mmproj}" if files.mmproj else "No mmproj found: text only"))
