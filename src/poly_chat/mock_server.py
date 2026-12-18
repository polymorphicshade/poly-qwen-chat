"""A stand-in for llama-server: the same HTTP API, canned answers, no model and no GPU.

It runs as a separate process like the real one, so starting, streaming, stopping and unloading all
take the same path. Standard library only, to start quickly. To try the tools, write "search for ...",
"read https://..." or "calculate ...".
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DELAY = float(os.environ.get("POLY_CHAT_MOCK_DELAY") or 0.02)  # seconds per word


def text_of(message: dict) -> str:
    content = message.get("content") or ""
    return content if isinstance(content, str) else " ".join(p["text"] for p in content if p["type"] == "text")


def tokens(body: dict) -> int:
    """One to a word."""
    return sum(len(f"{text_of(m)} {m.get('reasoning_content') or ''}".split()) + 1 for m in body["messages"])


def tool_calls(body: dict) -> list[dict]:
    """The tools that the last message asks for, if it is the user's."""
    offered = {t["function"]["name"] for t in body.get("tools") or []} if body.get("tool_choice") != "none" else set()
    if not body["messages"] or body["messages"][-1]["role"] != "user":
        return []
    text, calls = text_of(body["messages"][-1]), []
    for name, key, pattern in (("web_search", "query", r"search for ([^.;]+)"), ("read_page", "url", r"read (https?://\S+)"),
                               ("calculate", "expression", r"calculate ([^;]+)")):
        calls += [{"index": len(calls) + i, "id": f"mock{len(calls) + i}", "type": "function",
                   "function": {"name": name, "arguments": json.dumps({key: found.strip()})}}
                  for i, found in enumerate(re.findall(pattern, text, re.I)) if name in offered]
    return calls


def answer(body: dict) -> tuple[str, str]:
    """The reasoning and the reply to a chat request."""
    last = next((m for m in reversed(body["messages"]) if m["role"] == "user"), {"content": ""})
    parts = last["content"] if isinstance(last["content"], list) else [{"type": "text", "text": last["content"]}]
    text = text_of(last)
    if text.startswith("Summarize our conversation so far"):
        return "", f"Mock summary of {len(body['messages']) - 1} messages."
    results = []
    for m in reversed(body["messages"]):
        if m["role"] != "tool":
            break
        results.insert(0, m["content"])
    if results:
        return "The tools have answered.", "The tools said:\n\n" + "\n\n".join(f"> {' '.join(r.split())[:300]}" for r in results)
    media = [p["type"].removesuffix("_url").removeprefix("input_") for p in parts if p["type"] != "text"]
    thinking = body.get("reasoning_effort") not in ("off", "none")
    reasoning = f"The user wrote {len(text.split())} words. The chat has {sum(m['role'] != 'system' for m in body['messages'])} messages." if thinking else ""
    seen = f" You attached: {', '.join(media)}." if media else ""
    return reasoning, (f"This is the **mock engine**, so no model is running.{seen} You said:\n\n> {text}\n\n"
                       "It can show `code` too:\n\n```python\nprint(\"hello\")\n```\n")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        pass

    def _json(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/props":
            self._json(200, {"modalities": {"vision": True, "video": True},
                             "default_generation_settings": {"n_ctx": self.server.context},
                             "chat_template_caps": {"supports_tools": True, "supports_tool_calls": True, "reasoning_effort_levels": ["off", "low", "high", "xhigh"]}})
        else:
            self._json(404, {"error": {"message": "Not found"}})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/chat/completions/input_tokens":
            return self._json(200, {"object": "response.input_tokens", "input_tokens": tokens(body)})
        if self.path != "/v1/chat/completions":
            return self._json(404, {"error": {"message": "Not found"}})
        if tokens(body) > self.server.context:
            return self._json(400, {"error": {"message": "the request exceeds the available context size"}})
        calls = tool_calls(body)
        reasoning, content = ("A tool can do this.", "Let me check.") if calls else answer(body)
        # For the tests: the two ways a real server lets a reply down.
        if "context overflow" in content:
            return self._json(400, {"error": {"message": "the request exceeds the available context size"}})
        if "engine crash" in content:
            os._exit(3)
        count = len((reasoning + " " + content).split())
        timings = {"prompt_n": tokens(body), "cache_n": 0, "predicted_n": count,
                   "predicted_per_second": 1 / DELAY if DELAY else 1000.0}
        if not body.get("stream"):
            time.sleep(count * DELAY)
            message = {"role": "assistant", "content": content, "reasoning_content": reasoning}
            if calls:
                message["tool_calls"] = calls
            return self._json(200, {"object": "chat.completion", "model": "mock", "timings": timings,
                                    "choices": [{"index": 0, "finish_reason": "tool_calls" if calls else "stop", "message": message}]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def send(delta: dict, finish=None, **more) -> None:
            chunk = {"object": "chat.completion.chunk", "model": "mock",
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            self.wfile.write(f"data: {json.dumps(chunk | more)}\n\n".encode())
            self.wfile.flush()

        try:
            send({"role": "assistant", "content": None})
            for field, text in (("reasoning_content", reasoning), ("content", content)):
                words = text.split(" ") if text else []
                for i, word in enumerate(words):
                    send({field: word + (" " if i < len(words) - 1 else "")})
                    time.sleep(DELAY)
            for call in calls:  # the arguments come in pieces, as from a real model
                whole = call["function"]["arguments"]
                send({"tool_calls": [call | {"function": call["function"] | {"arguments": whole[:5]}}]})
                send({"tool_calls": [{"index": call["index"], "function": {"arguments": whole[5:]}}]})
            send({}, "tool_calls" if calls else "stop", timings=timings)
            self.wfile.write(b"data: [DONE]\n\n")
        except OSError:
            pass  # the client stopped listening


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--ctx-size", type=int, default=65536)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    server.context = args.ctx_size
    print(f"Mock engine on port {args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
