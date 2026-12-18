import os
import re
import socket
import subprocess
import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient

from conftest import read_events
from poly_chat import store as store_module
from poly_chat.app import create_app

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


def say(client, chat, text, **more):
    r = client.post(f"/api/chats/{chat}/messages", json={"text": text, "stream": False, **more})
    assert r.status_code == 200, r.text
    return r.json()


def wait_for(condition, timeout=10):
    end = time.time() + timeout
    while not condition():
        assert time.time() < end, "timed out"
        time.sleep(0.02)


def test_a_chat(client, chat):
    reply = say(client, chat, "Hello there, this is the first message")
    assert reply["status"] == "done" and "> Hello there" in reply["content"] and "7 words" in reply["reasoning"]
    assert reply["stats"]["tokens"] > 0 and reply["stats"]["context_used"] > reply["stats"]["tokens"]
    say(client, chat, "And another")
    got = client.get(f"/api/chats/{chat}").json()
    assert got["title"] == "Hello there, this is the first message" and not got["running"]
    assert [m["role"] for m in got["messages"]] == ["user", "assistant"] * 2
    assert "has 3 messages" in got["messages"][3]["reasoning"]  # the model saw the whole chat


def test_streaming(client, chat):
    with client.stream("POST", f"/api/chats/{chat}/messages", json={"text": "Hi", "effort": "low"}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        events = read_events(r)
    assert events[0]["type"] == "start" and events[0]["message"]["status"] == "running"
    done = events[-1]["message"]
    assert events[-1]["type"] == "done" and done["status"] == "done"
    for field in ("reasoning", "content"):
        assert events[0]["message"][field] + "".join(e["text"] for e in events if e["type"] == field) == done[field] != ""
    assert client.get(f"/api/chats/{chat}").json()["messages"][-1] == done
    assert client.get(f"/api/chats/{chat}/stream").status_code == 204


def test_thinking_off(client, chat):
    assert say(client, chat, "Hi", effort="off")["reasoning"] == ""
    assert client.post(f"/api/chats/{chat}/messages", json={"text": "Hi", "effort": "max"}).status_code == 422


def test_list_rename_delete(client):
    first, second = (client.post("/api/chats").json()["id"] for _ in range(2))
    say(client, first, "x" * 30 + " " + "y" * 40)
    chats = client.get("/api/chats").json()["chats"]
    assert [c["id"] for c in chats] == [first, second]  # most recently used first
    assert chats[0]["title"] == "x" * 30 + "…" and chats[1]["title"] == "New chat"
    assert client.patch(f"/api/chats/{first}", json={"title": " Mine "}).json()["title"] == "Mine"
    say(client, first, "more")
    assert client.get(f"/api/chats/{first}").json()["title"] == "Mine"
    client.delete(f"/api/chats/{first}")
    assert client.get(f"/api/chats/{first}").status_code == 404
    assert [c["id"] for c in client.get("/api/chats").json()["chats"]] == [second]


def test_regenerate(client, chat):
    assert client.post(f"/api/chats/{chat}/regenerate").status_code == 400
    old = say(client, chat, "Hi")
    new = client.post(f"/api/chats/{chat}/regenerate", json={"stream": False, "effort": "off"}).json()
    assert new["id"] != old["id"] and new["reasoning"] == ""
    last = client.get(f"/api/chats/{chat}").json()["messages"][1:]
    assert [m["id"] for m in last] == [new["id"]] and last[0]["versions"] == [old["id"], new["id"]]
    say(client, chat, "Go on")
    got = client.post(f"/api/chats/{chat}/version", json={"message_id": old["id"]}).json()["messages"]
    assert [m["id"] for m in got][1:] == [old["id"]] and got[1]["content"] == old["content"]


def test_attachments(client, chat, settings):
    image = client.post("/api/files", files={"file": ("cat.PNG", PNG, "image/png")}).json()
    video = client.post("/api/files", files={"file": ("noname", b"1234", "video/mp4")}).json()
    assert (image["kind"], video["kind"]) == ("image", "video") and image["id"].endswith(".png") and video["id"].endswith(".mp4")
    reply = say(client, chat, "", attachments=[image["id"], video["id"]])
    assert "You attached: image, video" in reply["content"]
    assert client.get(f"/api/chats/{chat}").json()["title"] == "cat.PNG"
    got = client.get(f"/api/files/{image['id']}")
    assert got.content == PNG and got.headers["content-type"] == "image/png" and got.headers["x-content-type-options"] == "nosniff"
    assert client.get(f"/api/files/{video['id']}", headers={"range": "bytes=1-2"}).content == b"23"  # for seeking
    client.delete(f"/api/chats/{chat}")
    assert client.get(f"/api/files/{image['id']}").status_code == 404 and not list((settings.data_dir / "files").iterdir())


def test_bad_requests(client, chat):
    assert client.post("/api/files", files={"file": ("a.zip", b"PK\x03\x04\x00\x00", "application/zip")}).status_code == 415
    assert client.post("/api/files", files={"file": ("a.png", b"", "image/png")}).status_code == 400
    assert client.post(f"/api/chats/{chat}/messages", json={"text": "  "}).status_code == 400
    assert client.post(f"/api/chats/{chat}/messages", json={"attachments": ["../chats.db"]}).status_code == 400
    assert client.post("/api/chats/nope/messages", json={"text": "Hi"}).status_code == 404
    assert client.get(f"/api/chats/{chat}").json()["messages"] == []


def test_unload_and_reload(client, chat):
    assert client.get("/api/health").json()["loaded"] is None
    assert client.post("/api/unload").json()["unloaded"] == []
    say(client, chat, "Hi")
    health = client.get("/api/health").json()
    assert health["loaded"] == "mock" and health["state"] == "ready" and health["images"] and not health["busy"]
    process = client.app.state.engine._process
    assert client.post("/api/unload").json()["unloaded"] == ["mock"]
    assert process.returncode is not None  # really gone, and its memory with it
    assert client.get("/api/health").json()["loaded"] is None
    assert say(client, chat, "Again")["status"] == "done"
    assert client.post("/api/unload").json()["unloaded"] == ["mock"]
    assert client.post("/api/load").json()["loaded"] == "mock"


def in_background(work):
    out = []
    thread = threading.Thread(target=lambda: out.append(work()))
    thread.start()
    return thread, out


def test_unload_never_interrupts_a_reply(client, chat, monkeypatch):
    monkeypatch.setenv("POLY_CHAT_MOCK_DELAY", "0.03")
    thread, reply = in_background(lambda: say(client, chat, "Take your time"))
    wait_for(lambda: client.get("/api/health").json()["loaded"])
    assert client.get("/api/health").json()["busy"]
    assert client.post("/api/unload").status_code == 409
    assert client.post(f"/api/chats/{chat}/messages", json={"text": "Me too"}).status_code == 409  # one at a time
    assert client.post("/api/unload?wait=true").json()["unloaded"] == ["mock"]
    thread.join()
    assert reply[0]["status"] == "done"


def test_stop_keeps_the_text(client, chat, monkeypatch):
    monkeypatch.setenv("POLY_CHAT_MOCK_DELAY", "0.05")
    thread, reply = in_background(lambda: say(client, chat, "A long story please"))
    wait_for(lambda: client.get(f"/api/chats/{chat}").json()["messages"][-1:] and client.get(f"/api/chats/{chat}").json()["messages"][-1]["content"])
    stopped = client.post(f"/api/chats/{chat}/stop").json()["stopped"]
    thread.join()
    assert stopped["status"] == "stopped" and stopped["content"] and reply[0] == stopped
    assert client.get(f"/api/chats/{chat}").json()["messages"][-1] == stopped
    assert not client.get("/api/health").json()["busy"] and client.post(f"/api/chats/{chat}/stop").json() == {"stopped": None}


def test_a_second_viewer_gets_the_whole_reply(client, chat, monkeypatch):
    monkeypatch.setenv("POLY_CHAT_MOCK_DELAY", "0.03")
    thread, reply = in_background(lambda: say(client, chat, "Hi"))
    wait_for(lambda: client.get(f"/api/chats/{chat}").json()["messages"][-1:] and client.get(f"/api/chats/{chat}").json()["messages"][-1]["content"])
    with client.stream("GET", f"/api/chats/{chat}/stream") as r:
        events = read_events(r)
    thread.join()
    written = events[0]["message"]["content"]
    assert written and written + "".join(e["text"] for e in events if e["type"] == "content") == reply[0]["content"]


def test_errors_are_kept_with_the_reply(client, chat):
    reply = say(client, chat, "context overflow")
    assert reply["status"] == "error" and "raise POLY_CHAT_CONTEXT" in reply["error"]
    reply = say(client, chat, "engine crash")
    assert reply["status"] == "error" and "exit code 3" in reply["error"]
    health = client.get("/api/health").json()
    assert health["loaded"] is None and "exit code 3" in health["error"] and not health["busy"]
    reply = say(client, chat, "Are you back?")  # it starts again by itself, and failed replies aren't sent to the model
    assert reply["status"] == "done" and "has 3 messages" in reply["reasoning"]
    assert client.get("/api/health").json()["error"] is None


def test_openai_api(client, monkeypatch):
    body = {"messages": [{"role": "user", "content": "Hi"}], "top_k": 5}
    got = client.post("/v1/chat/completions", json=body).json()
    assert "> Hi" in got["choices"][0]["message"]["content"]
    assert client.get("/v1/models").json()["data"][0]["id"] == "mock"
    sent = []
    monkeypatch.setattr(client.app.state.engine, "request", lambda body, real=client.app.state.engine.request: (sent.append(body), real(body))[1])
    client.post("/v1/chat/completions", json=body)
    assert sent == [body]  # no fields the caller left out
    monkeypatch.undo()
    with client.stream("POST", "/v1/chat/completions", json=body | {"stream": True}) as r:
        assert r.headers["content-type"].startswith("text/event-stream") and client.post("/api/unload").status_code == 409
        assert list(r.iter_lines())[-2] == "data: [DONE]"
    assert not client.get("/api/health").json()["busy"] and client.get("/api/chats").json()["chats"] == []
    assert client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "context overflow"}]}).status_code == 400
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "engine crash"}]})
    assert r.status_code == 502 and "exit code 3" in r.json()["error"]["message"]
    assert client.post("/api/unload").status_code == 200  # nothing is left marked as in use


def test_a_model_that_cannot_start(settings):
    settings.engine, settings.model = "llama", "./missing.gguf"
    with TestClient(create_app(settings)) as client:
        chat = client.post("/api/chats").json()["id"]
        reply = say(client, chat, "Hi")
        assert reply["status"] == "error" and "does not exist" in reply["error"]
        r = client.post("/api/load")
        assert r.status_code == 503 and "does not exist" in r.json()["detail"]
        assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 503
        health = client.get("/api/health").json()
        assert health["ok"] and health["state"] == "stopped" and "does not exist" in health["error"] and not health["busy"]


def test_history_survives_a_restart(settings, monkeypatch):
    with TestClient(create_app(settings)) as client:
        chat = client.post("/api/chats").json()["id"]
        say(client, chat, "Remember me")
        unused = client.post("/api/files", files={"file": ("a.png", PNG, "image/png")}).json()["id"]
    store = store_module.Store(settings.data_dir)
    store.add_message(chat, "assistant", "half a rep", status="running")  # as after a crash
    store.close()
    monkeypatch.setattr(store_module, "DAY", -1)
    with TestClient(create_app(settings)) as client:
        messages = client.get(f"/api/chats/{chat}").json()["messages"]
        assert [m["status"] for m in messages] == ["done", "done", "stopped"]
        assert client.get(f"/api/files/{unused}").status_code == 404


def test_the_page(client):
    page = client.get("/")
    assert "Qwen <span>Chat</span>" in page.text and "Poly" not in page.text
    for path in ("app.js", "markdown.js", "styles.css", "vendor/katex.min.js", "vendor/katex.min.css", "vendor/highlight.min.js"):
        assert f"/static/{path}" in page.text and client.get(f"/static/{path}").status_code == 200
    assert client.get("/openapi.json").json()["info"]["title"] == "Qwen Chat"


def test_preload(settings):
    with TestClient(create_app(settings, preload=True)) as client:
        wait_for(lambda: client.get("/api/health").json()["loaded"] == "mock")


@pytest.mark.skipif(sys.platform != "win32", reason="in Docker, the container ends everything in it")
def test_the_engine_ends_when_the_app_is_killed(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = os.environ | {"POLY_CHAT_ENGINE": "mock", "POLY_CHAT_DATA_DIR": str(tmp_path), "PYTHONUNBUFFERED": "1"}
    app = subprocess.Popen([sys.executable, "-m", "poly_chat", "serve", "--port", str(port), "--preload"], env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8")
    engine = None

    def engine_answers():
        with socket.socket() as s:
            s.settimeout(1)
            return s.connect_ex(("127.0.0.1", engine)) == 0

    try:
        for line in app.stdout:
            if found := re.search(r"mock_server --port (\d+)", line):
                engine = int(found[1])
                break
        assert engine, "the app ended without starting its engine"
        deadline = time.time() + 15
        while not engine_answers():
            assert time.time() < deadline
            time.sleep(0.05)
    finally:
        app.kill()
        app.wait()
    deadline = time.time() + 5
    while engine_answers():
        assert time.time() < deadline, "the engine is still running"
        time.sleep(0.05)
