"""Tools, documents, versions of messages, presets, summaries, search and export."""

import asyncio
import io
import json
import sqlite3
import zipfile

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from conftest import read_events
from poly_chat import app as app_module
from poly_chat import store as store_module
from poly_chat import tools, web_pages
from poly_chat.app import create_app
from poly_chat.config import Settings
from poly_chat.documents import DocumentError, read_document
from poly_chat.replies import build_request
from poly_chat.tools import ToolError, Tools, calculate, clean_search_url

PAGE = """<html><head><title>Tea  time</title><style>p{}</style></head><body><nav>Home <a href=/>About</a></nav>
<main><h1>Green tea</h1><p>Steep at <b>80</b>&nbsp;degrees
for two minutes.</p><ul><li>Cheap</li><li>Good</li></ul><pre>a
  b</pre><table><tr><th>Kind</th><th>C</th></tr><tr><td>Sencha</td><td>75</td></tr></table></main>
<script>alert(1)</script><footer>Imprint</footer></body></html>"""
RESULTS = {"results": [{"title": "Tea", "url": "https://tea.example/", "content": "All about  tea", "publishedDate": "2026-12-01T00:00:00"}],
           "answers": [], "infoboxes": [], "unresponsive_engines": []}


def say(client, chat, text, **more):
    r = client.post(f"/api/chats/{chat}/messages", json={"text": text, "stream": False, **more})
    assert r.status_code == 200, r.text
    return r.json()


def pdf(*pages):
    """A PDF with these texts; an empty one gives a page with nothing but a grey box, like a scan."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Count {len(pages)} /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(len(pages)))}] >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(pages):
        drawing = f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET" if text else "0.5 g 100 100 200 300 re f"
        objects += [f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>",
                    f"<< /Length {len(drawing)} >>\nstream\n{drawing}\nendstream"]
    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    table = "".join(f"{o:010} 00000 n \n" for o in offsets)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(out)}\n%%EOF"
    return out.encode("latin-1")


def upload(client, name, data, kind="application/octet-stream"):
    r = client.post("/api/files", files={"file": (name, data, kind)})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture()
def web(monkeypatch):
    """A small internet: 10.0.0.5 is a SearXNG on the local network, and tea.example a public site."""
    asked = []

    def answer(request):
        asked.append(request)
        if request.url.path == "/search":
            return httpx.Response(200, json=RESULTS)
        if request.url.path == "/moved":
            return httpx.Response(302, headers={"location": "/page"})
        if request.url.path == "/inside":
            return httpx.Response(302, headers={"location": "http://router.local/admin"})
        if request.url.path == "/page":
            return httpx.Response(200, html=PAGE)
        return httpx.Response(404)

    async def lookup(host, port, **_):
        known = {"tea.example": "93.184.215.14", "router.local": "192.168.1.1", "localhost": "127.0.0.1"}
        address = known.get(host, host)
        if not address[0].isdigit():
            raise OSError("unknown host")
        return [(2, 1, 6, "", (address, port))]

    class Loop:
        getaddrinfo = staticmethod(lookup)

    monkeypatch.setattr(web_pages.asyncio, "get_running_loop", lambda: Loop)
    transport = httpx.MockTransport(answer)
    transport.asked = asked
    return transport


# ---------------------------------------------------------------------------- tools


def run(tool_box, name, **arguments):
    return asyncio.run(tool_box.run(name, json.dumps(arguments)))


def test_calculator():
    for expression, result in {"2 + 3 * 4": "14", "0.1 + 0.2": "0.3", "2^10": "1024", "-7 // 2": "-4", "sqrt(2)": "1.4142135623731", "math.pi * 2": "6.28318530717959",
                               "round(10/3, 2)": "3.33", "factorial(20)": "2432902008176640000", "max(1, 2.5)": "2.5", "5 % 3": "2"}.items():
        assert calculate(expression)[:14] == result[:14], expression
    for bad in ("", "1 +", "1/0", "__import__('os')", "(1).real", "'a' * 9", "9**9**9", "10**5000", "factorial(10**6)", "[1]*9", "open('x')",
                "sqrt(-1)", "lambda: 1", "True + 1", "1" * 2000, "(" * 500, "math.factorial.x", "x.sqrt(4)", "2**4000 * 2**12000"):
        with pytest.raises(ToolError):
            calculate(bad)


def test_reading_a_page(web):
    box = Tools(lambda: "", transport=web)
    text = run(box, "read_page", url="https://tea.example/moved")
    assert text.startswith("https://tea.example/page\n\nTea time\n\n# Green tea")
    assert "Steep at 80 degrees for two minutes." in text and "- Cheap\n- Good" in text and "a\n  b" in text and "Sencha | 75" in text
    assert not any(word in text for word in ("Imprint", "alert", "About", "p{}"))
    sent = web.asked[0]
    assert sent.url.host == "93.184.215.14" and sent.headers["host"] == "tea.example" and sent.extensions["sni_hostname"] == "tea.example"
    short = Tools(lambda: "", max_chars=20, transport=web)
    assert "Continue with start=20" in run(short, "read_page", url="https://tea.example/page")
    assert run(short, "read_page", url="https://tea.example/page", start=18).split("\n\n", 1)[1].startswith("tea")


def test_only_public_pages_are_read(web):
    box = Tools(lambda: "", transport=web)
    for url in ("http://router.local/", "http://127.0.0.1:8000/api/chats", "http://localhost/", "http://169.254.169.254/latest", "http://10.0.0.5/",
                "http://[::1]/", "https://tea.example/inside", "file:///etc/passwd", "nonsense", "http://"):
        with pytest.raises(ToolError):
            run(box, "read_page", url=url)
    assert [r.url.path for r in web.asked] == ["/inside"]  # the only one that got as far as a request
    public = {"8.8.8.8": True, "2606:4700::1111": True, "100.64.0.1": False, "0.0.0.0": False, "224.0.0.1": False, "::ffff:192.168.1.1": False,
              "64:ff9b::7f00:1": False, "2002:7f00:1::": False, "fd00::1": False, "fe80::1%eth0": False}
    assert {a: web_pages.is_public(a) for a in public} == public


def test_web_search(web):
    box = Tools(lambda: "http://10.0.0.5:8080", transport=web)
    assert run(box, "web_search", query="tea", time_range="month") == "1. Tea (2026-12-01)\nhttps://tea.example/\nAll about tea"
    assert dict(web.asked[0].url.params) == {"q": "tea", "format": "json", "time_range": "month"}
    assert [t["function"]["name"] for t in box.definitions()] == ["web_search", "read_page", "calculate"]
    assert [t["function"]["name"] for t in Tools(lambda: "").definitions()] == ["read_page", "calculate"]
    for status, hint in ((403, "must list json"), (429, "limiter"), (500, "500")):
        with pytest.raises(ToolError, match=hint):
            asyncio.run(tools.search("http://10.0.0.5", "x", transport=httpx.MockTransport(lambda _: httpx.Response(status))))
    with pytest.raises(ToolError, match="doesn't answer like"):
        asyncio.run(tools.search("http://10.0.0.5", "x", transport=httpx.MockTransport(lambda _: httpx.Response(200, html="<html>"))))
    with pytest.raises(ToolError, match="no tool called web_search"):
        run(Tools(lambda: ""), "web_search", query="x")
    with pytest.raises(ToolError, match="not a JSON object"):
        asyncio.run(box.run("web_search", '{"query": "cut o'))


def test_search_addresses():
    for typed, clean in {"": "", "box:8080": "http://box:8080", "https://s.example/": "https://s.example", "http://s.example/search?q=1": "http://s.example",
                         "http://s.example/searx/": "http://s.example/searx", "http://me:pw@box": "http://me:pw@box"}.items():
        assert clean_search_url(typed) == clean
    for bad in ("ftp://box", "http://"):
        with pytest.raises(ValueError):
            clean_search_url(bad)


def test_a_reply_that_uses_tools(client, chat):
    with client.stream("POST", f"/api/chats/{chat}/messages", json={"text": "calculate 6 * 7; calculate 1/0; search for tea"}) as r:
        events = read_events(r)
    reply = events[-1]["message"]
    (step,) = reply["steps"]  # no web search, because there is no SearXNG
    assert step["content"] == "Let me check." and step["reasoning"] and [c["result"] for c in step["calls"]][0] == "42"
    assert step["calls"][1]["error"] and "division" in step["calls"][1]["result"]
    assert "> 42" in reply["content"] and "division" in reply["content"] and reply["status"] == "done"
    kinds = [e["type"] for e in events]
    assert kinds.count("step") == 1 and kinds.count("tool") == 2 and all(c["result"] is None for c in events[kinds.index("step")]["step"]["calls"])
    assert client.get(f"/api/chats/{chat}").json()["messages"][-1] == reply
    again = say(client, chat, "And now?")  # the model sees the tool calls of earlier replies
    assert "has 6 messages" in again["reasoning"]
    assert say(client, chat, "calculate 1 + 1", tools=False)["steps"] == []


def test_endless_tool_use_comes_to_an_end(client, chat, monkeypatch):
    real = client.app.state.engine.stream

    async def stream(body):
        if body.get("tool_choice") == "none":
            async for chunk in real(body):
                yield chunk
        else:
            yield {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "calculate", "arguments": '{"expression": "1"}'}}]}}]}

    monkeypatch.setattr(client.app.state.engine, "stream", stream)
    reply = say(client, chat, "Hi")
    assert len(reply["steps"]) == 12 and reply["content"] and len({c["id"] for s in reply["steps"] for c in s["calls"]}) == 12


def test_arguments_the_model_wrote_wrong_are_not_sent_back():
    calls = [{"id": str(i), "name": "calculate", "arguments": a, "result": "Error"} for i, a in enumerate(('{"expression": "1', "[]", "", '{"a": 1}'))]
    reply = {"role": "assistant", "content": "", "reasoning": "", "attachments": [], "steps": [{"content": "", "reasoning": "", "calls": calls}]}
    sent = build_request([reply], "high")["messages"][0]["tool_calls"]
    assert [c["function"]["arguments"] for c in sent] == ["{}", "{}", "{}", '{"a": 1}']


def test_the_model_knows_the_date(client, chat, monkeypatch):
    seen = []
    real = client.app.state.engine.stream
    monkeypatch.setattr(client.app.state.engine, "stream", lambda body: (seen.append(body), real(body))[1])
    say(client, chat, "Hi", utc_offset=-420)
    say(client, chat, "Hi", tools=False)
    assert seen[0]["messages"][0]["content"].startswith("Today is ") and [m["role"] for m in seen[1]["messages"]] == ["user", "assistant", "user"]


# ---------------------------------------------------------------------------- documents


def test_documents(client, chat, settings):
    code = upload(client, "app.ts", "const a = 1;\r\nconst b = 'é';\n".encode(), "video/mp2t")
    assert code["kind"] == "document" and code["note"] == "2 lines"
    paper = upload(client, "Paper.PDF", pdf("The first page has enough text", "", "And this is the third page"))
    assert paper["kind"] == "document" and paper["note"] == "3 pages, 1 scanned" and paper["type"] == "application/pdf"
    reply = say(client, chat, "What is this?", attachments=[code["id"], paper["id"]])
    assert '<document name="app.ts"> const a = 1; const b = \'é\'; </document>' in " ".join(reply["content"].split())
    assert "[Page 1] The first page has enough text [Page 2]" in " ".join(reply["content"].split()) and "You attached: image" in reply["content"]
    got = client.get(f"/api/files/{code['id']}")
    assert got.headers["content-type"] == "text/plain; charset=utf-8" and got.headers["x-content-type-options"] == "nosniff"
    (scan,) = (settings.data_dir / "files").glob("*.jpg")
    assert max(Image.open(scan).size) == 1600
    client.delete(f"/api/chats/{chat}")
    assert not list((settings.data_dir / "files").iterdir())


def test_documents_that_cannot_be_read(client, settings, tmp_path):
    for name, data, hint in (("a.zip", b"PK\x00\x01", "kind of file"), ("a.txt", b"  \n", "empty"), ("a.pdf", b"%PDF-1.4 broken", "damaged"),
                             ("long.txt", b"word " * 60000, "too long")):
        r = client.post("/api/files", files={"file": (name, data)})
        assert r.status_code == 415 and hint in r.json()["detail"], r.text
    assert not list((settings.data_dir / "files").iterdir())
    for data, text in (("grün".encode("cp1252"), "grün"), ("grün".encode("utf-16"), "grün"), ("\ufeffgrün".encode(), "grün")):
        (tmp_path / "x").write_bytes(data)
        assert read_document(tmp_path / "x", "x", 1000).parts == [{"text": text}]
    (tmp_path / "x").write_bytes(pdf(*[""] * 3))
    with pytest.raises(DocumentError, match="6,000 tokens"):
        read_document(tmp_path / "x", "x", 5000)
    assert not list(tmp_path.glob("*.jpg"))


# ---------------------------------------------------------------------------- versions


def test_editing_a_message(client, chat):
    say(client, chat, "One")
    second = say(client, chat, "Two")
    path = client.get(f"/api/chats/{chat}").json()["messages"]
    say(client, chat, "Other", edit_of=path[0]["id"])
    new = client.get(f"/api/chats/{chat}").json()["messages"]
    assert [m["content"] for m in new if m["role"] == "user"] == ["Other"] and "has 1 messages" in new[1]["reasoning"]
    assert new[0]["versions"] == [path[0]["id"], new[0]["id"]]
    back = client.post(f"/api/chats/{chat}/version", json={"message_id": path[0]["id"]}).json()
    assert back["messages"][-1]["id"] == second["id"] and len(back["messages"]) == 4  # with everything after it
    say(client, chat, "Three")
    assert len(client.get(f"/api/chats/{chat}").json()["messages"]) == 6
    assert client.post(f"/api/chats/{chat}/messages", json={"text": "x", "edit_of": second["id"]}).status_code == 400
    assert client.post(f"/api/chats/{chat}/version", json={"message_id": 999}).status_code == 404


def test_a_failed_reply_is_not_kept_as_a_version(client, chat):
    failed = say(client, chat, "context overflow")
    assert failed["status"] == "error"
    again = client.post(f"/api/chats/{chat}/regenerate", json={"stream": False}).json()
    assert again["versions"] == [again["id"]]


def test_chats_from_the_first_version_are_kept(settings):
    settings.data_dir.mkdir()
    db = sqlite3.connect(settings.data_dir / "chats.db")
    db.executescript(store_module.SCHEMA)
    for chat in ("a", "b"):
        db.execute("INSERT INTO chats VALUES (?, ?, 1, 2)", (chat, f"Chat {chat}"))
    for chat, role, text in (("a", "user", "Hello"), ("b", "user", "Other"), ("a", "assistant", "Hi"), ("a", "user", "Bye")):
        db.execute("INSERT INTO messages (chat_id, role, content, created) VALUES (?, ?, ?, 3)", (chat, role, text))
    db.commit()
    db.close()
    for _ in range(2):  # and again once it has been converted
        with TestClient(create_app(settings)) as client:
            messages = client.get("/api/chats/a").json()["messages"]
            assert [m["content"] for m in messages][:3] == ["Hello", "Hi", "Bye"] and messages[0]["versions"] == [messages[0]["id"]]
            assert len(client.get("/api/presets").json()["presets"]) == 2
            say(client, "a", "Still there?")
    assert len(messages) == 5


# ---------------------------------------------------------------------------- presets and settings


def test_presets(client, monkeypatch):
    seen = []
    real = client.app.state.engine.stream
    monkeypatch.setattr(client.app.state.engine, "stream", lambda body: (seen.append(body["messages"][0]["content"]), real(body))[1])
    assert [p["name"] for p in client.get("/api/presets").json()["presets"]] == ["Coder", "Translator"]
    assert client.post("/api/chats").json()["preset_id"] is None
    pirate = client.post("/api/presets", json={"name": "Pirate", "text": "Talk like a pirate", "default": True}).json()
    chat = client.post("/api/chats").json()
    assert pirate["default"] and chat["preset_id"] == pirate["id"]
    assert client.post("/api/chats", json={"preset_id": None}).json()["preset_id"] is None
    say(client, chat["id"], "Hi")
    changed = client.put(f"/api/presets/{pirate['id']}", json={"name": "Pirate", "text": "Arr"}).json()
    assert not changed["default"] and client.post("/api/chats").json()["preset_id"] is None
    say(client, chat["id"], "Hi", tools=False)
    assert client.patch(f"/api/chats/{chat['id']}", json={"title": "New"}).json()["preset_id"] == pirate["id"]
    client.delete(f"/api/presets/{pirate['id']}")
    assert client.get(f"/api/chats/{chat['id']}").json()["preset_id"] is None
    say(client, chat["id"], "Hi", tools=False)
    assert seen[0].startswith("Talk like a pirate\n\nToday is") and seen[1:] == ["Arr", "Hi"]
    assert client.patch(f"/api/chats/{chat['id']}", json={"preset_id": 99}).status_code == 404
    assert client.post("/api/presets", json={"name": " ", "text": "x"}).status_code == 400


def test_search_settings(settings, monkeypatch):
    settings.searxng_url = "http://me:secret@box:8080"
    tried = []

    async def search(url, query, *_):
        tried.append(url)
        return "1. Found" if "box" in url else "Nothing was found."

    monkeypatch.setattr(app_module, "search", search)
    with TestClient(create_app(settings)) as client:
        got = client.get("/api/settings")
        assert got.json() == {"searxng_url": "http://me:***@box:8080", "searxng_url_from_env": True, "searxng_url_in_env": "http://me:***@box:8080"}
        assert client.post("/api/settings/test-search", json={"searxng_url": "http://me:***@box:8080"}).json() == {"ok": True}
        assert client.patch("/api/settings", json={"searxng_url": "http://me:***@box:8080"}).json()["searxng_url_from_env"]  # no change
        changed = client.patch("/api/settings", json={"searxng_url": "other:99/search"}).json()
        assert changed["searxng_url"] == "http://other:99" and not changed["searxng_url_from_env"]
        assert "without results" in client.post("/api/settings/test-search").json()["detail"]
        assert client.patch("/api/settings", json={"searxng_url": "ftp://x"}).status_code == 400
    with TestClient(create_app(settings)) as client:  # it is remembered
        assert client.get("/api/settings").json()["searxng_url"] == "http://other:99"
        assert client.patch("/api/settings", json={"searxng_url": ""}).json()["searxng_url"] == ""  # off, whatever .env says
        assert client.post("/api/settings/test-search").status_code == 400
        assert client.patch("/api/settings", json={"searxng_url": None}).json()["searxng_url_from_env"]
    assert tried == ["http://me:secret@box:8080", "http://other:99"]
    assert Settings.from_env({"POLY_CHAT_SEARXNG_URL": "box:8080/"}).searxng_url == "http://box:8080"
    with pytest.raises(ValueError, match="POLY_CHAT_SEARXNG_URL"):
        Settings.from_env({"POLY_CHAT_SEARXNG_URL": "ftp://box"})


# ---------------------------------------------------------------------------- long chats


@pytest.fixture()
def small(settings):
    settings.context = 400
    with TestClient(create_app(settings)) as client:
        yield client


def test_a_long_chat_is_summarized(small):
    chat = small.post("/api/chats").json()["id"]
    for i in range(8):
        reply = say(small, chat, f"Message {i} " + "word " * 40, tools=False)
        assert reply["status"] == "done", reply["error"]
    messages = small.get(f"/api/chats/{chat}").json()["messages"]
    assert len(messages) == 16  # nothing is lost
    summarized = [m for m in messages if m["summary"]]
    assert summarized and summarized[0]["role"] == "user" and summarized[0]["summary"].startswith("Mock summary of")
    assert reply["stats"]["context_used"] <= 400
    last = messages[-2]
    say(small, chat, "Edited", edit_of=last["id"], tools=False)
    assert small.get(f"/api/chats/{chat}").json()["messages"][-2]["summary"] == last["summary"]


def test_messages_too_long_to_summarize_whole(small, monkeypatch):
    chat = small.post("/api/chats").json()["id"]
    say(small, chat, "word " * 290, tools=False)
    reply = say(small, chat, "word " * 50, tools=False)
    assert reply["status"] == "done", reply["error"]
    assert small.get(f"/api/chats/{chat}").json()["messages"][2]["summary"]
    reply = say(small, chat, "word " * 500, tools=False)  # this can't be helped
    assert reply["status"] == "error" and "raise POLY_CHAT_CONTEXT" in reply["error"]


def test_old_tool_results_make_room(small, monkeypatch):
    chat, rounds = small.post("/api/chats").json()["id"], []
    engine = small.app.state.engine
    real = engine.stream

    async def stream(body):
        rounds.append([m["content"] for m in body["messages"] if m["role"] == "tool"])
        if len(rounds) <= 4:
            yield {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": f"c{len(rounds)}", "function": {"name": "read_page", "arguments": "{}"}}]}}]}
            return
        async for chunk in real(body):
            yield chunk

    async def use(self, name, arguments):
        return "fact " * 120

    monkeypatch.setattr(engine, "stream", stream)
    monkeypatch.setattr(Tools, "run", use)
    reply = say(small, chat, "Look it up")
    assert reply["status"] == "done", reply["error"]
    assert rounds[-1][0].startswith("(This result was removed") and rounds[-1][-1].startswith("fact")
    assert reply["steps"][0]["calls"][0]["result"].startswith("fact")  # still there for the reader


# ---------------------------------------------------------------------------- search and export


def test_searching_chats(client):
    tea, other = (client.post("/api/chats", json={"title": t}).json()["id"] for t in ("Drinks", "Ünique Title"))
    say(client, tea, "How long does GREEN tea take? 100% sure")
    say(client, other, "Something else")

    def find(q):
        return client.get("/api/chats", params={"q": q}).json()["chats"]

    (found,) = find("tea green")
    message = client.get(f"/api/chats/{tea}").json()["messages"]
    assert found["id"] == tea and found["match"]["message_id"] in [m["id"] for m in message] and "GREEN tea" in found["match"]["snippet"]
    assert [c["id"] for c in find("ünique")] == [other] and find("ünique")[0]["match"] is None
    assert [c["id"] for c in find("100%")] == [tea] and find("green coffee") == [] and len(find(" ")) == 2


def test_export(client, chat):
    say(client, chat, "calculate 6 * 7")
    say(client, chat, "Thanks: bye/now")
    first = client.get(f"/api/chats/{chat}").json()["messages"][0]
    say(client, chat, "Other", edit_of=first["id"])
    client.patch(f"/api/chats/{chat}", json={"title": "Maths: 6/7 ü"})
    r = client.get(f"/api/chats/{chat}/export")
    assert r.headers["content-disposition"] == "attachment; filename*=UTF-8''Maths%206%207%20%C3%BC.md"
    assert r.text.startswith("# Maths: 6/7 ü\n") and "## You\n\nOther\n\n## Assistant" in r.text and "Thanks" not in r.text
    client.post(f"/api/chats/{chat}/version", json={"message_id": first["id"]})
    assert "> Calculated: 6 * 7 = 42" in client.get(f"/api/chats/{chat}/export").text
    everything = client.get(f"/api/chats/{chat}/export?format=json").json()
    assert len(everything["messages"]) == 6 and len(everything["current"]) == 4
    client.post("/api/chats", json={"title": "maths 6 7 Ü"})
    with zipfile.ZipFile(io.BytesIO(client.get("/api/export").content)) as archive:
        names = archive.namelist()
        assert len(names) == len({n.casefold() for n in names}) == 3 and len(json.loads(archive.read("chats.json"))["chats"]) == 2
