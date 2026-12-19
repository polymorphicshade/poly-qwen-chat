"""The Anthropic-compatible API. The mock engine has the same gaps as llama-server."""

import asyncio
import base64
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import read_events
from poly_chat import app as app_module
from poly_chat.app import create_app
from poly_chat.claude_api import OURS, RequestError, to_llama
from poly_chat.engine import sse_lines
from poly_chat.tools import Found, TooManySearches, ToolError, find

LEVELS = ["low", "high", "xhigh"]
TOOL = {"name": "calculate", "description": "Calculates", "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}}}}

SEARCH = {"type": "web_search_20250305", "name": "web_search", "max_uses": 8}
PAGES = Found(["A note"], [{"title": "Tea", "url": "https://tea.example/", "date": "2026-12-01", "extract": "At 80 degrees"},
                           {"title": "More", "url": "https://more.example/", "date": "", "extract": ""}], "")


def user(content):
    return {"role": "user", "content": content}


def convert(levels=LEVELS, **body):
    return to_llama({"messages": [user("Hi")]} | body, levels, 1000)


def ask(client, *messages, **more):
    return client.post("/v1/messages", json={"model": "claude-something", "max_tokens": 100, "messages": list(messages), **more})


def stream(client, *messages, **more):
    with client.stream("POST", "/v1/messages?beta=true", json={"model": "m", "messages": list(messages), "stream": True, **more}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        return read_events(r)


def test_a_message(client):
    got = ask(client, user("Hi"), system="Be nice", thinking={"type": "adaptive"}).json()
    assert got["type"] == "message" and got["stop_reason"] == "end_turn" and got["usage"]["output_tokens"] > 0
    assert [b["type"] for b in got["content"]] == ["thinking", "text"] and "> Hi" in got["content"][1]["text"]
    assert [b["type"] for b in ask(client, user("Hi")).json()["content"]] == ["text"]
    assert client.get("/api/chats").json()["chats"] == [] and not client.get("/api/health").json()["busy"]
    assert client.post("/v1/messages/count_tokens", json={"model": "m", "messages": [user("one two three")]}).json() == {"input_tokens": 4}
    model = client.get("/v1/models?limit=1000").json()["data"][0]
    assert model["id"] == model["display_name"] == "mock" and model["type"] == "model" and model["max_input_tokens"] == 65536


def test_a_streamed_message(client):
    events = stream(client, user("Hi"), thinking={"type": "adaptive"})
    assert events[0] == {"type": "ping"} and events[1]["type"] == "message_start" and events[-1]["type"] == "message_stop"
    text = "".join(e["delta"].get("text", "") for e in events if e["type"] == "content_block_delta")
    assert "> Hi" in text and events[-2]["delta"]["stop_reason"] == "end_turn"
    assert [e["type"] for e in stream(client, user("no start")) if e["type"] != "ping"][0] == "message_start"
    assert not client.get("/api/health").json()["busy"]


def test_a_tool(client):
    events = stream(client, user("calculate 6*7"), tools=[TOOL])
    start = next(e for e in events if e["type"] == "content_block_start" and e["content_block"]["type"] == "tool_use")
    assert start["content_block"] == {"type": "tool_use", "id": "mock0", "name": "calculate", "input": {}}
    arguments = "".join(e["delta"].get("partial_json", "") for e in events if e["type"] == "content_block_delta")
    assert json.loads(arguments) == {"expression": "6*7"} and events[-2]["delta"]["stop_reason"] == "tool_use"
    call = ask(client, user("calculate 6*7"), tools=[TOOL]).json()
    result = user([{"type": "text", "text": "A reminder"}, {"type": "tool_result", "tool_use_id": "mock0", "content": [{"type": "text", "text": "42"}]}])
    assert call["content"][-1]["input"] == {"expression": "6*7"}
    assert "> A reminder" in ask(client, user("calculate 6*7"), {"role": "assistant", "content": call["content"]}, result, tools=[TOOL]).json()["content"][0]["text"]


def test_errors(client, settings):
    r = ask(client, user("word " * 70000))
    assert r.status_code == 400 and r.json() == {"type": "error", "error": {
        "type": "invalid_request_error", "message": "prompt is too long: 70001 tokens > 65536 maximum"}}
    r = ask(client, user("Hi"), tools=[{"type": "web_fetch_20260318", "name": "web_fetch"}], stream=True)
    assert r.status_code == 400 and "Input tag 'web_fetch_20260318'" in r.json()["error"]["message"]
    r = ask(client, user("Hi"), tools=[SEARCH], stream=True)
    assert r.status_code == 400 and "Web search isn't set up" in r.json()["error"]["message"]
    assert stream(client, user("late error"))[-1] == {"type": "error", "error": {"type": "api_error", "message": "it broke"}}
    r = ask(client, user("engine crash"))
    assert r.status_code == 502 and "exit code 3" in r.json()["error"]["message"]
    assert ask(client, user("Back?")).status_code == 200 and client.post("/api/unload").status_code == 200
    settings.engine, settings.model = "llama", "./missing.gguf"
    with TestClient(create_app(settings)) as broken:
        r = ask(broken, user("Hi"), stream=True)
        assert r.status_code == 503 and r.headers["x-should-retry"] == "false" and "does not exist" in r.json()["error"]["message"]


def test_pings_while_the_model_loads(client, monkeypatch):
    monkeypatch.setattr(app_module, "FIRST_PING", 0.05)
    monkeypatch.setattr(app_module, "PING", 0.05)
    engine = client.app.state.engine
    ensure = engine.ensure

    async def slow():
        await asyncio.sleep(0.3)
        await ensure()

    monkeypatch.setattr(engine, "ensure", slow)
    kinds = [e["type"] for e in stream(client, user("Hi"))]
    assert kinds[:3] == ["ping"] * 3 and kinds[-1] == "message_stop"
    assert stream(client, user("word " * 70000))[-1]["error"]["message"].startswith("prompt is too long")
    assert not client.get("/api/health").json()["busy"]


def test_effort():
    def effort(**body):
        return convert(**body).get("output_config", {}).get("effort")

    adaptive = {"type": "adaptive"}
    assert effort() == effort(thinking={"type": "disabled"}, output_config={"effort": "high"}) == "off"
    assert effort(thinking=adaptive) == effort(thinking=adaptive, output_config={"effort": "medium"}) == "high"
    assert effort(output_config={"effort": "low"}) == "low" and effort(output_config={"effort": "max"}) == "xhigh"
    assert effort(levels=None, output_config={"effort": "medium"}) == "medium" and effort(levels=["minimal"], thinking=adaptive) is None
    change = {"role": "system", "content": [], "output_config": {"effort": "low"}}
    assert effort(messages=[user("Hi"), change], thinking=adaptive, output_config={"effort": "xhigh"}) == "low"
    budget = {"type": "enabled", "budget_tokens": 2000}
    assert convert(thinking=budget)["thinking"] == budget and "thinking" not in convert(thinking=adaptive)


def test_system_and_order():
    got = convert(system=[{"type": "text", "text": "x-anthropic-billing-header: cc_version=1;"}, {"type": "text", "text": "A", "cache_control": {}},
                          {"type": "text", "text": "B"}],
                  messages=[user([{"type": "text", "text": "one"}]), {"role": "system", "content": "Note"},
                            {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm", "signature": ""}, {"type": "redacted_thinking", "data": "x"},
                                                              {"type": "tool_use", "id": "1", "name": "t", "input": {}}]},
                            user([{"type": "text", "text": "two"}, {"type": "tool_result", "tool_use_id": "1", "content": "r"}])])
    assert got["system"] == "A\n\nB"
    assert [(m["role"], [b["type"] for b in m["content"]]) for m in got["messages"]] == [
        ("user", ["text", "text"]), ("assistant", ["thinking", "tool_use"]), ("user", ["tool_result"]), ("user", ["text"])]
    assert got["messages"][0]["content"][1]["text"] == "<system-reminder>\nNote\n</system-reminder>"
    for bad in ({"role": "tool", "content": "x"}, {"role": "user"}):
        with pytest.raises(RequestError):
            convert(messages=[bad])


def test_tool_choice_and_schemas():
    schema = {"type": "object", "properties": {"title": {"type": "string"}}}
    form = {"format": {"type": "json_schema", "schema": schema}}
    assert convert(output_config=form)["extra_params"]["response_format"]["json_schema"]["schema"] == schema
    with_tools = convert(output_config=form, tools=[TOOL], tool_choice={"type": "auto", "disable_parallel_tool_use": True})
    assert with_tools["extra_params"] == {"parallel_tool_calls": False} and json.dumps(schema) in with_tools["system"]
    none = convert(tools=[TOOL], tool_choice={"type": "none"})
    assert none["extra_params"] == {"tool_choice": "none"} and "tool_choice" not in none


def test_tools_found_by_a_tool_search():
    tools = [TOOL, TOOL | {"name": "later", "defer_loading": True}]
    assert [t["name"] for t in convert(tools=tools)["tools"]] == ["calculate"]
    found = user([{"type": "tool_result", "tool_use_id": "1", "content": [{"type": "tool_reference", "tool_name": "later"}]}])
    got = convert(tools=tools, messages=[found])
    assert [t["name"] for t in got["tools"]] == ["calculate", "later"]
    assert got["messages"][0]["content"][0]["content"] == [{"type": "text", "text": "The tool later can be used now."}]


def test_documents():
    def document(data):
        return {"type": "document", "title": "a.txt", "source": {"type": "base64", "media_type": "application/pdf", "data": base64.b64encode(data).decode()}}

    got = convert(messages=[user([{"type": "tool_result", "tool_use_id": "1", "content": [document(b"Some text")]}])])
    assert "".join(b["text"] for b in got["messages"][0]["content"][0]["content"]) == '<document name="a.txt">\nSome text\n</document>\n'
    for bad in (document(b"%PDF-1.7 broken"), document(b"many words " * 1000), {"type": "document", "source": {"type": "file", "file_id": "x"}}):
        with pytest.raises(RequestError):
            convert(messages=[user([bad])])


def test_lines_with_odd_characters():
    async def read():
        body = 'data: "a\u2028b\x85c"\r\n\ndata: é\n'.encode()
        response = httpx.Response(200, stream=httpx.ByteStream(body))
        return [line async for line in sse_lines(response)]

    assert asyncio.run(read()) == ['data: "a\u2028b\x85c"', "", "data: é"]


@pytest.fixture()
def web(client, monkeypatch):
    """The searches made. Set ``web.answer`` to an exception to let them fail."""
    class Web(list):
        answer = PAGES

    made = Web()

    async def find_on_web(*args, **kwargs):
        made.append((*args, kwargs))
        if isinstance(made.answer, Exception):
            raise made.answer
        return made.answer

    monkeypatch.setattr(app_module, "find_on_web", find_on_web)
    client.patch("/api/settings", json={"searxng_url": "http://box:8080"})
    return made


def requests_to(client, monkeypatch):
    engine, sent = client.app.state.engine, []
    monkeypatch.setattr(engine, "request", lambda body, path, real=engine.request: (sent.append(body), real(body, path))[1])
    return sent


def test_web_search(client, web, monkeypatch):
    sent = requests_to(client, monkeypatch)
    question = user("search for tea")
    got = ask(client, question, tools=[SEARCH | {"allowed_domains": ["tea.example"]}], tool_choice={"type": "tool", "name": "web_search"}).json()
    assert web == [("http://box:8080", "tea", None, {"allowed": ["tea.example"], "blocked": []})]
    assert [b["type"] for b in got["content"]] == ["text", "server_tool_use", "web_search_tool_result", "text"]
    _, call, result, text = got["content"]
    assert call["id"] == result["tool_use_id"] and call["id"].startswith("srvtoolu_") and call["input"] == {"query": "tea"}
    assert [(r["type"], r["title"], r["url"], r["page_age"]) for r in result["content"]] == [
        ("web_search_result", "Tea", "https://tea.example/", "2026-12-01"), ("web_search_result", "More", "https://more.example/", None)]
    assert "A note 1. Tea (2026-12-01) https://tea.example/ At 80 degrees 2. More" in text["text"]  # the model saw it
    assert got["stop_reason"] == "end_turn" and got["usage"]["server_tool_use"] == {"web_search_requests": 1}
    assert "tool_choice" in sent[0] and "tool_choice" not in sent[1]  # or it would have to search forever
    # The next question has it all again. What the model gets is the same as before, so llama.cpp doesn't have to read it again.
    later = convert(messages=[question, {"role": "assistant", "content": got["content"]}, user("Thanks")])["messages"]
    assert json.dumps(later[:3], sort_keys=True) == json.dumps([
        {**m, "content": [{k: v for k, v in b.items() if k != "signature"} for b in m["content"]]} for m in sent[1]["messages"]], sort_keys=True)
    assert [m["role"] for m in later] == ["user", "assistant", "user", "assistant", "user"]


def test_web_search_in_a_stream(client, web):
    events = [e for e in stream(client, user("search for tea; search for milk"), tools=[SEARCH | {"max_uses": 1}], thinking={"type": "adaptive"})
              if e["type"] != "ping"]
    starts = [e for e in events if e["type"] == "content_block_start"]
    assert [e["content_block"]["type"] for e in starts] == [
        "thinking", "text", "server_tool_use", "server_tool_use", "web_search_tool_result", "web_search_tool_result", "thinking", "text"]
    assert [e["index"] for e in starts] == sorted(e["index"] for e in events if e["type"] == "content_block_stop") == list(range(8))
    for kind in ("message_start", "message_delta", "message_stop"):
        assert sum(e["type"] == kind for e in events) == 1
    assert len(web) == 1 and starts[5]["content_block"]["content"] == {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"}
    assert not client.get("/api/health").json()["busy"]


def test_web_searches_that_fail(client, web):
    for web.answer, code in ((ToolError("No connection"), "unavailable"), (TooManySearches("Slow down"), "too_many_requests")):
        got = ask(client, user("search for tea"), tools=[SEARCH]).json()["content"]
        assert got[2]["content"]["error_code"] == code and f"The search failed: {web.answer}" in got[3]["text"]
    web.answer = Found([], [], "bing")
    got = ask(client, user("search for tea"), tools=[SEARCH]).json()["content"]
    assert got[2]["content"] == [] and "didn't answer: bing" in got[3]["text"]


def test_web_search_next_to_another_tool(client, web):
    got = ask(client, user("search for tea; calculate 6*7"), tools=[SEARCH, TOOL]).json()
    assert [b["type"] for b in got["content"]] == ["text", "server_tool_use", "tool_use", "web_search_tool_result"] and got["stop_reason"] == "tool_use"
    result = user([{"type": "tool_result", "tool_use_id": got["content"][2]["id"], "content": "42"}])
    messages = convert(messages=[user("x"), {"role": "assistant", "content": got["content"]}, result], tools=[SEARCH, TOOL])["messages"]
    assert [(m["role"], [b["type"] for b in m["content"]]) for m in messages] == [
        ("user", ["text"]), ("assistant", ["text", "tool_use", "tool_use"]), ("user", ["tool_result", "tool_result"])]


def test_a_model_that_never_stops_searching(client, web, monkeypatch):
    engine, real = client.app.state.engine, client.app.state.engine.request
    monkeypatch.setattr(engine, "request", lambda body, path: real(body | {"messages": [user("search for tea")]}, path))
    got = ask(client, user("x"), tools=[{"type": "web_search_20250305", "name": "web_search"}]).json()
    assert got["stop_reason"] == "pause_turn" and len(web) == 12


def test_search_results_from_elsewhere():
    """A conversation that started with Claude."""
    got = convert(messages=[user("x"), {"role": "assistant", "content": [
        {"type": "server_tool_use", "id": "1", "name": "web_search", "input": {"query": "a"}}, {"type": "server_tool_use", "id": "2", "name": "web_search", "input": {}},
        {"type": "web_search_tool_result", "tool_use_id": "1", "content": [
            {"title": "A", "url": "https://a.example", "encrypted_content": "Eqgf"}, {"title": "B", "url": "https://b.example", "encrypted_content": OURS + "!"}]}]}])
    assert [len(m["content"]) for m in got["messages"]] == [1, 1, 1]  # without the search that has no result
    assert got["messages"][2]["content"][0]["content"] == "A\nhttps://a.example\n\nB\nhttps://b.example"


def test_sites():
    asked = []

    def searxng(request):
        asked.append(request.url.params["q"])
        return httpx.Response(200, json={"answers": ["A note"], "results": [{"title": u, "url": u} for u in (
            "https://tea.example/a", "https://www.tea.example/blog?x", "https://nottea.example/", "https://b.example/blog/1", "https://b.example/blogger")]})

    def urls(**sites):
        found = asyncio.run(find("http://box", "tea", transport=httpx.MockTransport(searxng), **sites))
        return [r["url"].split("//")[1] for r in found.results]

    assert urls(allowed=["tea.example", "b.example/blog"]) == ["tea.example/a", "www.tea.example/blog?x", "b.example/blog/1"]
    assert urls(blocked=["tea.example"]) == ["nottea.example/", "b.example/blog/1", "b.example/blogger"] and len(urls()) == 5
    assert asked == ["tea site:tea.example OR site:b.example/blog", "tea -site:tea.example", "tea"]
