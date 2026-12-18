"""No GPU, no model and no network: the mock engine is a real process that only gives canned answers."""

import json
import struct

import pytest
from fastapi.testclient import TestClient

from poly_chat.app import create_app
from poly_chat.config import Settings


def gguf(path, **metadata):
    """Writes a GGUF file with metadata and no weights. Strings, ints and lists of strings."""
    def text(s):
        return struct.pack("<Q", len(s.encode())) + s.encode()

    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(metadata))
    for key, value in metadata.items():
        out += text(key.replace("__", "."))
        if isinstance(value, str):
            out += struct.pack("<I", 8) + text(value)
        elif isinstance(value, int):
            out += struct.pack("<II", 4, value)
        else:
            out += struct.pack("<IIQ", 9, 8, len(value)) + b"".join(text(v) for v in value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)
    return path


def qwen(path, mtp=1):
    return gguf(path, general__architecture="qwen4exp", tokenizer__ggml__tokens=["a", "bc", ""], qwen4exp__nextn_predict_layers=mtp)


def read_events(response):
    return [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("POLY_CHAT_MOCK_DELAY", "0.001")
    return Settings(engine="mock", data_dir=tmp_path / "data", cache_dir=tmp_path / "cache", models_dir=tmp_path / "models")


@pytest.fixture()
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture()
def chat(client):
    return client.post("/api/chats").json()["id"]
