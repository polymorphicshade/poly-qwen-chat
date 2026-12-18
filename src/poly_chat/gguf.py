"""Reads the metadata at the start of a GGUF file (not the weights)."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, BinaryIO

# value type -> struct format
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9


def _read(f: BinaryIO, fmt: str) -> Any:
    size = struct.calcsize("<" + fmt)
    data = f.read(size)
    if len(data) != size:
        raise ValueError("the file is cut off")
    return struct.unpack("<" + fmt, data)[0]


def _skip(f: BinaryIO, kind: int) -> None:
    if kind == STRING:
        f.seek(_read(f, "Q"), 1)
    elif kind == ARRAY:
        inner, count = _read(f, "I"), _read(f, "Q")
        if inner in SCALARS:
            f.seek(count * struct.calcsize("<" + SCALARS[inner]), 1)
        else:
            for _ in range(count):
                _skip(f, inner)
    else:
        f.seek(struct.calcsize("<" + SCALARS[kind]), 1)


def read_metadata(path: Path) -> dict[str, Any]:
    """The file's numbers and strings by key. Lists (such as the vocabulary) are left out."""
    with open(path, "rb", buffering=1024 * 1024) as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        _read(f, "I"), _read(f, "Q")  # version, number of tensors
        found = {}
        for _ in range(_read(f, "Q")):
            key, kind = f.read(_read(f, "Q")).decode("utf-8", "replace"), _read(f, "I")
            if kind == STRING:
                found[key] = f.read(_read(f, "Q")).decode("utf-8", "replace")
            elif kind in SCALARS:
                found[key] = _read(f, SCALARS[kind])
            elif kind == ARRAY:
                _skip(f, kind)
            else:
                raise ValueError(f"unknown value type {kind}")
    return found


def has_draft_head(path: Path) -> bool:
    """Whether the model has its own multi-token prediction (MTP) layers, which speed up generation."""
    meta = read_metadata(path)
    return bool(meta.get(f"{meta.get('general.architecture')}.nextn_predict_layers"))
