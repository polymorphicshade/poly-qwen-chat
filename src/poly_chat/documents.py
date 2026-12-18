"""Attached documents: PDFs and any kind of text file, turned into text the model can read.

Pages without text (scans) become pictures, which a model with a vision part reads just as well.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, NamedTuple

import pypdfium2 as pdfium

TEXT_LIMIT = 20 * 1024 * 1024   # bytes of a text file
SCAN_SIZE = 1600                # pixels on a scan's longer side: small print stays readable
SCAN_TOKENS = 2000              # about what a page of that size takes
MIN_PAGE_TEXT = 20              # characters; a page with less is taken for a scan

_pdfium = threading.Lock()  # PDFium can't do two things at once


class DocumentError(Exception):
    """The file can't be used; the message is for the user."""


class Document(NamedTuple):
    parts: list[dict[str, Any]]  # {"text": ...} or {"image": file name}
    media_type: str
    note: str                    # shown next to its name


def read_document(path: Path, name: str, max_tokens: int) -> Document:
    """Reads a file. Pictures of scanned pages are saved next to it."""
    with open(path, "rb") as f:
        pdf = b"%PDF-" in f.read(1024)
    return _read_pdf(path, max_tokens) if pdf else _read_text(path, max_tokens)


def estimate_tokens(text: str) -> int:
    """Roughly. English has about 4 bytes to a token, other languages and numbers fewer."""
    return len(text.encode("utf-8", "replace")) * 10 // 35


def _check_size(tokens: int, limit: int) -> None:
    if tokens > limit:
        raise DocumentError(f"This document is too long: about {tokens:,} tokens, and a chat can take {limit:,} at once. "
                            "Attach a part of it, or raise POLY_CHAT_CONTEXT.")


# ---------------------------------------------------------------------------- text


def _read_text(path: Path, max_tokens: int) -> Document:
    if path.stat().st_size > TEXT_LIMIT:
        raise DocumentError("This file is too big to be read as text")
    text = _decode(path.read_bytes())
    if text is None:
        raise DocumentError("This kind of file can't be read. Images, videos, PDFs and text files (code, CSV, Markdown, ...) can be attached.")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        raise DocumentError("The file is empty")
    _check_size(estimate_tokens(text), max_tokens)
    lines = text.count("\n") + (not text.endswith("\n"))
    return Document([{"text": text}], "text/plain; charset=utf-8", f"{lines:,} line{'s' * (lines != 1)}")


def _decode(data: bytes) -> str | None:
    """The text, or None if this isn't a text file."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            return None
    if re.search(rb"[\x00-\x08\x0e-\x1a\x1c-\x1f]", data):  # bytes that text doesn't have
        return None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            pass
    return None


# ---------------------------------------------------------------------------- PDF


def _read_pdf(path: Path, max_tokens: int) -> Document:
    with _pdfium:
        try:
            pdf = pdfium.PdfDocument(path)
        except pdfium.PdfiumError as e:
            locked = "password" in str(e).lower()
            raise DocumentError("This PDF is protected with a password" if locked else "This PDF is damaged and can't be read") from e
        try:
            texts = [_page_text(pdf, i) for i in range(len(pdf))]
            scans = [i for i, text in enumerate(texts) if len(re.sub(r"\s", "", text)) < MIN_PAGE_TEXT]
            _check_size(sum(map(estimate_tokens, texts)) + SCAN_TOKENS * len(scans), max_tokens)
            parts: list[dict[str, Any]] = []
            for i, text in enumerate(texts):
                label = ("\n\n" if i else "") + f"[Page {i + 1}]\n"
                if i in scans:
                    parts += [{"text": label}, {"image": _page_image(pdf, i, path)}]
                elif parts and "text" in parts[-1]:
                    parts[-1]["text"] += label + text
                else:
                    parts.append({"text": label + text})
        except pdfium.PdfiumError as e:
            raise DocumentError("This PDF is damaged and can't be read") from e
        finally:
            pdf.close()
    if not texts:
        raise DocumentError("This PDF has no pages")
    note = f"{len(texts)} page{'s' * (len(texts) != 1)}" + (f", {len(scans)} scanned" if scans else "")
    return Document(parts, "application/pdf", note)


def _page_text(pdf: Any, index: int) -> str:
    page = pdf[index]
    text_page = page.get_textpage()
    try:
        # U+FFFE marks a word split at the end of a line.
        return text_page.get_text_bounded().replace("\r\n", "\n").replace("\ufffe", "-").strip()
    finally:
        text_page.close()
        page.close()


def _page_image(pdf: Any, index: int, path: Path) -> str:
    page = pdf[index]
    try:
        image = page.render(scale=SCAN_SIZE / max(page.get_size())).to_pil().convert("RGB")
    finally:
        page.close()
    name = f"{path.stem}.p{index + 1}.jpg"
    image.save(path.with_name(name), quality=85)
    return name
