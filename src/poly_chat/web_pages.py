"""Fetching web pages for the model, as plain text.

The model picks the addresses, and a page it has read can talk it into picking a bad one. So only public
addresses are fetched: never this machine, other devices on the local network or a cloud's metadata service.
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Optional

import httpx

from .documents import DocumentError, read_document

TIMEOUT = 25         # seconds, for all of it
MAX_BYTES = 10 * 1024 * 1024
MAX_REDIRECTS = 5
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; QwenChat/1.0)", "Accept": "text/html,application/xhtml+xml,application/pdf,text/*;q=0.9,*/*;q=0.5",
           "Accept-Language": "en,*;q=0.5"}
NAT64 = ipaddress.ip_network("64:ff9b::/96")


class PageError(Exception):
    """The page can't be read; the message is for the model and the user."""


async def read_page(url: str, transport: Optional[httpx.AsyncBaseTransport] = None) -> tuple[str, str]:
    """A page's address after redirects, and its text."""
    try:
        return await asyncio.wait_for(_read_page(url, transport), TIMEOUT)
    except (asyncio.TimeoutError, httpx.TimeoutException):
        raise PageError("The page took too long to answer") from None
    except httpx.HTTPError as e:
        raise PageError(f"The page can't be reached: {e or type(e).__name__}") from e


async def _read_page(address: str, transport: Optional[httpx.AsyncBaseTransport]) -> tuple[str, str]:
    try:
        url = httpx.URL(address.strip())
    except (httpx.InvalidURL, TypeError) as e:
        raise PageError("That isn't a valid address") from e
    async with httpx.AsyncClient(transport=transport, timeout=15, trust_env=False) as client:
        for _ in range(MAX_REDIRECTS + 1):
            if url.scheme not in ("http", "https") or not url.host:
                raise PageError("Only http:// and https:// addresses can be read")
            # Connects to the address that was checked, so that a second lookup can't lead elsewhere.
            ip = await _public_address(url.raw_host.decode(), url.port or (443 if url.scheme == "https" else 80))
            request = client.build_request("GET", url.copy_with(host=ip, username=None, password=None, fragment=None),
                                           headers=HEADERS | {"Host": url.netloc.decode().rpartition("@")[2]},
                                           extensions={"sni_hostname": url.raw_host.decode()})
            response = await client.send(request, stream=True)
            try:
                if response.is_redirect:
                    url = url.join(response.headers["location"])
                    continue
                if response.status_code >= 400:
                    raise PageError(f"The site answered with an error: {response.status_code} {response.reason_phrase}")
                body = b""
                async for chunk in response.aiter_bytes():
                    body += chunk
                    if len(body) > MAX_BYTES:
                        raise PageError("The page is too big")
                return str(url), await asyncio.to_thread(_to_text, body, response.headers.get("content-type", ""))
            finally:
                await response.aclose()
    raise PageError("The page redirects too often")


async def _public_address(host: str, port: int) -> str:
    try:
        found = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as e:
        raise PageError(f"There is no site called {host}") from e
    addresses = [entry[4][0] for entry in found]
    if not addresses or not all(map(is_public, addresses)):
        raise PageError(f"{host} is on a private network, and only public pages can be read")
    return addresses[0]


def is_public(address: str) -> bool:
    try:
        ip: Any = ipaddress.ip_address(address)
    except ValueError:  # e.g. fe80::1%eth0
        return False
    if ip.version == 6:
        if ip in NAT64:
            ip = ipaddress.ip_address(int(ip) & 0xFFFFFFFF)
        ip = getattr(ip, "ipv4_mapped", None) or getattr(ip, "sixtofour", None) or ip
    return ip.is_global and not ip.is_multicast


# ---------------------------------------------------------------------------- to text


def _to_text(body: bytes, content_type: str) -> str:
    kind = content_type.partition(";")[0].strip().lower()
    if kind == "application/pdf" or body.startswith(b"%PDF-"):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.pdf"
            path.write_bytes(body)
            try:
                parts = read_document(path, "page.pdf", 10**9).parts
            except DocumentError as e:
                raise PageError(str(e)) from e
        return "\n".join(p.get("text", "(This page is a picture, which can't be read here.)") for p in parts)
    if not (kind.startswith("text/") or re.search(r"json|xml|javascript|yaml", kind) or not kind):
        raise PageError(f"This address is a file that can't be read ({kind})")
    declared = re.search(r"charset=[\"']?([\w-]+)", content_type, re.I) or re.search(rb"<meta[^>]+charset=[\"']?([\w-]+)", body[:4096], re.I)
    encoding = declared[1] if declared else "utf-8"
    try:
        text = body.decode(encoding if isinstance(encoding, str) else encoding.decode("ascii"), "replace")
    except LookupError:
        text = body.decode("utf-8", "replace")
    if "html" in kind or (not kind and re.search(r"<html|<!doctype html", text[:1000], re.I)):
        return html_to_text(text)
    return text.strip()


class _Reader(HTMLParser):
    SKIP = {"script", "style", "noscript", "template", "svg", "iframe", "nav", "footer", "aside", "button", "select", "textarea"}
    BLOCKS = {"p", "div", "section", "article", "main", "header", "ul", "ol", "dl", "dt", "dd", "tr", "table", "blockquote", "figure",
              "figcaption", "details", "summary", "form", "address", "hr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.everything: list[str] = []
        self.main: list[str] = []     # only what is inside <main> or <article>
        self._in_title = False
        self._in_main = 0
        self._pre = 0
        self._skipping = ""           # the tag whose contents are left out
        self._depth = 0               # how often that tag is open

    def _add(self, text: str) -> None:
        self.everything.append(text)
        if self._in_main:
            self.main.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if self._skipping:
            self._depth += tag == self._skipping
        elif tag in self.SKIP:
            self._skipping, self._depth = tag, 1
        elif tag == "title":
            self._in_title = not self.title
        else:
            self._in_main += tag in ("main", "article")
            self._pre += tag == "pre"
            if re.fullmatch("h[1-6]", tag):
                self._add("\n\n" + "#" * int(tag[1]) + " ")
            elif tag == "li":
                self._add("\n- ")
            elif tag in ("td", "th"):
                self._add(" | ")
            elif tag in ("br", "tr"):
                self._add("\n")
            elif tag in self.BLOCKS or tag == "pre":
                self._add("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if self._skipping:
            self._depth -= tag == self._skipping
            if not self._depth:
                self._skipping = ""
        elif tag == "title":
            self._in_title = False
        else:
            if re.fullmatch("h[1-6]", tag) or tag == "pre" or tag in self.BLOCKS - {"tr"}:
                self._add("\n\n")
            self._pre = max(0, self._pre - (tag == "pre"))
            self._in_main = max(0, self._in_main - (tag in ("main", "article")))

    def handle_data(self, data: str) -> None:
        if self._skipping:
            return
        if self._in_title:
            self.title += data
        else:
            self._add(data if self._pre else re.sub(r"\s+", " ", data))


def html_to_text(html: str) -> str:
    """The readable part of a page: no menus, scripts or footers."""
    reader = _Reader()
    reader.feed(html)
    reader.close()

    def tidy(pieces: list[str]) -> str:
        text = re.sub(r"[ \t\xa0]+\n", "\n", "".join(pieces))
        text = re.sub(r"\n +(?=[-#|])", "\n", text)
        text = re.sub(r"\n- \s*", "\n- ", text)
        return re.sub(r"\n{3,}", "\n\n", text).strip()

    main = tidy(reader.main)
    text = main if len(main) > 200 else tidy(reader.everything)
    title = " ".join(reader.title.split())
    return f"{title}\n\n{text}" if title else text
