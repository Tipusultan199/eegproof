"""Downloads: whole files, parts of files, and single members of a ZIP archive that stays on the server."""

from __future__ import annotations

import io
import time
import urllib.request
import zipfile
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException

AGENT = {"User-Agent": "research-script/1.0"}


def _ask(url: str, part: tuple[int, int] | None, use: Callable, tries: int = 7):
    """Opens an address (or only the bytes ``part`` of it) and gives the answer to ``use``.

    Several attempts, with longer and longer pauses.
    """
    headers = AGENT | ({"Range": f"bytes={part[0]}-{part[1]}"} if part else {})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                return use(r)
        except (OSError, HTTPException) as e:  # errors of the server, time-outs, and answers that break off
            if attempt == tries - 1 or getattr(e, "code", 0) in (403, 404):
                raise OSError(f"{url}: {type(e).__name__} {e}") from e
            wish = str((getattr(e, "headers", None) or {}).get("Retry-After", ""))  # busy servers say how long to wait
            time.sleep(max(2**attempt, min(int(wish), 120) if wish.isdigit() else 0))
    raise AssertionError


def fetch(url: str, offset: int = 0, size: int | None = None, tries: int = 7) -> bytes:
    """Bytes from the web (or from a local file, for tests)."""
    if "://" not in url:
        with open(url, "rb") as f:
            f.seek(offset)
            return f.read(-1 if size is None else size)

    def whole(r) -> bytes:
        raw = r.read()
        expected = size if size is not None else int(r.headers.get("Content-Length") or len(raw))
        if len(raw) != expected:
            raise OSError(f"got {len(raw)} of {expected} bytes")
        return raw

    return _ask(url, None if size is None else (offset, offset + size - 1), whole, tries)


def _length(r) -> int:
    where = r.headers.get("Content-Range")
    if not where:
        raise OSError("the server does not give parts of files")
    return int(where.split("/")[1])


class _Remote(io.RawIOBase):
    """Just enough of a file for zipfile to read the list of members."""

    def __init__(self, url: str):
        self.url, self.at = url, 0
        self.size = _ask(url, (0, 0), _length) if "://" in url else len(fetch(url))

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, to: int, whence: int = 0) -> int:
        self.at = to + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.at)
        if n > 0:
            b[:n] = fetch(self.url, self.at, n)
            self.at += n
        return max(n, 0)


def members(url: str) -> dict[str, zipfile.ZipInfo]:
    """Name -> position and size of every file in a ZIP on the server; reads only its table of contents."""
    with zipfile.ZipFile(io.BufferedReader(_Remote(url), 1 << 20)) as z:
        return {i.filename: i for i in z.infolist() if i.file_size and not i.filename.startswith("__MACOSX")}


def member(url: str, info: zipfile.ZipInfo, connections: int = 16, piece: int = 8 << 20) -> bytes:
    """One file out of a ZIP on the server, fetched in pieces at the same time."""
    head = fetch(url, info.header_offset, 30)
    start = info.header_offset + 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")
    parts = [(start + a, min(piece, info.compress_size - a)) for a in range(0, info.compress_size, piece)]
    unpack = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
    out, check = [], 0
    with ThreadPoolExecutor(max(1, min(connections, len(parts)))) as threads:
        for raw in threads.map(lambda p: fetch(url, *p), parts):
            raw = unpack.decompress(raw) if unpack else raw
            check = zlib.crc32(raw, check)
            out.append(raw)
    whole = b"".join(out)
    if len(whole) != info.file_size or check != info.CRC:
        raise OSError(f"{info.filename} arrived damaged")
    return whole
