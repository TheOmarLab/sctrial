"""Stream the launcher study with browser-generated HDF5 pages overlaid."""

from __future__ import annotations

import secrets
import struct
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from io import BufferedIOBase
from typing import BinaryIO

_HEADER = struct.Struct(">8sQQ")
_RECORD = struct.Struct(">QI")
_PAGE = 64 * 1024
_BLOCK = 256 * 1024


@dataclass
class StudyDownload:
    size: int
    source_end: int
    patches: BinaryIO

    @classmethod
    def read(cls, body: BinaryIO | BufferedIOBase, length: int, source_size: int) -> StudyDownload:
        def read_exact(count: int) -> bytes:
            nonlocal length
            if count > length:
                raise ValueError("Incomplete H5AD export.")
            data = body.read(count)
            if len(data) != count:
                raise ValueError("Incomplete H5AD export.")
            length -= count
            return data

        tag, size, source_end = _HEADER.unpack(read_exact(_HEADER.size))
        if tag != b"SCTGSEA1" or not 0 < size < 2**53 or source_end > min(size, source_size):
            raise ValueError("Invalid source extent for this H5AD export.")
        patches = tempfile.TemporaryFile()
        try:
            previous_end = 0
            while length:
                header = read_exact(_RECORD.size)
                offset, count = _RECORD.unpack(header)
                if (
                    offset < previous_end
                    or offset % _PAGE
                    or count != min(_PAGE, size - offset)
                    or count <= 0
                ):
                    raise ValueError("Invalid or overlapping H5AD export pages.")
                patches.write(header)
                patches.write(read_exact(count))
                previous_end = offset + count
            patches.seek(0)
            return cls(size, source_end, patches)
        except BaseException:
            patches.close()
            raise

    def chunks(self, source: BinaryIO) -> Iterator[bytes]:
        def original(start: int, end: int) -> Iterator[bytes]:
            source.seek(start)
            while start < min(end, self.source_end):
                count = min(_BLOCK, end - start, self.source_end - start)
                data = source.read(count)
                if len(data) != count:
                    raise OSError("The source study changed during export.")
                yield data
                start += count
            while start < end:
                count = min(_BLOCK, end - start)
                yield bytes(count)
                start += count

        cursor = 0
        while header := self.patches.read(_RECORD.size):
            offset, count = _RECORD.unpack(header)
            if cursor < offset:
                yield from original(cursor, offset)
            yield self.patches.read(count)
            cursor = offset + count
        if cursor < self.size:
            yield from original(cursor, self.size)


class PendingDownloads:
    """Expire unclaimed attachments and transfer each claimed file to one request."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, tuple[StudyDownload, threading.Timer]] = {}
        self._closed = False

    def add(self, item: StudyDownload) -> str:
        token = secrets.token_urlsafe(32)
        timer = threading.Timer(300, self._discard, args=(token,))
        timer.daemon = True
        with self._lock:
            if self._closed:
                item.patches.close()
                raise OSError("The launcher closed.")
            self._pending[token] = (item, timer)
            timer.start()
        return token

    def take(self, token: str) -> StudyDownload | None:
        with self._lock:
            entry = self._pending.pop(token, None)
        if entry is None:
            return None
        item, timer = entry
        timer.cancel()
        return item

    def _discard(self, token: str) -> None:
        item = self.take(token)
        if item is not None:
            item.patches.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            pending = list(self._pending.values())
            self._pending.clear()
        for item, timer in pending:
            timer.cancel()
            item.patches.close()
