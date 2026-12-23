"""Local sources. No gateway credentials are ever given to a source client."""

from __future__ import annotations

import asyncio
import importlib
import io
import os
import struct
import tempfile
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

import httpx
from python_multipart.multipart import MultipartParser, parse_options_header

from .errors import SpanError
from .media import worker_path, worker_pipe

MAX_IMAGE = 4 * 1024 * 1024
MAX_UNIT = 16 * 1024 * 1024
IMAGES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heif", ".heic", ".avif")


def bad(message: str) -> SpanError:
    return SpanError(message, code="invalid_config")


@dataclass(frozen=True, slots=True)
class Unit:
    encoding: str
    data: bytes
    timestamp: int = 0
    flags: int = 0


def image(value: Any) -> bytes:
    if isinstance(value, (str, Path)):
        with Path(value).open("rb") as file:
            value = file.read(MAX_IMAGE + 1)
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, (bytes, bytearray)):
        if not value or len(value) > MAX_IMAGE:
            raise bad("invalid image size")
        return bytes(value)
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        if (
            str(value.dtype) != "uint8"
            or len(value.shape) not in (2, 3)
            or (len(value.shape) == 3 and value.shape[2] not in (3, 4))
        ):
            raise bad("expected uint8 grayscale, BGR or BGRA")
        try:
            cv = importlib.import_module("cv2")
        except ImportError:
            try:
                pil = importlib.import_module("PIL.Image")
            except ImportError:
                raise bad("array input requires OpenCV or Pillow") from None
            value = pil.fromarray(value if value.ndim == 2 else value[:, :, :3][:, :, ::-1])
        else:
            ok, data = cv.imencode(".jpg", value)
            if not ok:
                raise bad("JPEG conversion failed")
            return data.tobytes()
    if hasattr(value, "convert") and hasattr(value, "save"):
        out = io.BytesIO()
        value.convert("RGB").save(out, "JPEG")
        return out.getvalue()
    raise bad("expected an encoded image, PIL image or OpenCV array")


async def _images(source: Any) -> AsyncGenerator[bytes]:
    if hasattr(source, "__aiter__"):
        it = aiter(source)
        try:
            async for value in it:
                yield await asyncio.to_thread(image, value)
        finally:
            close = getattr(it, "aclose", None)
            if close:
                await close()
    elif hasattr(source, "read") and hasattr(source, "isOpened"):
        while source.isOpened():
            ok, value = await asyncio.to_thread(source.read)
            if not ok:
                return
            yield await asyncio.to_thread(image, value)
    elif (
        isinstance(source, (bytes, bytearray, memoryview))
        or hasattr(source, "shape")
        or hasattr(source, "convert")
    ):
        yield await asyncio.to_thread(image, source)
    else:
        iterator = iter(source)
        # A synchronous camera generator may block in next(). Never execute
        # it on the event loop, or close it while it is still running.
        sentinel = object()

        def read() -> bytes | None:
            value = next(iterator, sentinel)
            return None if value is sentinel else image(value)

        def finish(task: asyncio.Task[bytes | None]) -> None:
            if not task.cancelled():
                task.exception()
            close = getattr(iterator, "close", None)
            if close:
                close()

        while True:
            pending = asyncio.create_task(asyncio.to_thread(read))
            try:
                data = await asyncio.shield(pending)
                if data is None:
                    return
                yield data
            except BaseException:
                pending.add_done_callback(finish)
                raise


async def _mjpeg(response: httpx.Response, boundary: bytes) -> AsyncGenerator[bytes]:
    pending = bytearray()
    ready: list[bytes] = []

    def append(data: bytes, start: int, end: int) -> None:
        if len(pending) + end - start > MAX_IMAGE:
            raise bad("MJPEG frame too large")
        pending.extend(data[start:end])

    def emit() -> None:
        if not pending.startswith(b"\xff\xd8") or not pending.endswith(b"\xff\xd9"):
            raise bad("malformed MJPEG")
        ready.append(bytes(pending))
        pending.clear()

    if not boundary:
        raise bad("MJPEG boundary missing")
    parser = MultipartParser(boundary, {"on_part_data": append, "on_part_end": emit})
    async for chunk in response.aiter_bytes():
        parser.write(chunk)
        for frame in ready:
            yield frame
        ready.clear()
    parser.finalize()
    if pending:
        raise bad("truncated MJPEG frame")


async def _fetch(http: httpx.AsyncClient, url: str) -> bytes:
    async with http.stream("GET", url) as response:
        response.raise_for_status()
        data = bytearray()
        async for chunk in response.aiter_bytes():
            if len(data) + len(chunk) > MAX_UNIT:
                raise bad("HLS segment too large")
            data.extend(chunk)
        return bytes(data)


async def _hls(http: httpx.AsyncClient, url: str, body: bytes) -> AsyncGenerator[Unit]:
    parse = importlib.import_module("m3u8").loads
    next_seq = None
    init = None
    depth = 0
    while True:
        if len(body) > 1024 * 1024 or not body.removeprefix(b"\xef\xbb\xbf").startswith(b"#EXTM3U"):
            raise bad("invalid HLS playlist")
        try:
            playlist = parse(body.decode("utf-8-sig"), uri=url)
        except (ValueError, IndexError, KeyError, TypeError):
            raise bad("invalid HLS playlist") from None
        if playlist.is_variant:
            depth += 1
            if depth > 4:
                raise bad("nested HLS playlists")
            url = playlist.playlists[0].absolute_uri
        else:
            for segment in playlist.segments:
                seq = segment.media_sequence
                if next_seq is not None and seq < next_seq:
                    continue
                if segment.byterange or (segment.key and segment.key.method != "NONE"):
                    raise bad("encrypted or byte-range HLS not supported")
                flags = (
                    4 if segment.discontinuity or (next_seq is not None and seq != next_seq) else 0
                )
                if segment.init_section:
                    if segment.init_section.byterange:
                        raise bad("byte-range HLS not supported")
                    uri = segment.init_section.absolute_uri
                    if init != uri or flags:
                        yield Unit("fmp4", await _fetch(http, uri), flags=2 | flags)
                        init = uri
                        flags = 0
                yield Unit(
                    "fmp4" if segment.init_section else "mpegts",
                    await _fetch(http, segment.absolute_uri),
                    flags=flags,
                )
                next_seq = seq + 1
            if playlist.is_endlist:
                return
            await asyncio.sleep(max(0.25, min(10, (playlist.target_duration or 2) / 2)))
        body = await _fetch(http, url)


async def _remote(url: str) -> AsyncGenerator[Unit | bytes | Path]:
    async with httpx.AsyncClient(timeout=30) as http, http.stream("GET", url) as response:
        response.raise_for_status()
        mime, params = parse_options_header(response.headers.get("content-type", ""))
        suffix = urlsplit(url).path.lower()
        if mime.lower() == b"multipart/x-mixed-replace":
            async with aclosing(_mjpeg(response, params.get(b"boundary", b""))) as frames:
                async for frame in frames:
                    yield frame
        elif suffix.endswith(".m3u8") or b"mpegurl" in mime.lower():
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > 1024 * 1024:
                    raise bad("HLS playlist too large")
            async with aclosing(_hls(http, url, bytes(body))) as units:
                async for unit in units:
                    yield unit
        elif mime.lower() == b"video/mp2t" and "content-length" not in response.headers:
            async for chunk in response.aiter_bytes(188 * 64):
                if len(chunk) % 188:
                    raise bad("truncated transport stream")
                yield Unit("mpegts", chunk)
        else:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "download"
                with path.open("wb") as file:
                    async for chunk in response.aiter_bytes():
                        await asyncio.to_thread(file.write, chunk)
                if suffix.endswith(IMAGES) or (mime.startswith(b"image/") and mime != b"image/gif"):
                    yield await asyncio.to_thread(image, path)
                else:
                    yield path


async def camera(url: str) -> AsyncGenerator[Unit | bytes]:
    async with worker_pipe([worker_path(), "copy", "0", "0", url]) as (proc, reader):
        async with asyncio.timeout(20):
            try:
                head = await reader.readexactly(32)
            except asyncio.IncompleteReadError:
                raise bad(
                    "RTSP capture failed. Check camera access and the media worker version."
                ) from None
        encoding = {b"H264": "h264", b"H265": "h265", b"MJPG": "jpeg"}.get(head[8:12])
        if not encoding or head[:8] != b"DKIF\x00\x00 \x00":
            raise bad("invalid RTSP worker response")
        first = True
        while True:
            async with asyncio.timeout(20):
                try:
                    header = await reader.readexactly(12)
                except asyncio.IncompleteReadError as e:
                    if not e.partial and not first and await proc.wait() == 0:
                        return
                    raise bad("camera disconnected") from None
                size, pts = struct.unpack("<IQ", header)
                if not 0 < size <= MAX_UNIT:
                    raise bad("invalid camera frame size")
                try:
                    payload = await reader.readexactly(size)
                except asyncio.IncompleteReadError:
                    raise bad("camera disconnected") from None
            yield payload if encoding == "jpeg" else Unit(encoding, payload, pts, int(first))
            first = False


async def inputs(source: Any) -> AsyncGenerator[Unit | bytes | Path]:
    if isinstance(source, os.PathLike):
        source = os.fspath(cast(os.PathLike[str], source))
    if isinstance(source, str):
        if source.startswith(("rtsp://", "rtsps://")):
            async with aclosing(camera(source)) as packets:
                async for packet in packets:
                    yield packet
        elif source.startswith(("http://", "https://")):
            async with aclosing(_remote(source)) as remote:
                async for item in remote:
                    yield item
        elif "://" in source:
            raise bad("unsupported source protocol")
        elif source.lower().endswith(IMAGES):
            yield await asyncio.to_thread(image, source)
        else:
            yield Path(source)
    else:
        async with aclosing(_images(source)) as frames:
            async for frame in frames:
                yield frame
