"""Video capture and lifetime of a single watch iterator."""

from __future__ import annotations

import asyncio
import json
import os
import struct
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import aclosing, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx

from ._inputs import MAX_IMAGE, MAX_UNIT, Unit, bad, inputs
from ._uploads import Results, VideoUpload, invalid
from ._websocket import WebSocketClosed, WebSocketConnector
from .errors import SpanError
from .media import Vp9Source
from .protocol import FrameResult
from .transport import StreamCredentials

if TYPE_CHECKING:
    from .api import AsyncSpan


class WatchSession:
    """Let client shutdown interrupt a blocked read without cancelling the caller's task."""

    def __init__(self, results: AsyncGenerator[FrameResult, None]) -> None:
        self._results = results
        self._pending: asyncio.Future[FrameResult | None] | None = None
        self._closing: asyncio.Task[None] | None = None

    async def read(self) -> FrameResult | None:
        if self._closing is not None:
            return None
        self._pending = asyncio.ensure_future(anext(self._results, None))
        try:
            return await self._pending
        except asyncio.CancelledError:
            caller = asyncio.current_task()
            if self._closing is not None and caller and not caller.cancelling():
                return None
            raise
        finally:
            self._pending = None

    async def aclose(self) -> None:
        if self._closing is None:
            self._closing = asyncio.create_task(self._close())
        await asyncio.shield(self._closing)

    async def _close(self) -> None:
        if self._pending is not None:
            self._pending.cancel()
            await asyncio.gather(self._pending, return_exceptions=True)
        await self._results.aclose()


@dataclass(frozen=True, slots=True)
class WatchGateway:
    upload: VideoUpload
    connector: WebSocketConnector
    cleanup: Callable[[str], Awaitable[None]]


class _InputWindow:
    """Keep only sizes in flight. Result ACKs have an independent cursor."""

    def __init__(self, ack: dict[str, Any]) -> None:
        if "input_window" not in ack and "input_window_bytes" not in ack:
            self.units, self.limit = 1, MAX_UNIT
        else:
            units, limit = ack.get("input_window"), ack.get("input_window_bytes")
            if (
                type(units) is not int
                or not 1 <= units <= 32
                or type(limit) is not int
                or not MAX_UNIT <= limit <= 2 * MAX_UNIT
            ):
                raise invalid("invalid relay input window")
            self.units, self.limit = units, limit
        self._sizes: list[int] = []
        self._sent = self._used = 0

    @property
    def empty(self) -> bool:
        return not self._sizes

    @property
    def full(self) -> bool:
        return len(self._sizes) == self.units or self._used == self.limit

    def reserve(self, size: int) -> int | None:
        if not 0 < size <= MAX_UNIT:
            raise bad("invalid input size")
        if self.full or self._used + size > self.limit:
            return None
        self._sizes.append(size)
        self._used += size
        self._sent += 1
        return self._sent - 1

    def acknowledge(self, cursor: object) -> None:
        last = self._sent - len(self._sizes)
        if type(cursor) is not int or not last < cursor <= self._sent:
            raise invalid("invalid input ACK")
        count = cursor - last
        self._used -= sum(self._sizes[:count])
        del self._sizes[:count]


async def _relay(
    client: AsyncSpan,
    first: Unit,
    source: AsyncIterator[Unit | bytes | Path],
    config: dict[str, Any],
    results: Results,
    gateway: WatchGateway,
) -> AsyncGenerator[FrameResult, None]:
    """Forward compressed units within the negotiated frame and payload limits."""
    creds = StreamCredentials(await client.create_stream(config))
    ws = None
    try:
        url = (
            creds.attach_url(0).partition("#")[0]
            + f"&encoding={first.encoding}&fps={results.fps}&res={config['res']}"
        )
        async with asyncio.timeout(20):
            ws = await gateway.connector(url)
            kind, ack = results.accept(await ws.recv())
        if (
            kind != "ack"
            or ack.get("seq") != 0
            or ack.get("encoding") != first.encoding
            or type(ack.get("input_next")) is not int
            or ack.get("input_next") != 0
        ):
            raise SpanError(
                "gateway does not accept " + first.encoding, code="unsupported_encoding"
            )
        window = _InputWindow(ack)
        pending: Unit | None = first
        reading: asyncio.Future[Unit | bytes | Path | None] | None = None
        receiving = asyncio.create_task(ws.recv())
        ending = eof = False
        try:
            while True:
                if pending is not None:
                    index = window.reserve(len(pending.data))
                    if index is not None:
                        async with asyncio.timeout(30):
                            await ws.send_bytes(
                                struct.pack(">QQB", index, pending.timestamp, pending.flags)
                                + pending.data
                            )
                        pending = None
                # At most one read ahead, including a unit blocked on byte credit.
                if not eof and reading is None and pending is None and not window.full:
                    reading = asyncio.ensure_future(anext(source, None))
                if eof and window.empty and not ending:
                    ending = True
                    async with asyncio.timeout(30):
                        await ws.send_text('{"type":"end"}')
                waiting: set[asyncio.Future[Any]] = {receiving}
                if reading is not None:
                    waiting.add(reading)
                async with asyncio.timeout(30):
                    ready, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                if receiving in ready:
                    kind, msg = results.accept(receiving.result())
                    if kind == "ended":
                        if not ending:
                            raise invalid("premature end of stream")
                        return
                    if msg.get("type") == "input_ack":
                        window.acknowledge(msg.get("next"))
                    elif isinstance(msg, FrameResult) or (kind == "dropped" and "seq" in msg):
                        async with asyncio.timeout(30):
                            await ws.send_text(json.dumps({"type": "ack", "seq": results.next}))
                        if isinstance(msg, FrameResult):
                            yield msg
                    receiving = asyncio.create_task(ws.recv())
                if reading is not None and reading in ready:
                    item = reading.result()
                    reading = None
                    if item is None:
                        eof = True
                    elif not isinstance(item, Unit) or item.encoding != first.encoding:
                        raise bad("invalid or changing stream format")
                    else:
                        pending = item
        finally:
            tasks: list[asyncio.Future[Any]] = [receiving]
            if reading is not None:
                tasks.append(reading)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        if ws is not None:
            with suppress(Exception):
                async with asyncio.timeout(2):
                    await ws.close()
        with suppress(Exception):
            await gateway.cleanup(creds["id"])


async def _send(
    client: AsyncSpan,
    config: dict[str, Any],
    frames: AsyncIterator[bytes | Unit | Path],
    first: bytes,
    *,
    video_fps: int | None = None,
    live: bool = False,
) -> AsyncGenerator[FrameResult, None]:
    async with await client.connect(config) as stream:
        # Input completion starts the end handshake. Decisions may be sparse
        # or arrive only during drain, so they never grant permission to send.
        exhausted = False

        async def push() -> None:
            nonlocal exhausted
            frame: bytes | Unit | Path | None = first
            index = 0
            clock = asyncio.get_running_loop().time
            next_send = 0.0
            while frame is not None:
                if not isinstance(frame, bytes):
                    raise bad("input changed format")
                # Bound queued camera data by socket progress, even for fast files.
                await stream._wait_for_capacity(limit=8)  # pyright: ignore[reportPrivateUsage]
                if video_fps is not None:
                    # File encoders can outrun inference and exhaust the final drain window.
                    if not live:
                        await asyncio.sleep(max(0.0, next_send - clock()))
                        next_send = clock() + 1 / video_fps
                    await stream.send_vp9(frame, t_ms=None if live else index * 1000 // video_fps)
                else:
                    if len(frame) > MAX_IMAGE:
                        raise bad("image exceeds 4 MiB")
                    if await stream.send_image(frame) is None:
                        raise invalid("image not accepted")
                index += 1
                frame = await anext(frames, None)
            exhausted = True
            await stream.close()

        sender = asyncio.create_task(push())
        try:
            while True:
                receiving = asyncio.create_task(stream.receive())
                try:
                    if not sender.done():
                        await asyncio.wait((sender, receiving), return_when=asyncio.FIRST_COMPLETED)
                    if sender.done():
                        sender.result()
                    result = await receiving
                except BaseException:
                    receiving.cancel()
                    await asyncio.gather(receiving, return_exceptions=True)
                    raise
                if result is None:
                    if not exhausted:
                        raise invalid("stream ended before input finished")
                    await sender
                    if stream.dropped_frames:
                        raise invalid("image dropped")
                    return
                yield result
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)


async def watch_video(
    client: AsyncSpan,
    source: Any,
    config: dict[str, Any],
    fps: int,
    local: bool,
    gateway: WatchGateway,
) -> AsyncGenerator[FrameResult, None]:
    if type(fps) is not int or not 1 <= fps <= 240 or type(local) is not bool:
        raise bad("fps must be 1..240 and encode_locally must be a boolean")
    results = Results(config, fps)
    try:
        if local:
            if not isinstance(source, (str, os.PathLike)):
                raise bad("expected video path or RTSP URL")
            path = os.fspath(cast(str | os.PathLike[str], source))
            live = path.startswith(("rtsp://", "rtsps://"))
            if not live and "://" in path:
                raise bad("local encoding requires a file or RTSP URL")
            capture = Vp9Source(path, fps=fps, res=config["res"])
            async with aclosing(capture.frames()) as frames:
                start = await anext(frames, None)
                if start is None:
                    raise bad("empty video")
                async with aclosing(
                    _send(client, config, frames, start, video_fps=fps, live=live)
                ) as local_rows:
                    async for row in local_rows:
                        yield row
            return
        async with aclosing(inputs(source)) as items:
            first = await anext(items, None)
            if first is None:
                return
            if isinstance(first, Path):
                rows = gateway.upload.run(first, config, results)
            elif isinstance(first, Unit):
                rows = _relay(client, first, items, config, results, gateway)
            else:
                rows = _send(client, config, items, first)
            async with aclosing(rows):
                async for row in rows:
                    yield row
    except (
        OSError,
        httpx.HTTPError,
        httpx.InvalidURL,
        WebSocketClosed,
        asyncio.IncompleteReadError,
    ) as exc:
        failure = SpanError(f"watch transport failed ({type(exc).__name__})", code="transport")
    else:
        return
    raise failure
