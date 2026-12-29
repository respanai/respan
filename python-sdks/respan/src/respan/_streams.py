"""Blocking access to the native asyncio stream on one persistent event loop."""

from contextlib import ExitStack
from functools import partial
from threading import RLock
from typing import Any, Iterator, Self

from anyio.from_thread import BlockingPortal, start_blocking_portal

from .span03 import AsyncSpan, FrameResult, SignalEvent, Stream, StreamState


class SyncStream:
    def __init__(self, owner: "SyncStreams", portal: BlockingPortal, stream: Stream):
        self._owner = owner
        self._portal = portal
        self._stream = stream

    @property
    def stream_id(self) -> str:
        return self._stream.stream_id

    @property
    def state(self) -> StreamState:
        return self._stream.state

    def send_image(self, image_bytes: bytes) -> int | None:
        return self._portal.call(self._stream.send_image, image_bytes)

    def send_vp9(self, vp9_bytes: bytes, t_ms: int | None = None) -> int:
        return self._portal.call(self._stream.send_vp9, vp9_bytes, t_ms)

    def receive(self, *, wait_s: float | None = None) -> FrameResult | None:
        return self._portal.call(partial(self._stream.receive, wait_s=wait_s))

    def receive_event(self, *, wait_s: float | None = None) -> SignalEvent | None:
        return self._portal.call(partial(self._stream.receive_event, wait_s=wait_s))

    def results(self) -> Iterator[FrameResult]:
        while (row := self.receive()) is not None:
            yield row

    def events(self) -> Iterator[SignalEvent]:
        while (event := self.receive_event()) is not None:
            yield event

    def __iter__(self) -> Iterator[FrameResult]:
        return self.results()

    def close(self) -> None:
        self._owner._disconnect(self)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class SyncStreams:
    def __init__(self, key: str, url: str):
        self._key, self._url = key, url
        self._lock = RLock()
        self._stack = ExitStack()
        self._portal: BlockingPortal | None = None
        self._open: set[SyncStream] = set()
        self._closed = False

    def connect(self, config=None, **options: Any) -> SyncStream:
        """Connect a live stream. Sending and reading results are independent."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Respan client is closed")
            if self._portal is None:
                self._span = AsyncSpan(api_key=self._key, base_url=self._url)
                self._portal = self._stack.enter_context(start_blocking_portal())
                self._stack.callback(self._portal.call, self._span.aclose)
            try:
                stream = self._portal.call(partial(self._span.connect, config, **options))
            except BaseException:
                if not self._open:
                    self._stop()
                raise
            handle = SyncStream(self, self._portal, stream)
            self._open.add(handle)
            return handle

    def _stop(self) -> None:
        self._portal = None
        self._stack.close()

    def _disconnect(self, handle: SyncStream) -> None:
        with self._lock:
            if handle in self._open:
                self._open.remove(handle)
                try:
                    handle._portal.call(handle._stream.close)
                finally:
                    if not self._open:
                        self._stop()

    def _close(self) -> None:
        with self._lock, ExitStack() as cleanup:
            self._closed = True
            cleanup.callback(self._stop)
            for stream in self._open:
                cleanup.callback(stream.close)
