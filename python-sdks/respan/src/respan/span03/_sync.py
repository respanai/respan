"""Iteration mode is chosen by the caller, never by inspecting the running loop."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable, Iterator
from contextlib import ExitStack
from threading import Lock
from typing import TYPE_CHECKING, Any
from weakref import finalize

from anyio.from_thread import BlockingPortal, start_blocking_portal

from .protocol import FrameResult

if TYPE_CHECKING:
    from .api import AsyncSpan


class WatchResults(AsyncGenerator[FrameResult, None], Iterator[FrameResult]):
    """One lazy watch. Keep the alpha.9 async generator interface on Span."""

    def __init__(
        self,
        asynchronous: AsyncGenerator[FrameResult, None],
        start: Callable[[AsyncSpan], AsyncGenerator[FrameResult, None]],
        make_client: Callable[[WatchResults], AsyncSpan],
    ) -> None:
        self._async = asynchronous
        self._start = start
        self._make_client = make_client
        self._lock = Lock()
        self._portal: BlockingPortal | None = None
        self._closed = False
        self._cleanup = ExitStack()
        self._mode: str | None = None

    def _select(self, mode: str) -> None:
        if self._mode is not None and self._mode != mode:
            raise RuntimeError("cannot mix sync and async reads on the same watch")
        self._mode = mode

    def __next__(self) -> FrameResult:
        self._select("sync")
        try:
            with self._lock:
                if self._closed:
                    raise StopIteration
                if self._portal is None:
                    # Keep heartbeats running while the caller processes a result.
                    client = self._make_client(self)
                    self._portal = self._cleanup.enter_context(start_blocking_portal())
                    self._cleanup.callback(self._portal.call, client.aclose)
                    finalize(self, self._cleanup.close)
                    self._rows = self._start(client)
                pending = self._portal.start_task_soon(anext, self._rows, None)
            # Let another thread call close() while a camera read is pending.
            result = pending.result()
            if result is None:
                raise StopIteration
            return result
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self._select("sync")
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._cleanup.close()

    async def asend(self, value: None) -> FrameResult:
        self._select("async")
        return await self._async.asend(value)

    async def athrow(self, *args: Any) -> FrameResult:
        self._select("async")
        return await self._async.athrow(*args)

    async def aclose(self) -> None:
        self._select("async")
        await self._async.aclose()
