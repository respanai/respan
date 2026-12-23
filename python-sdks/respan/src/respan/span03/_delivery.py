import asyncio
import dis
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import suppress
from typing import Any, Generic, NoReturn, TypeVar, cast

from .errors import SpanError

_T = TypeVar("_T")


InboundMessage = tuple[str, dict[str, Any]]


class SocketInbox:
    """Single-reader FIFO. A peer close never competes for a message slot."""

    def __init__(self, capacity: int) -> None:
        # Reserve space for the single reader's in-flight message and terminal.
        # Backpressure applies before its next recv(), never before saving a read.
        self._queue = asyncio.Queue[InboundMessage | Exception](capacity + 2)
        self._slots = asyncio.Semaphore(capacity)
        self._tail_ack: dict[str, Any] | None = None
        self._terminal: Exception | None = None

    async def put(self, message: InboundMessage) -> None:
        if self._terminal is not None:
            raise RuntimeError("socket inbox already closed")
        kind, payload = message
        # ACKs are cumulative. Never move one past a result or another notification.
        if kind == "ack":
            if self._tail_ack is not None:
                self._tail_ack["seq"] = max(self._tail_ack["seq"], payload["seq"])
                return
            self._tail_ack = {"seq": payload["seq"]}
            message = kind, self._tail_ack
        else:
            self._tail_ack = None
        self._queue.put_nowait(message)
        await self._slots.acquire()

    def close(self, error: Exception) -> None:
        if self._terminal is None:
            self._terminal = error
            self._queue.put_nowait(error)

    async def get(self) -> InboundMessage | Exception:
        if self._terminal is not None and self._queue.empty():
            return self._terminal
        message = await self._queue.get()
        if not isinstance(message, Exception):
            self._slots.release()
            if message[1] is self._tail_ack:
                self._tail_ack = None
        return message


class TerminalFailure:
    """Preserve the original error and worker stack without accumulating callers."""

    def __init__(self, error: SpanError) -> None:
        self.error = error
        self._origin = error.__traceback__
        self._context = error.__context__
        # A failed write can keep the entire replay snapshot alive through
        # the context of a subsequent delivery error.
        pending: list[BaseException] = [error]
        seen: set[int] = set()
        while pending:
            exc = pending.pop()
            if id(exc) in seen:
                continue
            seen.add(id(exc))
            # Clearing a suspended application frame can close a verifier
            # coroutine which is still in use by another task.
            tb = exc.__traceback__
            while tb is not None:
                frame = tb.tb_frame
                package = frame.f_globals.get("__package__")
                # Before Python 3.13 frame.clear() can silently close a
                # suspended coroutine. An unwound finally can also change
                # f_lasti, so check for suspension rather than comparing offsets.
                if (
                    isinstance(package, str)
                    and (package == __package__ or package.startswith(f"{__package__}."))
                    and dis.opname[frame.f_code.co_code[frame.f_lasti]] != "YIELD_VALUE"
                ):
                    with suppress(RuntimeError):  # A running frame cannot be cleared.
                        frame.clear()
                tb = tb.tb_next
            if isinstance(exc, BaseExceptionGroup):
                pending.extend(cast(BaseExceptionGroup[BaseException], exc).exceptions)
            if exc.__context__ is not None:
                pending.append(exc.__context__)
            if exc.__cause__ is not None:
                pending.append(exc.__cause__)

    def reraise(self) -> NoReturn:
        try:
            raise self.error.with_traceback(self._origin)
        finally:
            # Raising inside a caller's except block replaces __context__.
            self.error.__context__ = self._context


class DeliveryIterator(AsyncIterator[_T]):
    """Closing a reader wakes it without consuming a result or closing the queue."""

    def __init__(self, queue: "DeliveryQueue[_T]") -> None:
        self._queue: DeliveryQueue[_T] | None = queue
        self._reading = False

    @property
    def closed(self) -> bool:
        return self._queue is None

    async def aclose(self) -> None:
        if self._queue is not None:
            if self._reading:
                self._queue.wake_readers()
            self._queue = None

    async def __anext__(self) -> _T:
        if self._queue is None:
            raise StopAsyncIteration
        if self._reading:
            raise RuntimeError("results iterator is already running")
        self._reading = True
        try:
            item = await self._queue.receive(None, reader=self)
        finally:
            self._reading = False
        if item is None:
            self._queue = None
            raise StopAsyncIteration
        return item


class DeliveryQueue(Generic[_T]):
    """Bound the live backlog and drain final events before surfacing terminal errors."""

    def __init__(self, capacity: int, preserve: Callable[[_T], bool] | None = None) -> None:
        self.maxsize = capacity
        self._preserve = preserve
        self._overflow = False
        self._items: deque[_T] = deque()
        self._ready = asyncio.Event()
        self._closed = False
        self._failure: TerminalFailure | None = None

    def wake_readers(self) -> None:
        self._ready.set()

    def qsize(self) -> int:
        return len(self._items)

    def push(self, item: _T) -> None:
        if self._closed:
            return
        if len(self._items) == self.maxsize:
            if self._preserve is None:
                self._overflow = True
                self._items.popleft()
            else:
                for index, existing in enumerate(self._items):
                    if not self._preserve(existing):
                        del self._items[index]
                        break
                else:
                    if not self._preserve(item):
                        return
                    self._items.popleft()
        self._items.append(item)
        self._ready.set()

    def close(self, failure: TerminalFailure | None, final: Iterable[_T] = ()) -> None:
        if self._closed:
            return
        # Final events are bounded by the active signals. Keep the live backlog intact.
        self._items.extend(final)
        self._closed = True
        self._failure = failure
        self._ready.set()

    async def receive(
        self, wait_s: float | None, *, reader: DeliveryIterator[_T] | None = None
    ) -> _T | None:
        if not self._items and not self._closed and wait_s == 0:
            raise TimeoutError("receive timed out")
        async with asyncio.timeout(wait_s):
            while not self._items and not self._closed:
                self._ready.clear()
                await self._ready.wait()
                if reader is not None and reader.closed:
                    return None
        if self._overflow:
            self._overflow = False
            raise SpanError("unread results were evicted", code="result_overflow")
        if self._items:
            return self._items.popleft()
        if self._failure is not None:
            self._failure.reraise()
        return None
