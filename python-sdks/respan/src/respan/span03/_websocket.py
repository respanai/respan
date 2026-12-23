"""WebSocket connector and handshake errors."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Protocol

from .errors import SpanError
from .protocol import classify_http_error, parse_retry_after


class WebSocketClosed(Exception):
    """Raised by :meth:`WebSocketConnection.recv` once the socket closes."""

    def __init__(
        self,
        code: int = 1000,
        reason: str = "",
    ) -> None:
        super().__init__(reason or f"WebSocket closed ({code})")
        self.code = code
        self.reason = reason


class WebSocketConnection(Protocol):
    """Minimal async WebSocket interface implemented by real clients and in-process fakes."""

    async def send_bytes(self, data: bytes) -> None: ...

    async def send_text(self, data: str) -> None: ...

    async def recv(self) -> str | bytes: ...

    async def close(self, code: int = 1000, reason: str = "") -> None: ...


WebSocketConnector = Callable[[str], Awaitable[WebSocketConnection]]


def _ws_closed_from_exc(exc: Exception) -> WebSocketClosed:
    """Translate library-specific WebSocket errors into :class:`WebSocketClosed`."""
    if isinstance(exc, WebSocketClosed):
        return exc
    rcvd = getattr(exc, "rcvd", None)
    if rcvd is not None:
        return WebSocketClosed(int(rcvd.code), str(rcvd.reason))
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return WebSocketClosed(code, str(getattr(exc, "reason", "")))
    return WebSocketClosed(1006, str(exc))


def handshake_error(status: int, headers: Mapping[str, str]) -> SpanError:
    """HTTP upgrade failures have no WebSocket close code."""
    error = classify_http_error(status, retry_after=parse_retry_after(headers))
    if status == 403:
        error.code = "unauthorized"
    elif status == 409:
        error.code = "already_attached"
    return error


class _WebsocketsAdapter:
    """Wraps a ``websockets`` asyncio client connection as a :class:`WebSocketConnection`."""

    def __init__(self, ws: Any) -> None:
        self._ws = ws

    async def send_bytes(self, data: bytes) -> None:
        try:
            await self._ws.send(data)
        except Exception as exc:
            raise _ws_closed_from_exc(exc) from exc

    async def send_text(self, data: str) -> None:
        try:
            await self._ws.send(data)
        except Exception as exc:
            raise _ws_closed_from_exc(exc) from exc

    async def recv(self) -> str | bytes:
        try:
            msg = await self._ws.recv()
        except Exception as exc:
            raise _ws_closed_from_exc(exc) from exc
        if isinstance(msg, bytes | bytearray):
            return bytes(msg)
        return str(msg)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        await self._ws.close(code=code, reason=reason)

    async def wait_closed(self) -> WebSocketClosed:
        await self._ws.wait_closed()
        return WebSocketClosed(self._ws.close_code or 1006, self._ws.close_reason or "")


def observe_close(ws: WebSocketConnection) -> asyncio.Task[WebSocketClosed] | None:
    """Observe transport shutdown even when the delivery inbox blocks recv()."""
    if isinstance(ws, _WebsocketsAdapter):
        return asyncio.create_task(ws.wait_closed())
    return None


async def default_ws_connect(url: str) -> WebSocketConnection:
    from websockets.asyncio.client import connect
    from websockets.exceptions import InvalidStatus, InvalidURI

    try:
        conn = await connect(url, compression=None, ping_interval=15.0, close_timeout=1.0)
    except InvalidURI:
        failure = SpanError("invalid WebSocket URI", code="transport", retryable=True)
    except InvalidStatus as exc:
        response = exc.response
        failure = handshake_error(response.status_code, response.headers)
    else:
        return _WebsocketsAdapter(conn)
    # Do not attach the connector exception with its signed URL to the public error.
    raise failure
