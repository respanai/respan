from __future__ import annotations

import asyncio
import contextlib
import math
import time
from collections.abc import Mapping
from typing import Any
from urllib.parse import unquote, urlencode, urlsplit, urlunsplit

from ._websocket import (
    WebSocketConnection,
    WebSocketConnector,
)
from .errors import SpanError
from .protocol import HTTP_RETRY_STATUSES as HTTP_RETRY_STATUSES
from .protocol import is_finite_number, validate_server_message

# Canonical timeouts and limits per spec/protocol/state_machine.json
HTTP_REQUEST_TIMEOUT_S = 30.0
WS_CONNECT_TIMEOUT_S = 15.0
END_DRAIN_TIMEOUT_S = 5.0
ACK_INTERVAL_S = 1.0
# Ack after this many new results even when ACK_INTERVAL_S has not passed.
ACK_EVERY_RESULTS = 32
DEFAULT_HOLD_SECONDS = 60.0

MAX_RESULT_QUEUE = 1024
MAX_EVENT_QUEUE = 1024
MAX_OUTBOUND_QUEUE = 1024

POST_CREATE_RETRY_STATUSES: frozenset[int] = frozenset({429, 503})


class StreamCredentials(dict[str, Any]):
    """Validate an attachment once and preserve the HTTP response for create_stream()."""

    __slots__ = ("_token", "_url", "_res", "hold_seconds")

    def __init__(self, response: dict[str, Any], res: int) -> None:
        url = response.get("ws_url")
        token = response.get("token")
        if not (isinstance(url, str) and url.strip() and isinstance(token, str) and token.strip()):
            if "ws_url" in response and (not isinstance(url, str) or not url.strip()):
                raise SpanError("invalid ws_url", code="invalid_config")
            raise SpanError(
                "missing ws_url or token in create_stream response", code="transport"
            )
        try:
            parts = urlsplit(url)
            valid = parts.scheme in ("ws", "wss") and bool(parts.hostname) and parts.port != 0
        except ValueError:
            valid = False
        if not valid:
            raise SpanError("invalid ws_url", code="invalid_config")
        hold = response.get("hold_seconds", DEFAULT_HOLD_SECONDS)
        if not is_finite_number(hold) or hold < 0:
            raise SpanError("invalid hold_seconds", code="protocol_error")
        super().__init__(response)
        self.hold_seconds = float(hold)
        self._url = url
        self._res = res
        self._token = token

    def attach_url(self, ack: int, image_base: int | None = None, image_elapsed_ms: int = 0) -> str:
        return build_ws_attach_url(self._url, self._token, self._res, ack, image_base, image_elapsed_ms)

    def __repr__(self) -> str:
        return f"StreamCredentials(id={self.get('id')!r})"


def build_ws_attach_url(
    ws_url: str, token: str, res: int, ack: int,
    image_base: int | None = None, image_elapsed_ms: int = 0,
) -> str:
    parts = urlsplit(ws_url)
    if parts.scheme not in ("ws", "wss"):
        raise SpanError("invalid ws_url: expected ws:// or wss://", code="invalid_config")
    # Routing values may be opaque bytes. Decode only the names we replace.
    reserved = ("res", "token", "ack", "image_base", "image_elapsed_ms")
    routing = [
        part
        for part in parts.query.split("&")
        if part and unquote(part.partition("=")[0]) not in reserved
    ]
    session = [("token", token), ("ack", str(ack)), ("res", str(res))]
    # An image stream always names its base, 0 included: the gateway then knows the images
    # that follow may be ones it already received.
    if image_base is not None:
        session.extend(
            [("image_base", str(image_base)), ("image_elapsed_ms", str(image_elapsed_ms))]
        )
    query = "&".join([*routing, urlencode(session)])
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, parts.fragment))


async def connect_and_await_ack(
    connector: WebSocketConnector,
    url: str,
    kinds: Mapping[str, str],
    timeout_s: float,
    deadline: float = math.inf,
) -> tuple[WebSocketConnection, int]:
    """Return an acknowledged socket, closing it on any failed or cancelled attach."""
    async with asyncio.timeout(min(timeout_s, deadline - time.monotonic())):
        ws = await connector(url)
    try:
        async with asyncio.timeout(min(timeout_s, deadline - time.monotonic())):
            while True:
                kind, message = validate_server_message(await ws.recv(), kinds)
                if kind in ("ignored", "dropped"):
                    continue
                if kind == "ended":
                    raise SpanError("stream ended before initial ack", code="closed")
                if kind != "ack":
                    raise SpanError(
                        f"expected initial ack, got {kind!r}", code="protocol_error"
                    )
                return ws, int(message["seq"])
    except BaseException:
        with contextlib.suppress(Exception):
            async with asyncio.timeout(2):
                await ws.close()
        raise


class ReconnectController:
    """Short attachments without ACK progress share their original hold window."""

    def __init__(self, hold: float) -> None:
        self._hold = hold or 1.0
        self._attached: float | None = time.monotonic()
        self._deadline: float | None = None
        self._dropped_at: float | None = None
        self._client = self._server = 0

    def begin(self, client: int, server: int) -> float:
        if self._dropped_at is None:
            self._dropped_at = time.monotonic()
        if self._deadline is None or (
            self._attached is not None and self._dropped_at - self._attached >= self._hold
        ):
            self._deadline = self._dropped_at + self._hold
            self._delay = 0.2
            self._client, self._server = client, server
        self._attached = None
        return self._deadline

    def next_delay(self) -> float:
        delay = self._delay
        self._delay = min(2 * delay, 3.0)
        return delay

    def attached(self, server: int) -> None:
        self._attached = time.monotonic()
        self._dropped_at = None
        self.progress(self._client, server)

    def progress(self, client: int, server: int) -> None:
        if client > self._client or server > self._server:
            self._deadline = None
