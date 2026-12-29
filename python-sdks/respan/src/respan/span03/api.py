from __future__ import annotations

import asyncio
import contextlib
import json
import os
import uuid
from collections.abc import AsyncGenerator, Mapping
from functools import partial
from typing import Any, Self, TypeGuard, cast
from urllib.parse import quote
from weakref import WeakSet

import httpx

from ._sync import WatchResults
from ._uploads import VideoUpload
from ._watch import WatchGateway, WatchSession, watch_video
from ._websocket import (
    WebSocketClosed,
    WebSocketConnection,
    WebSocketConnector,
    default_ws_connect,
)
from .errors import SpanError
from .filters import stream_filters
from .protocol import (
    DEFAULT_MODEL,
    FrameResult,
    build_stream_config,
    classify_close_code,
    classify_http_error,
    parse_retry_after,
)
from .questions import Questions, question_kind
from .signals.verify import VerifierContext
from .stream import Stream, validate_max_fps
from .transport import (
    ACK_INTERVAL_S,
    END_DRAIN_TIMEOUT_S,
    HTTP_REQUEST_TIMEOUT_S,
    HTTP_RETRY_STATUSES,
    POST_CREATE_RETRY_STATUSES,
    WS_CONNECT_TIMEOUT_S,
    StreamCredentials,
    connect_and_await_ack,
)
from .vp9 import DEFAULT_MAX_BUFFER_BYTES, DEFAULT_MAX_BUFFER_FRAMES, ReplayBuffer

__all__ = ["AsyncSpan", "Span"]

DEFAULT_BASE_URL = "https://gateway.respan.ai"


def _valid_stream_id(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip()) and value not in (".", "..")


def resolve_base_url(explicit: str | None) -> str:
    """Select the API root when a client is created, preserving any proxy path."""
    url = (explicit or "").strip() or os.environ.get("RESPAN_GATEWAY_URL", "").strip()
    return (url or DEFAULT_BASE_URL).rstrip("/")


def _response_object(resp: httpx.Response, operation: str) -> dict[str, Any]:
    try:
        data = resp.json()
    except ValueError:
        # JSONDecodeError.doc may contain credentials. Discard the parser error.
        data = None
    if not isinstance(data, dict):
        raise SpanError(f"invalid {operation} response payload", code="transport")
    return cast("dict[str, Any]", data)


class AsyncSpan:
    """Async pure-Python Span-03 protocol v2 HTTP + WebSocket client (``/v1/streams``)."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        timeout: float = HTTP_REQUEST_TIMEOUT_S,
        ws_connect_timeout_s: float = WS_CONNECT_TIMEOUT_S,
        max_http_retries: int = 3,
        http_client: httpx.AsyncClient | None = None,
        ws_connect: WebSocketConnector | None = None,
    ) -> None:
        self._api_key = (
            api_key
            if api_key is not None
            else next(
                (
                    value.strip()
                    for name in ("RESPAN_API_KEY", "SPAN03_API_KEY")
                    if (value := os.getenv(name, "")).strip()
                ),
                "",
            )
        ).strip()
        if self._api_key.startswith("op://"):
            raise SpanError("resolve the API key before connecting", code="invalid_config")
        if not self._api_key and not (
            (base_url or "").strip() or os.getenv("RESPAN_GATEWAY_URL", "").strip()
        ):
            raise SpanError(
                "set RESPAN_API_KEY or configure an authenticating proxy", code="invalid_config"
            )
        base = resolve_base_url(base_url)
        if not base.startswith(("http://", "https://")):
            raise SpanError(
                "base_url must start with http:// or https://",
                code="invalid_config",
            )
        self.base_url = base
        self._timeout = float(timeout)
        self._ws_connect_timeout_s = max(0.05, float(ws_connect_timeout_s))
        self._max_http_retries = max(0, int(max_http_retries))
        self._owns_http = http_client is None
        self._http_client = http_client
        self._ws_connect: WebSocketConnector = ws_connect or default_ws_connect
        self._closed = False
        self._watches: set[WatchSession] = set()
        self._sync_rows: WeakSet[WatchResults] = WeakSet()

    @property
    def _http(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=self._timeout)
        return self._http_client

    def _require_open(self) -> None:
        if self._closed:
            raise SpanError("Span is closed", code="closed")

    def _headers(self) -> dict[str, str]:
        if self._api_key:
            return {"Authorization": f"Bearer {self._api_key}"}
        return {}

    async def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        content: bytes | None = None,
        extra_headers: Mapping[str, str] | None = None,
        allow_retry: bool = True,
        request_timeout_s: float | None = None,
    ) -> httpx.Response:
        """Execute an HTTP request with retry/backoff on allowed retryable statuses."""
        attempts = (self._max_http_retries + 1) if allow_retry else 1
        create = method == "POST"
        allowed_statuses = POST_CREATE_RETRY_STATUSES if create else HTTP_RETRY_STATUSES
        headers = self._headers()
        if extra_headers:
            headers.update(extra_headers)
        req_timeout = (
            request_timeout_s if request_timeout_s is not None else httpx.USE_CLIENT_DEFAULT
        )
        last_err: SpanError | httpx.InvalidURL | None = None
        for attempt in range(attempts):
            try:
                async with self._http.stream(
                    method,
                    url,
                    content=content,
                    headers=headers,
                    timeout=req_timeout,
                    # A redirect must not replay a stream operation on another route.
                    follow_redirects=False,
                ) as resp:
                    if method == "DELETE" and (resp.is_success or resp.status_code == 404):
                        return resp
                    await resp.aread()
            except httpx.InvalidURL:
                # A malformed authority can be reported as a port containing a password.
                last_err = httpx.InvalidURL("invalid HTTP request URL")
                break
            except httpx.HTTPError as exc:
                # HTTPX diagnostics can include signed URLs and header values.
                last_err = SpanError(
                    f"HTTP request failed ({type(exc).__name__})", code="transport", retryable=True
                )
                if not create and attempt + 1 < attempts:
                    await asyncio.sleep(min(0.1 * (2**attempt), 2.0))
                    continue
                # Leave the except block before raising, so the original URL
                # is not reachable through the replacement's exception context.
                break

            if resp.is_success:
                return resp

            retry_after = parse_retry_after(resp.headers)
            err = classify_http_error(resp.status_code, resp.text, retry_after=retry_after)
            if resp.status_code in allowed_statuses and attempt + 1 < attempts:
                delay = (
                    min(retry_after, 5.0)
                    if retry_after is not None
                    else min(0.1 * (2**attempt), 2.0)
                )
                await asyncio.sleep(delay)
                continue
            raise err
        assert last_err is not None
        raise last_err

    async def create_stream(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        questions: Questions | None = None,
        model: str = DEFAULT_MODEL,
        res: int = 640,
        answers_per_s: Mapping[str, int] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """``POST /v1/streams`` — create a v2 stream and obtain its WebSocket URL and token."""
        self._require_open()
        payload = build_stream_config(
            config,
            questions=questions,
            model=model,
            res=res,
            answers_per_s=answers_per_s,
            metadata=metadata,
        )
        return await self._post_stream(payload)

    async def _post_stream(self, payload: dict[str, Any]) -> StreamCredentials:
        # A retry must reuse both the key and the original bytes, even if the
        # caller changes nested metadata or choices during backoff.
        try:
            body = json.dumps(
                payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode()
        except (TypeError, ValueError, RecursionError):
            # Encoding errors can retain the entire request, including metadata.
            body = None
        if body is None:
            raise SpanError("stream config must be valid UTF-8 JSON", code="invalid_config")
        resp = await self._request_with_retry(
            "POST",
            f"{self.base_url}/v1/streams",
            content=body,
            extra_headers={
                "Idempotency-Key": str(uuid.uuid4()),
                "Content-Type": "application/json",
            },
        )
        created = _response_object(resp, "create_stream")
        stream_id = created.get("id")
        if not _valid_stream_id(stream_id):
            raise SpanError("invalid create_stream response id", code="transport")
        try:
            return StreamCredentials(created, payload["res"])
        except SpanError:
            with contextlib.suppress(Exception):
                await self._delete_stream_best_effort(stream_id)
            raise

    def _stream_url(self, stream_id: str) -> str:
        if not _valid_stream_id(stream_id):
            raise SpanError("invalid stream id", code="invalid_config")
        return f"{self.base_url}/v1/streams/{quote(stream_id, safe='')}"

    async def get_stream(self, stream_id: str) -> dict[str, Any]:
        """``GET /v1/streams/{id}`` — inspect stream status, seq counters, and delay."""
        self._require_open()
        resp = await self._request_with_retry("GET", self._stream_url(stream_id))
        return _response_object(resp, "get_stream")

    async def delete_stream(self, stream_id: str) -> None:
        """``DELETE /v1/streams/{id}`` — end the stream (404 is treated as already deleted)."""
        self._require_open()
        await self._request_with_retry(
            "DELETE",
            self._stream_url(stream_id),
        )

    async def _delete_stream_best_effort(self, stream_id: str) -> None:
        """Single best-effort DELETE with short timeout (<= 5s, no retries), even after aclose()."""
        short_timeout = min(self._timeout, END_DRAIN_TIMEOUT_S)
        # HTTPX applies timeouts per I/O operation, not across the whole request.
        async with asyncio.timeout(short_timeout):
            # Never bypass a caller's proxy or transport after the SDK is closed.
            if not self._owns_http or not self._closed:
                await self._request_with_retry(
                    "DELETE",
                    self._stream_url(stream_id),
                    allow_retry=False,
                    request_timeout_s=short_timeout,
                )
                return
            async with (
                httpx.AsyncClient(timeout=short_timeout) as fallback,
                fallback.stream(
                    "DELETE", self._stream_url(stream_id), headers=self._headers()
                ) as resp,
            ):
                if not resp.is_success and resp.status_code != 404:
                    await resp.aread()
                    raise classify_http_error(resp.status_code, resp.text)

    async def connect(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        questions: Questions | None = None,
        filters: Mapping[str, Mapping[str, Any]] | None = None,
        model: str = DEFAULT_MODEL,
        res: int = 640,
        answers_per_s: Mapping[str, int] | None = None,
        metadata: Mapping[str, Any] | None = None,
        verifier_context: VerifierContext | None = None,
        max_fps: float | None = None,
        max_buffer_bytes: int = DEFAULT_MAX_BUFFER_BYTES,
        max_buffer_frames: int = DEFAULT_MAX_BUFFER_FRAMES,
        ack_interval_s: float = ACK_INTERVAL_S,
        ws_connect_timeout_s: float | None = None,
    ) -> Stream:
        """Return raw results for every question. Only IDs in filters produce signals."""
        self._require_open()
        payload = build_stream_config(
            config,
            questions=questions,
            model=model,
            res=res,
            answers_per_s=answers_per_s,
            metadata=metadata,
        )
        declared = payload["questions"]
        kinds = {q["id"]: question_kind(q) for q in declared}
        engine = stream_filters(declared, filters)
        max_fps = validate_max_fps(max_fps)
        replay = ReplayBuffer(max_bytes=max_buffer_bytes, max_frames=max_buffer_frames)
        ack_interval_s = max(0.05, float(ack_interval_s))
        connect_timeout = (
            max(0.05, float(ws_connect_timeout_s))
            if ws_connect_timeout_s is not None
            else self._ws_connect_timeout_s
        )
        created = await self._post_stream(payload)
        stream_id = str(created["id"])
        ws: WebSocketConnection | None = None
        started = False
        try:
            attach_url = created.attach_url(0)
            ws, initial_ack_seq = await connect_and_await_ack(
                self._ws_connect, attach_url, kinds, connect_timeout
            )
            replay.apply_server_ack(initial_ack_seq)
            created.setdefault("model", payload["model"])
            stream = Stream(
                delete_stream=self._delete_stream_best_effort,
                created=created,
                max_fps=max_fps,
                engine=engine,
                question_kinds=kinds,
                verifier_context=verifier_context,
                replay=replay,
                ws_connect=self._ws_connect,
                ack_interval_s=ack_interval_s,
                ws_connect_timeout_s=connect_timeout,
            )
            stream._start(ws)  # pyright: ignore[reportPrivateUsage]  # Client owns attachment.
            started = True
            return stream
        except WebSocketClosed as closed:
            disp = classify_close_code(closed.code)
            msg = closed.reason or f"WebSocket closed with code {closed.code}"
            raise SpanError(
                msg,
                code=disp.error_code,
                retryable=disp.retryable,
            ) from closed
        except SpanError:
            raise
        except Exception as exc:
            # Connector and conversion errors may quote a signed URL or wire value.
            failure = SpanError(
                f"WebSocket connect failed ({type(exc).__name__})", code="transport", retryable=True
            )
        finally:
            # Ownership transfers only when the worker has started successfully.
            if not started:
                try:
                    if ws is not None:
                        with contextlib.suppress(Exception):
                            async with asyncio.timeout(2):
                                await ws.close()
                finally:
                    with contextlib.suppress(Exception):
                        await self._delete_stream_best_effort(stream_id)
        raise failure

    async def watch(
        self,
        source: Any,
        questions: Questions,
        *,
        fps: int = 5,
        res: int = 640,
        model: str = DEFAULT_MODEL,
        encode_locally: bool = False,
    ) -> AsyncGenerator[FrameResult]:
        """Watch a video path, camera, HTTP source, encoded image or image sequence.

        Forward original inputs by default. Set encode_locally for VP9 capture
        from a file or RTSP camera. Use contextlib.aclosing on early exit if
        the client stays open.
        """
        self._require_open()
        config = build_stream_config(
            None, questions=questions, model=model, res=res, answers_per_s=None, metadata=None
        )
        upload = VideoUpload(self._http, self.base_url, self._headers(), self._request_with_retry)
        gateway = WatchGateway(upload, self._ws_connect, self._delete_stream_best_effort)
        session = WatchSession(watch_video(self, source, config, fps, encode_locally, gateway))
        self._watches.add(session)
        try:
            while not self._closed:
                result = await session.read()
                if result is None:
                    break
                yield result
        finally:
            self._watches.discard(session)
            await session.aclose()

    async def aclose(self) -> None:
        self._closed = True
        async with contextlib.AsyncExitStack() as cleanup:
            if (
                self._owns_http
                and self._http_client is not None
                and not self._http_client.is_closed
            ):
                cleanup.push_async_callback(self._http_client.aclose)
            while self._watches:
                cleanup.push_async_callback(self._watches.pop().aclose)

    async def __aenter__(self) -> AsyncSpan:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()


class Span(AsyncSpan):
    """Watch from a normal for loop. Existing async callers can still use async for."""

    def watch(
        self,
        source: Any,
        questions: Questions,
        *,
        fps: int = 5,
        res: int = 640,
        model: str = DEFAULT_MODEL,
        encode_locally: bool = False,
    ) -> WatchResults:
        """Ask a yes/no question or supply a list of typed questions."""
        start = partial(
            AsyncSpan.watch,
            source=source,
            questions=questions,
            fps=fps,
            res=res,
            model=model,
            encode_locally=encode_locally,
        )
        return WatchResults(start(self), start, self._sync_client)

    def _sync_client(self, watch: WatchResults) -> AsyncSpan:
        self._sync_rows.add(watch)
        self._require_open()
        # Keep the HTTP pool on the same loop as the watch that owns it.
        return AsyncSpan(
            self._api_key,
            base_url=self.base_url,
            timeout=self._timeout,
            ws_connect_timeout_s=self._ws_connect_timeout_s,
            max_http_retries=self._max_http_retries,
            http_client=None if self._owns_http else self._http_client,
            ws_connect=self._ws_connect,
        )

    def close(self) -> None:
        """Close outstanding synchronous watches. Use aclose() for asynchronous use."""
        self._closed = True
        with contextlib.ExitStack() as cleanup:
            for rows in list(self._sync_rows):
                cleanup.callback(rows.close)

    async def aclose(self) -> None:
        try:
            if self._sync_rows:
                await asyncio.to_thread(self.close)
        finally:
            await super().aclose()

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
