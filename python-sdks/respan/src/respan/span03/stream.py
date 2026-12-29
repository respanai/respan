from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from ._delivery import DeliveryIterator, DeliveryQueue, InboundMessage, SocketInbox, TerminalFailure
from ._websocket import (
    WebSocketClosed,
    WebSocketConnection,
    WebSocketConnector,
    observe_close,
)
from .errors import SpanError
from .events import SignalEvent, StateEnded
from .filters import FilterEngine
from .protocol import (
    DEFAULT_MODEL,
    FrameResult,
    StreamState,
    classify_close_code,
    frame_result,
    is_finite_number,
    validate_server_message,
)
from .send_log import SendLog
from .signals import Signal
from .signals.verify import VerifierContext
from .timeline import Timeline
from .transport import (
    ACK_EVERY_RESULTS,
    ACK_INTERVAL_S,
    END_DRAIN_TIMEOUT_S,
    MAX_EVENT_QUEUE,
    MAX_OUTBOUND_QUEUE,
    MAX_RESULT_QUEUE,
    WS_CONNECT_TIMEOUT_S,
    ReconnectController,
    StreamCredentials,
    connect_and_await_ack,
)
from .vp9 import BufferedFrame, ReplayBuffer, pack_frame

__all__ = ["Stream"]


@dataclass(frozen=True, slots=True)
class _OutboundImage:
    encoded: bytes


@dataclass(frozen=True, slots=True)
class _OutboundEnd:
    """Last command in a draining stream."""


_OutboundCmd = BufferedFrame | _OutboundImage | _OutboundEnd


@dataclass(frozen=True, slots=True)
class _DefaultVerifierContext:
    model: str

    async def ask(self, question: Any) -> Any:
        raise SpanError(
            "question verification needs a verifier_context with ask()", code="invalid_config"
        )


def validate_max_fps(value: float | None) -> float | None:
    if value is None:
        return None
    if is_finite_number(value) and value > 0:
        return float(value)
    raise SpanError(f"max_fps must be finite and > 0, got {value!r}", code="invalid_config")


class Stream:
    """Async pure-Python Span-03 protocol v2 WebSocket stream.

    Features:
    * Explicit state machine (``connecting`` -> ``open`` / ``reconnecting`` -> ``closing``
      -> ``closed`` | ``failed``)
    * VP9 header validation and keyframe-first enforcement on :meth:`send_vp9`
    * Raw JPEG/PNG/WebP forwarding for edge transcoders via :meth:`send_image`
    * Keyframe-aligned replay, with acks every 32 results, every second and before end
    * Reconnect replay without duplicating queued frames or duplicate results
    * Persistent ``hold_seconds`` reconnect deadline and fail-fast on fatal close codes
    * Bounded queues (1024) preserving terminal ``StateEnded`` events and errors
    * Integrated 8-filter :class:`FilterEngine` exposing :meth:`receive`, :meth:`events`,
      :meth:`receive_event`, :attr:`values`, and :attr:`timeline`
    """

    def __init__(
        self,
        *,
        delete_stream: Callable[[str], Awaitable[None]],
        created: dict[str, Any],
        max_fps: float | None = None,
        engine: FilterEngine,
        question_kinds: dict[str, str] | None = None,
        verifier_context: VerifierContext | None = None,
        replay: ReplayBuffer,
        ws_connect: WebSocketConnector,
        ack_interval_s: float = ACK_INTERVAL_S,
        ws_connect_timeout_s: float = WS_CONNECT_TIMEOUT_S,
    ) -> None:
        self._delete_stream = delete_stream
        self._created = (
            created if isinstance(created, StreamCredentials)
            else StreamCredentials(created, created.get("res", 640))
        )
        self.stream_id: str = str(created["id"])
        self._engine = engine
        self._question_kinds = engine.question_kinds if question_kinds is None else question_kinds
        self._verifier_context = (
            verifier_context
            if verifier_context is not None
            else _DefaultVerifierContext(self.model)
        )
        self._log = SendLog(replay)
        self._dropped_frames: dict[str, int] = {}
        self._ws_connect = ws_connect
        # Keep custom intervals safely below the gateway's 60-second ACK timeout.
        self._ack_interval_s = min(30.0, max(0.05, float(ack_interval_s)))
        self._ws_connect_timeout_s = max(0.05, float(ws_connect_timeout_s))
        self._max_fps = max_fps
        self._last_paced: float | None = None
        self._state: StreamState = "open"
        self._failure: TerminalFailure | None = None
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None
        self._close_event = asyncio.Event()
        self._send_ready = asyncio.Event()
        self._cmd_queue: asyncio.Queue[_OutboundCmd] = asyncio.Queue(maxsize=MAX_OUTBOUND_QUEUE)
        self._result_queue = DeliveryQueue[FrameResult](MAX_RESULT_QUEUE)
        self._event_queue = DeliveryQueue[SignalEvent](
            MAX_EVENT_QUEUE, preserve=lambda event: isinstance(event, StateEnded)
        )
        self._worker: asyncio.Task[None]

    def _start(self, ws: WebSocketConnection) -> None:
        self._worker = asyncio.create_task(
            self._Session(self).run(ws), name=f"respan-v2-{self.stream_id}"
        )

    @property
    def state(self) -> StreamState:
        """Current state (``open``, ``reconnecting``, ``closing``, ``closed``, ``failed``)."""
        return self._state

    @property
    def error(self) -> SpanError | None:
        """Terminal :class:`SpanError` if the stream entered ``failed``, else ``None``."""
        return self._failure.error if self._failure is not None else None

    @property
    def server_ack(self) -> int:
        return self._log.replay.server_ack

    @property
    def dropped_frames(self) -> dict[str, int]:
        """Cumulative image drops reported by ingress, grouped by reason."""
        return self._dropped_frames.copy()

    @property
    def client_ack(self) -> int:
        return self._log.replay.client_ack

    @property
    def values(self) -> dict[str, Any]:
        """Snapshot of current filtered values per question id."""
        return self._engine.values

    @property
    def timeline(self) -> Timeline:
        """Client-side :class:`~respan.span03.timeline.Timeline` of observations and events."""
        return self._engine.timeline

    def timeline_text(self) -> str:
        """Compact human- and LLM-readable timeline summary."""
        return self._engine.timeline_text()

    def _set_state(self, state: StreamState) -> None:
        self._state = state

    def _fail(self, err: SpanError) -> None:
        if self._failure is None:
            self._failure = TerminalFailure(err)
        self._set_state("failed")
        self._closed = True
        self._close_event.set()
        self._send_ready.set()

    def _mark_closed(self) -> None:
        if self._state != "failed":
            self._set_state("closed")
        self._closed = True
        self._close_event.set()
        self._send_ready.set()

    def _require_sendable(self) -> None:
        if self._failure is not None:
            self._failure.reraise()
        if self._state in ("closing", "closed") or self._closed:
            raise SpanError("stream is closed", code="closed")

    def set_max_fps(self, max_fps: float | None) -> None:
        self._max_fps = validate_max_fps(max_fps)

    def should_send(self) -> bool:
        """Advisory pacing check: returns ``True`` when the next frame may be encoded/sent."""
        if self._max_fps is None or self._last_paced is None:
            return True
        return (time.monotonic() - self._last_paced) >= (1.0 / self._max_fps) - 1e-6

    async def _wait_for_capacity(self, limit: int = MAX_OUTBOUND_QUEUE) -> None:
        # No await between taking a slot, assigning a sequence and enqueueing.
        self._require_sendable()
        while self._cmd_queue.full() or self._cmd_queue.qsize() >= limit:
            self._send_ready.clear()
            await self._send_ready.wait()
            self._require_sendable()

    async def _take_cmd(self) -> _OutboundCmd:
        command = await self._cmd_queue.get()
        self._send_ready.set()
        return command

    def signal(self, question_id: str) -> Signal:
        """Access a signal enabled by the filters passed to connect()."""
        try:
            return self._engine.signal(question_id)
        except KeyError:
            message = (
                f"no filter configured for question {question_id!r}"
                if question_id in self._question_kinds
                else f"unknown question {question_id!r}"
            )
            raise SpanError(message, code="invalid_config") from None

    @property
    def model(self) -> str:
        return str(self._created.get("model") or DEFAULT_MODEL)

    async def send_vp9(self, vp9_bytes: bytes, t_ms: int | None = None) -> int:
        """Push one raw VP9 frame (frame 0 must be a keyframe).

        Returns assigned ``seq``. Never silently drops already-encoded VP9 frames
        (which would break the VP9 reference chain); callers wanting rate limiting
        should check :meth:`should_send` before encoding.
        """
        await self._wait_for_capacity()
        frame = self._log.vp9(vp9_bytes, t_ms)
        self._last_paced = time.monotonic()
        self._cmd_queue.put_nowait(frame)
        return frame.seq

    async def send_image(self, image_bytes: bytes) -> int | None:
        """Push one raw JPEG/PNG/WebP image frame to an image-capable gateway.

        Skips local VP9 header validation so the edge container transcodes to VP9.
        """
        if not image_bytes:
            raise SpanError("image payload must not be empty", code="invalid_config")
        self._require_sendable()
        if not self.should_send():
            return None
        await self._wait_for_capacity()
        if not self.should_send():
            return None
        seq = self._log.image()
        self._last_paced = time.monotonic()
        self._cmd_queue.put_nowait(_OutboundImage(bytes(image_bytes)))
        return seq

    async def receive(self, *, wait_s: float | None = None) -> FrameResult | None:
        """Return the next result or None at clean end. A deadline raises TimeoutError.

        After result_overflow, read again to drain retained results.
        Raises the stream's terminal :class:`SpanError` on failure (preserved across calls).
        """
        return await self._result_queue.receive(wait_s)

    def results(self) -> DeliveryIterator[FrameResult]:
        """Iterate raw results. After result_overflow, call anext again to resume."""
        return DeliveryIterator(self._result_queue)

    async def receive_event(self, *, wait_s: float | None = None) -> SignalEvent | None:
        """Return the next event with the same timeout and end semantics as receive()."""
        return await self._event_queue.receive(wait_s)

    async def events(self) -> AsyncIterator[SignalEvent]:
        """Yield filtered :class:`SignalEvent` objects until the stream ends."""
        while True:
            ev = await self.receive_event()
            if ev is None:
                return
            yield ev

    async def _apply_message(self, kind: str, message: dict[str, Any]) -> None:
        """Apply a validated message in delivery order."""
        if kind == "ack":
            self._log.replay.apply_server_ack(message["seq"])
            return
        if kind == "dropped":
            if "seq" in message:
                if message["seq"] < self.client_ack:
                    return
                self._log.replay.record_result_received(message["seq"])
            reason = message["reason"]
            self._dropped_frames[reason] = self._dropped_frames.get(reason, 0) + message["count"]
            return
        if kind != "result" or message["seq"] < self._log.replay.client_ack:
            return

        seq = int(message["seq"])
        client_seq = message.get("client_seq")
        if client_seq is not None and not self._log.images.answered(client_seq):
            # An image resent after a reconnect, answered twice by an older gateway.
            self._log.replay.record_result_received(seq)
            return
        t = self._log.result_time(message.get("client_seq", seq))
        result = frame_result(message, t)
        try:
            # An onset can fail verification after the previous state's end commits.
            await self._engine.process_verified(
                result, self._verifier_context, self._event_queue.push
            )
        except (ValueError, TypeError, KeyError) as exc:
            raise SpanError(
                f"malformed server result payload: {exc}", code="protocol_error"
            ) from exc
        # Never acknowledge results before verification succeeds.
        self._log.replay.record_result_received(seq)
        self._result_queue.push(result)

    async def close(self) -> None:
        """Gracefully send ``{"type": "end"}``, finalize states, and delete the remote stream."""
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._drain_and_delete())
        await asyncio.shield(self._close_task)

    async def _drain_and_delete(self) -> None:
        try:
            await self._drain()
        finally:
            with contextlib.suppress(Exception):
                await self._delete_stream(self.stream_id)

    async def _drain(self) -> None:
        if self._state not in ("closed", "failed"):
            self._state = "closing"
        self._closed = True
        self._close_event.set()
        self._send_ready.set()
        if not self._worker.done():
            try:
                async with asyncio.timeout(END_DRAIN_TIMEOUT_S):
                    if not self._cmd_queue.full():
                        self._cmd_queue.put_nowait(_OutboundEnd())
                    await asyncio.shield(self._worker)
            except TimeoutError:
                self._fail(SpanError("stream drain timed out", code="transport"))
                self._worker.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await self._worker
        if self._state != "failed":
            self._state = "closed"

    async def __aenter__(self) -> Stream:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    class _Session:
        """One worker owns reattachment, replay and pending reads for a stream."""

        def __init__(self, stream: Stream) -> None:
            self.stream = stream
            self.retry = ReconnectController(stream._created.hold_seconds)
            self.ack_cursor = 0
            # Delivery may finish several batches before the socket writer runs.
            self.ack_batches: deque[int] = deque(maxlen=MAX_RESULT_QUEUE // ACK_EVERY_RESULTS)
            self.ack_due = asyncio.Event()
            self.image_write_failed = False
            self.replay_request: tuple[int, float] | None = None
            self.unsent: _OutboundCmd | None = None

        async def reconnect(self) -> WebSocketConnection | None:
            attach = asyncio.create_task(self._reattach())
            closing = asyncio.create_task(self.stream._close_event.wait())
            try:
                await asyncio.wait((attach, closing), return_when=asyncio.FIRST_COMPLETED)
                return attach.result() if attach.done() else None
            finally:
                closing.cancel()
                attach.cancel()
                await asyncio.gather(closing, attach, return_exceptions=True)

        async def _reattach(self) -> WebSocketConnection | None:
            deadline = self.retry.begin(self.stream.client_ack, self.stream.server_ack)
            question_kinds = self.stream._question_kinds

            while time.monotonic() < deadline and not self.stream._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                await asyncio.sleep(min(self.retry.next_delay(), remaining))
                remaining = deadline - time.monotonic()
                if remaining <= 0.0 or self.stream._closed:
                    break

                url = self.stream._created.attach_url(
                    self.stream._log.replay.client_ack,
                    self.stream._log.images.image_base(),
                    self.stream._log.elapsed_ms(),
                )
                try:
                    new_ws, ack_seq = await connect_and_await_ack(
                        self.stream._ws_connect,
                        url,
                        question_kinds,
                        self.stream._ws_connect_timeout_s,
                        deadline,
                    )
                except SpanError as exc:
                    if exc.code == "closed":
                        return None
                    if exc.retryable:
                        continue
                    raise
                except WebSocketClosed as closed:
                    disp = classify_close_code(closed.code)
                    if disp.action == "clean_end":
                        self._require_delivered()
                        return None
                    if not disp.retryable:
                        err_msg = closed.reason or f"WebSocket closed with code {closed.code}"
                        raise SpanError(err_msg, code=disp.error_code) from closed
                    continue
                except Exception:
                    continue

                # The attach URL already carried this result cursor.
                self.ack_batches.clear()
                self.ack_due.clear()
                self.ack_cursor = self.stream.client_ack
                self.replay_request = ack_seq, deadline
                return new_ws
            if self.stream._closed:
                return None
            raise SpanError(
                "failed to reconnect within hold_seconds", code="transport", retryable=True
            )

        @staticmethod
        async def _close_socket(ws: WebSocketConnection) -> None:
            with contextlib.suppress(Exception):
                async with asyncio.timeout(2):
                    await ws.close()

        async def run(self, ws: WebSocketConnection) -> None:
            stream = self.stream
            new_ws: WebSocketConnection | None = None
            try:
                while await self._pump(ws):
                    if stream._closed:
                        raise SpanError("connection lost during drain", code="transport")
                    stream._set_state("reconnecting")
                    await self._close_socket(ws)
                    new_ws = await self.reconnect()
                    if new_ws is not None:
                        ws = new_ws
                    if stream._closed and (
                        self.image_write_failed or stream._log.has_pending(stream._log.images.sent)
                    ):
                        raise SpanError("closed with undelivered frames", code="transport")
                    if new_ws is None or stream._closed:
                        break
            except SpanError as exc:
                stream._fail(exc)
            except Exception as exc:
                failure = SpanError(f"internal stream loop error: {exc}", code="transport")
                failure.__cause__ = exc
                stream._fail(failure)
            finally:
                try:
                    await self._close_socket(ws)
                finally:
                    stream._mark_closed()
                    self.unsent = None
                    while not stream._cmd_queue.empty():
                        stream._cmd_queue.get_nowait()
                    stream._log.finish()
                    stream._event_queue.close(
                        stream._failure, stream._engine.finish("stream_ended")
                    )
                    stream._result_queue.close(stream._failure)
                    # traceback.clear_frames skips this still-running frame.
                    del self, stream, ws, new_ws

        async def _read_socket(self, ws: WebSocketConnection, inbox: SocketInbox) -> Exception:
            kinds = self.stream._question_kinds
            while True:
                for _ in range(MAX_RESULT_QUEUE):
                    try:
                        raw = await ws.recv()
                    except Exception as exc:
                        inbox.close(exc)
                        return exc
                    try:
                        message = validate_server_message(raw, kinds)
                    except SpanError as exc:
                        inbox.close(exc)
                        return exc
                    await inbox.put(message)
                # A run of coalesced ACKs may never block on a queue slot.
                await asyncio.sleep(0)

        @staticmethod
        def _raise_fatal_close(closed: WebSocketClosed) -> None:
            disposition = classify_close_code(closed.code)
            if not disposition.retryable and disposition.action != "clean_end":
                detail = closed.reason or f"WebSocket closed with code {closed.code}"
                raise SpanError(detail, code=disposition.error_code) from closed

        async def _drain_peer_close(self, error: Exception, delivery: asyncio.Task[bool]) -> bool:
            # Drain accepted messages in order once the transport has closed.
            retryable = not isinstance(error, SpanError) and (
                not isinstance(error, WebSocketClosed) or classify_close_code(error.code).retryable
            )
            deadline = (
                self.retry.begin(self.stream.client_ack, self.stream.server_ack)
                if retryable
                else time.monotonic() + END_DRAIN_TIMEOUT_S
            )
            while True:
                timeout = max(0.1, deadline - time.monotonic())
                done, _ = await asyncio.wait({delivery}, timeout=timeout)
                if delivery in done:
                    return delivery.result()
                if not retryable:
                    break
                # A result ahead of the close may have advanced the ACK.
                renewed = self.retry.begin(self.stream.client_ack, self.stream.server_ack)
                if renewed <= deadline:
                    break
                deadline = renewed
            if isinstance(error, SpanError):
                raise error
            if isinstance(error, WebSocketClosed):
                self._raise_fatal_close(error)
            raise SpanError("delivery stalled after socket close", code="transport")

        async def _deliver(self, inbox: SocketInbox) -> bool:
            while True:
                outcome = await self._read(await inbox.get())
                if outcome is not None:
                    return outcome

        async def _read(self, raw: InboundMessage | Exception) -> bool | None:
            """Return True for retry, False for clean end, None for more messages."""
            stream = self.stream
            if isinstance(raw, WebSocketClosed):
                closed = raw
                disp = classify_close_code(closed.code)
                if disp.action == "clean_end":
                    self._require_delivered()
                    return False
                if stream._closed and disp.retryable:
                    raise SpanError(
                        f"WebSocket closed during drain ({closed.code})", code="transport"
                    ) from closed
                self._raise_fatal_close(closed)
                return True
            if isinstance(raw, SpanError):
                raise raw
            if isinstance(raw, Exception):
                return True
            kind, payload = raw
            if kind == "ended":
                return False
            await stream._apply_message(kind, payload)
            if stream.client_ack - self.ack_cursor >= ACK_EVERY_RESULTS:
                self.ack_cursor = stream.client_ack
                self.ack_batches.append(self.ack_cursor)
                self.ack_due.set()
            self.retry.progress(stream.client_ack, stream.server_ack)
            return None

        async def _next(self) -> _OutboundCmd:
            if self.unsent is not None:
                cmd, self.unsent = self.unsent, None
                return cmd
            # Close cannot append an end marker while the queue is full.
            if self.stream._closed and self.stream._cmd_queue.empty():
                return _OutboundEnd()
            return await self.stream._take_cmd()

        def _require_delivered(self) -> None:
            if self.image_write_failed or self.stream._log.has_pending(
                self.stream._log.images.sent
            ):
                raise SpanError("closed with undelivered frames", code="transport")

        async def _replay(
            self, ws: WebSocketConnection, frames: list[BufferedFrame], ack: int, deadline: float
        ) -> None:
            async with asyncio.timeout(deadline - time.monotonic()):
                for frame in frames:
                    await ws.send_bytes(pack_frame(frame.seq, frame.vp9, frame.t_ms))
                # From the image_base the attach named: the gateway skips those it received.
                for image in self.stream._log.images.unanswered():
                    await ws.send_bytes(image)
            self.image_write_failed = False
            self.retry.attached(ack)
            if not self.stream._closed:
                self.stream._set_state("open")

        async def _wait_for_ack(self) -> bool:
            """Only a timer expiry should flush an incomplete batch."""
            try:
                async with asyncio.timeout(self.stream._ack_interval_s):
                    await self.ack_due.wait()
                return False
            except TimeoutError:
                return True

        async def _acknowledge(self, ws: WebSocketConnection, *, force: bool) -> None:
            self.ack_due.clear()
            batches = list(self.ack_batches)
            self.ack_batches.clear()
            if force and self.stream.client_ack > self.ack_cursor:
                self.ack_cursor = self.stream.client_ack
                batches.append(self.ack_cursor)
            for ack in batches:
                await ws.send_text(json.dumps({"type": "ack", "seq": ack}))

        async def _pump(self, ws: WebSocketConnection) -> bool:
            """Run one attachment. Retain any dequeued command that lost a race with disconnect."""
            inbox = SocketInbox(MAX_RESULT_QUEUE)
            closed = observe_close(ws)
            reader = asyncio.create_task(self._read_socket(ws, inbox))
            delivery = asyncio.create_task(self._deliver(inbox))
            command: asyncio.Task[_OutboundCmd] | None = asyncio.create_task(self._next())
            tick = asyncio.create_task(self._wait_for_ack())

            async def finish_before_retry(error: Exception) -> bool:
                # Never cancel a verifier halfway through applying an unacknowledged result.
                self.retry.begin(self.stream.client_ack, self.stream.server_ack)
                # Prefer a concurrent peer close over the write error.
                pending: set[asyncio.Task[Any]] = {reader, delivery}
                if closed is not None:
                    pending.add(closed)
                await asyncio.wait(pending, timeout=0.1, return_when=asyncio.FIRST_COMPLETED)
                if delivery.done():
                    retry = delivery.result()
                else:
                    if reader.done():
                        error = reader.result()
                    elif closed is not None and closed.done():
                        error = closed.result()
                    else:
                        reader.cancel()
                        inbox.close(error)
                    retry = await self._drain_peer_close(error, delivery)
                if not retry:
                    self._require_delivered()
                return retry

            try:
                if self.replay_request is not None:
                    ack, deadline = self.replay_request
                    self.replay_request = None
                    frames = self.stream._log.replay.resume(ack)
                    try:
                        await self._replay(ws, frames, ack, deadline)
                        del frames
                    except Exception as exc:
                        return await finish_before_retry(exc)
                while True:
                    pending: set[asyncio.Task[Any]] = {reader, delivery, tick}
                    if closed is not None:
                        pending.add(closed)
                    if command is not None:
                        pending.add(command)
                    done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    if delivery in done:
                        return delivery.result()
                    if reader in done:
                        return await self._drain_peer_close(reader.result(), delivery)
                    if closed is not None and closed in done:
                        return await self._drain_peer_close(closed.result(), delivery)
                    if command is not None and command in done:
                        cmd = command.result()
                        command = None
                        if isinstance(cmd, _OutboundEnd):
                            try:
                                await self._acknowledge(ws, force=True)
                                await ws.send_text(json.dumps({"type": "end"}))
                            except Exception as exc:
                                return await finish_before_retry(exc)
                        else:
                            if isinstance(cmd, BufferedFrame):
                                self.stream._log.replay.retain(cmd)
                                payload = pack_frame(cmd.seq, cmd.vp9, cmd.t_ms)
                            else:
                                self.stream._log.images.record_sent(cmd.encoded)
                                payload = cmd.encoded
                            try:
                                await ws.send_bytes(payload)
                            except Exception as exc:
                                self.image_write_failed = isinstance(cmd, _OutboundImage)
                                return await finish_before_retry(exc)
                            command = asyncio.create_task(self._next())
                    if tick in done:
                        try:
                            await self._acknowledge(ws, force=tick.result())
                        except Exception as exc:
                            return await finish_before_retry(exc)
                        tick = asyncio.create_task(self._wait_for_ack())
            except asyncio.CancelledError as exc:
                # A cancelled verifier must not turn a failed result into clean EOF.
                # Preserve cancellation of the worker itself, including drain timeouts.
                if not delivery.cancelled() or self.stream._worker.cancelling():
                    raise
                raise SpanError("verification cancelled", code="verification_error") from exc
            finally:
                if command is not None and command.done() and not command.cancelled():
                    self.unsent = command.result()
                tasks: list[asyncio.Task[Any]] = [
                    t for t in (reader, delivery, command, tick, closed) if t is not None
                ]
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
