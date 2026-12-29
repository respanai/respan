"""End-to-end integration tests against the shared ``spec/mock-server/server.mjs``.

Spawns ``node ../spec/mock-server/server.mjs --port 0`` and exercises all 10
cross-SDK scenarios plus Python-specific regressions.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import threading
import time
import traceback
from collections.abc import AsyncGenerator, Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from .fakes.vp9 import synthetic_vp9_delta, synthetic_vp9_keyframe
from respan.span03 import AsyncSpan, FrameResult, Span, Question
from respan.span03._delivery import TerminalFailure
from respan.span03._websocket import WebSocketConnection, default_ws_connect, handshake_error
from respan.span03.errors import SpanError
from respan.span03.events import SignalEvent, StateEnded, Verification
from respan.span03.signals.verify import AskVerifier, VerifierContext
from respan.span03.transport import MAX_EVENT_QUEUE, MAX_RESULT_QUEUE
from respan.span03.vp9 import parse_vp9_header

MOCK_SERVER_PATH = Path(__file__).resolve().parents[4] / "tests" / "models" / "spec" / "mock-server" / "server.mjs"

pytestmark = [
    pytest.mark.skipif(
        shutil.which("node") is None, reason="node is required for spec mock server"
    ),
    pytest.mark.skipif(not MOCK_SERVER_PATH.exists(), reason="spec/mock-server/server.mjs missing"),
]


@pytest.fixture(scope="module")
def mock_server_url() -> Generator[str, None, None]:
    """Start the shared Node.js spec mock server on an ephemeral port."""
    proc = subprocess.Popen(
        ["node", str(MOCK_SERVER_PATH), "--port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    try:
        ready_line = proc.stdout.readline()
        assert ready_line.startswith("READY "), f"unexpected mock server output: {ready_line!r}"
        info = json.loads(ready_line.removeprefix("READY ").strip())
        url = str(info["url"])
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
        proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()


async def _inspect(base_url: str, stream_id: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=5.0) as hc:
        resp = await hc.get(f"{base_url}/_inspect/{stream_id}")
        resp.raise_for_status()
        return dict(resp.json())


async def _reset(base_url: str) -> None:
    async with httpx.AsyncClient(timeout=5.0) as hc:
        resp = await hc.post(f"{base_url}/_reset")
        resp.raise_for_status()


def _default_questions() -> list[dict[str, Any]]:
    return [
        {"id": "door", "text": "is the door open?", "type": "yes_no"},
        {"id": "people", "text": "how many people?", "type": "count"},
    ]


@pytest.mark.asyncio
async def test_watch_video(mock_server_url: str) -> None:
    path = os.getenv("RESPAN_WATCH_VIDEO")
    if not path:
        pytest.skip("set RESPAN_WATCH_VIDEO to tests/models/spec/mock-server/test.mp4")
    async with Span(api_key="test", base_url=mock_server_url) as client:
        results = [r async for r in client.watch(Path(path), questions=_default_questions())]
    assert [r["seq"] for r in results] == list(range(5))
    assert [r["t"] for r in results] == [0, 0.2, 0.4, 0.6, 0.8]
    assert all(r["answers"] for r in results)


@pytest.mark.parametrize(
    ("name", "count"),
    [
        ("photo.jpg", 1),
        ("camera.mjpg", 2),
        ("clip.mp4", 5),
        ("master.m3u8", 2),
        ("init.m3u8", 2),
    ],
)
@pytest.mark.asyncio
async def test_watch_remote(mock_server_url: str, name: str, count: int) -> None:
    async with Span(api_key="test", base_url=mock_server_url) as client:
        rows = [
            r
            async for r in client.watch(
                mock_server_url + "/source/" + name, questions=_default_questions()
            )
        ]
        assert [r["seq"] for r in rows] == list(range(count))


@pytest.mark.parametrize("model", ["mock:dropped", "mock:large-dropped"])
@pytest.mark.asyncio
async def test_watch_upload_skips_numbered_drop(mock_server_url: str, model: str) -> None:
    # Frame 2 comes back as {"type":"dropped","seq":2}: skip it and read on to `ended`.
    async with Span(api_key="test", base_url=mock_server_url) as client:
        rows = [
            r
            async for r in client.watch(
                mock_server_url + "/source/clip.mp4", model=model, questions=_default_questions()
            )
        ]
    assert [r["seq"] for r in rows] == [0, 1, 3, 4]
    assert [r["t"] for r in rows] == [0, 0.2, 0.6, 0.8]


@pytest.mark.parametrize("model", ["mock:truncated", "mock:error", "mock:large"])
@pytest.mark.asyncio
async def test_watch_job(mock_server_url: str, model: str) -> None:
    async with Span(api_key="test", base_url=mock_server_url) as client:
        rows = client.watch(
            mock_server_url + "/source/clip.mp4", model=model, questions=_default_questions()
        )
        assert [(await anext(rows))["seq"] for _ in range(5)] == list(range(5))
        if model == "mock:large":
            with pytest.raises(StopAsyncIteration):
                await anext(rows)
        else:
            with pytest.raises(SpanError):
                await anext(rows)


@pytest.mark.skipif(not os.getenv("RESPAN_RTSP_TEST"), reason="requires new media worker")
@pytest.mark.parametrize("codec", ["h264", "h265", "mjpeg"])
@pytest.mark.asyncio
async def test_watch_rtsp(mock_server_url: str, codec: str) -> None:
    async with httpx.AsyncClient() as http:
        url = (await http.get(mock_server_url + "/source/rtsp")).text.replace("h264", codec)
    async with Span(api_key="test", base_url=mock_server_url) as client:
        assert [r["seq"] async for r in client.watch(url, questions=_default_questions())] == [0, 1]


@pytest.mark.skipif(not os.getenv("RESPAN_RTSP_TEST"), reason="requires new media worker")
@pytest.mark.asyncio
async def test_watch_camera_disconnect(mock_server_url: str) -> None:
    async with httpx.AsyncClient() as http:
        url = (await http.get(mock_server_url + "/source/rtsp")).text + "-disconnect"
    async with Span(api_key="test", base_url=mock_server_url) as client:
        with pytest.raises(SpanError, match="camera disconnected"):
            async for _ in client.watch(url, questions=_default_questions()):
                pass


@pytest.mark.asyncio
async def test_watch_local(mock_server_url: str) -> None:
    path = os.getenv("RESPAN_WATCH_VIDEO")
    if not path:
        pytest.skip("needs test.mp4")
    async with Span(api_key="test", base_url=mock_server_url) as client:
        rows = client.watch(path, questions=_default_questions(), encode_locally=True)
        assert [r["t"] async for r in rows] == [0, 0.2, 0.4, 0.6, 0.8]


@pytest.mark.asyncio
async def test_relay_acks_first_drop_without_yielding_it(mock_server_url: str) -> None:
    async with Span(api_key="test", base_url=mock_server_url) as client, asyncio.timeout(5):
        rows = client.watch(
            mock_server_url + "/source/live.m3u8", questions=_default_questions(), model="mock:drop-first"
        )
        assert [(row.seq, row.t) async for row in rows] == [(1, 0.2)]


@pytest.mark.parametrize("model", ["mock:window", "mock:single"])
@pytest.mark.asyncio
async def test_watch_cumulative_input_acks(mock_server_url: str, model: str) -> None:
    async with Span(api_key="test", base_url=mock_server_url) as client, asyncio.timeout(3):
        rows = client.watch(
            mock_server_url + "/source/live.m3u8", questions=_default_questions(), model=model
        )
        assert [row["seq"] async for row in rows] == [0, 1]


@pytest.mark.asyncio
async def test_watch_rejects_invalid_window(mock_server_url: str) -> None:
    async with Span(api_key="test", base_url=mock_server_url) as client:
        rows = client.watch(
            mock_server_url + "/source/live.m3u8",
            questions=_default_questions(),
            model="mock:bad-window",
        )
        with pytest.raises(SpanError, match="invalid relay input window"):
            await anext(rows)


@pytest.mark.asyncio
async def test_watch_legacy_rejection(mock_server_url: str) -> None:
    async with Span(api_key="test", base_url=mock_server_url) as client:
        rows = client.watch(
            mock_server_url + "/source/live.m3u8",
            questions=_default_questions(),
            model="mock:legacy",
        )
        with pytest.raises(SpanError) as failure:
            await anext(rows)
        assert failure.value.code == "unsupported_encoding"


@pytest.mark.asyncio
async def test_watch_late_result(mock_server_url: str) -> None:
    async with Span(api_key="test", base_url=mock_server_url) as client:
        rows = client.watch(
            mock_server_url + "/source/stalled.ts",
            questions=_default_questions(),
            model="mock:delayed",
        )
        async with asyncio.timeout(3):
            assert (await anext(rows))["seq"] == 0
            await rows.aclose()


@pytest.mark.asyncio
async def test_watch_pixels(mock_server_url: str) -> None:
    import numpy as np
    from PIL import Image

    async with Span(api_key="test", base_url=mock_server_url) as client:
        frames = [Image.new("RGB", (32, 32)), np.zeros((32, 32, 3), dtype=np.uint8)]
        assert [r["seq"] async for r in client.watch(frames, questions=_default_questions())] == [
            0,
            1,
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sparse-watch", "silent-watch"])
@pytest.mark.parametrize("local", [False, True])
async def test_watch_independent_delivery(mock_server_url: str, mode: str, local: bool) -> None:
    async def video() -> AsyncGenerator[bytes]:
        for _ in range(3):
            yield synthetic_vp9_keyframe(640, 480)

    images = [b"\xff\xd8\xff\xe0\x00\x04OW\xff\xd9"] * 3
    async with Span(api_key="test", base_url=mock_server_url) as client:
        with patch("respan.span03._watch.Vp9Source.frames", return_value=video()):
            async with asyncio.timeout(5):
                started = asyncio.get_running_loop().time()
                rows = client.watch("clip.mp4" if local else images, mode, encode_locally=local)
                assert [row.seq async for row in rows] == ([0] if mode == "sparse-watch" else [])
                if local:
                    assert asyncio.get_running_loop().time() - started >= 0.38


@pytest.mark.asyncio
async def test_watch_input_failure_before_first_result(mock_server_url: str) -> None:
    async def camera() -> AsyncGenerator[bytes]:
        yield b"\xff\xd8\xff\xe0\x00\x04OW\xff\xd9"
        raise RuntimeError("camera read failed")

    async with Span(api_key="test", base_url=mock_server_url) as client:
        async with asyncio.timeout(5):
            with pytest.raises(RuntimeError, match="camera read failed"):
                await anext(client.watch(camera(), "silent-watch"))


def test_sync_watch_sparse_results(mock_server_url: str) -> None:
    images = [b"\xff\xd8\xff\xe0\x00\x04OW\xff\xd9"] * 3
    with Span(api_key="test", base_url=mock_server_url) as client:
        assert [row.seq for row in client.watch(images, "sparse-watch")] == [0]


@pytest.mark.asyncio
async def test_watch_break(mock_server_url: str) -> None:
    closed = False

    async def camera() -> AsyncGenerator[bytes]:
        nonlocal closed
        try:
            yield b"\xff\xd8\xff\xe0\x00\x04OW\xff\xd9"
            await asyncio.Event().wait()
        finally:
            closed = True

    async with Span(api_key="test", base_url=mock_server_url) as client:
        results = client.watch(camera(), questions=_default_questions())
        async for result in results:
            assert result["seq"] == 0
            break
    assert closed


@pytest.mark.parametrize("cancel_reader", [False, True])
@pytest.mark.asyncio
async def test_watch_shutdown_during_camera_read(mock_server_url: str, cancel_reader: bool) -> None:
    reading = asyncio.Event()
    stopped = asyncio.Event()

    async def camera() -> AsyncGenerator[bytes]:
        try:
            reading.set()
            await asyncio.Event().wait()
            yield b""
        finally:
            stopped.set()

    async with Span(api_key="test", base_url=mock_server_url) as client:
        results = client.watch(camera(), questions=_default_questions())
        read = asyncio.ensure_future(anext(results))
        await asyncio.wait_for(reading.wait(), 2)
        if cancel_reader:
            read.cancel()
            with pytest.raises(asyncio.CancelledError):
                await read
    assert stopped.is_set()
    if not cancel_reader:
        with pytest.raises(StopAsyncIteration):
            await read


@pytest.mark.asyncio
async def test_mock_scenario_normal(mock_server_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario: normal — validates VP9 framing, monotonic seqs, results, and clean close."""
    await _reset(mock_server_url)
    kf = synthetic_vp9_keyframe(640, 480)
    delta = synthetic_vp9_delta()

    monkeypatch.setenv("RESPAN_GATEWAY_URL", mock_server_url)
    async with Span(api_key="test-key") as client:
        stream = await client.connect(
            questions=_default_questions(),
            metadata={"scenario": "normal"},
        )
        assert stream.state == "open"
        assert stream.error is None

        assert await stream.send_vp9(kf) == 0
        assert await stream.send_vp9(delta) == 1
        assert await stream.send_vp9(delta) == 2
        assert await stream.send_vp9(delta) == 3

        seqs: list[int] = []
        for _ in range(4):
            res = await stream.receive(wait_s=3.0)
            assert res is not None
            seqs.append(res["seq"])
            assert res["answers"][1]["value"]["count"] == len(seqs)
        assert seqs == [0, 1, 2, 3]
        assert stream.values == {}
        assert len(stream.timeline) == 0

        await stream.close()
        assert stream.state == "closed"
        assert stream.error is None
        assert await stream.receive_event(wait_s=1) is None
        assert stream.client_ack == 4
        assert stream.server_ack == 3
        assert stream._log.replay.total_bytes == 0
        assert len(stream._log.replay) == 0
        assert await stream.receive(wait_s=1.0) is None

        info = await _inspect(mock_server_url, stream.stream_id)
        assert info["deleted"] is True
        assert info["vp9_errors"] == []
        assert info["out_of_order_seqs"] == []
        assert info["received_seqs"] == [0, 1, 2, 3]
        assert info["client_ack"] == 4


@pytest.mark.parametrize("expires", [False, True])
@pytest.mark.asyncio
async def test_replay_socket_timeout_respects_hold(
    mock_server_url: str, monkeypatch: pytest.MonkeyPatch, expires: bool
) -> None:
    await _reset(mock_server_url)
    attempts = 0

    async def connect(url: str) -> WebSocketConnection:
        nonlocal attempts
        attempts += 1
        ws = await default_ws_connect(url)
        if attempts == 2:

            async def timeout(payload: bytes) -> None:
                if expires:
                    await asyncio.Event().wait()
                raise TimeoutError("socket write timed out before the hold deadline")

            monkeypatch.setattr(ws, "send_bytes", timeout)
        return ws

    async with (
        Span(api_key="test-key", base_url=mock_server_url, ws_connect=connect) as client,
        await client.connect(
            questions=_default_questions(),
            metadata={"scenario": "drop_1011_once", "hold_seconds": 1 if expires else 5},
        ) as stream,
    ):
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        await stream.send_vp9(synthetic_vp9_delta())
        if expires:
            first = await stream.receive(wait_s=3)
            assert first is not None
            assert first["seq"] == 0
            with pytest.raises(SpanError, match="hold_seconds") as failure:
                await stream.receive(wait_s=3)
            assert failure.value.code == "transport"
            assert attempts == 2
            return
        for seq in range(2):
            result = await stream.receive(wait_s=5)
            assert result is not None
            assert result["seq"] == seq
        assert attempts == 3


@pytest.mark.asyncio
async def test_malformed_create(mock_server_url: str) -> None:
    await _reset(mock_server_url)
    async with Span(api_key="test-key", base_url=mock_server_url) as client:
        with pytest.raises(SpanError) as error:
            await client.create_stream(
                questions=_default_questions(), metadata={"scenario": "malformed_create"}
            )
        assert error.value.code == "transport"
        info = await _inspect(mock_server_url, "str_malformed")
        assert info["delete_attempts"] == 1


@pytest.mark.asyncio
async def test_ack_batch_does_not_wait_for_timer(mock_server_url: str) -> None:
    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(questions=_default_questions(), ack_interval_s=60) as stream,
    ):
        keyframe = synthetic_vp9_keyframe(640, 480)
        for seq in range(32):
            await stream.send_vp9(keyframe)
            result = await stream.receive(wait_s=3)
            assert result is not None
            assert result["seq"] == seq
        for _ in range(30):
            if (await _inspect(mock_server_url, stream.stream_id))["client_ack"] == 32:
                break
            await asyncio.sleep(0.01)
        else:
            pytest.fail("no ACK for the first 32 results")


@pytest.mark.asyncio
async def test_closing_pending_results_does_not_consume_next_frame(mock_server_url: str) -> None:
    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(questions=_default_questions()) as stream,
    ):
        results = stream.results()
        pending = asyncio.create_task(results.__anext__())
        await asyncio.sleep(0)
        await results.aclose()
        with pytest.raises(StopAsyncIteration):
            await pending
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        result = await stream.receive(wait_s=3)
        assert result is not None
        assert result["seq"] == 0


@pytest.mark.asyncio
async def test_received_results_do_not_replace_a_missing_replay_keyframe(
    mock_server_url: str,
) -> None:
    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=_default_questions(),
            metadata={"scenario": "result_only_resume"},
            max_buffer_frames=1,
        ) as stream,
    ):
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        await stream.send_vp9(synthetic_vp9_delta())
        for seq in range(2):
            result = await stream.receive(wait_s=3)
            assert result is not None
            assert result["seq"] == seq
        with pytest.raises(SpanError, match="replay history"):
            await stream.receive(wait_s=3)


@pytest.mark.asyncio
async def test_evicted_unconfirmed_frame_fails_reattach(mock_server_url: str) -> None:
    await _reset(mock_server_url)
    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=_default_questions(),
            metadata={"scenario": "drop_1011_once"},
            max_buffer_frames=1,
        ) as stream,
    ):
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        first = await stream.receive(wait_s=3)
        assert first is not None
        await stream.send_vp9(synthetic_vp9_delta())
        with pytest.raises(SpanError, match="replay history") as error:
            await stream.receive(wait_s=2)
        assert error.value.code == "transport"
        assert stream.state == "failed"


@pytest.mark.asyncio
async def test_pending_frames_do_not_evict_replay(mock_server_url: str) -> None:
    await _reset(mock_server_url)
    kf = synthetic_vp9_keyframe(640, 480)
    reconnecting = asyncio.Event()
    resume = asyncio.Event()

    async def connect(url: str) -> WebSocketConnection:
        if "ack=1" in url:
            reconnecting.set()
            await resume.wait()
        return await default_ws_connect(url)

    async with (
        Span(api_key="test-key", base_url=mock_server_url, ws_connect=connect) as client,
        await client.connect(
            questions=_default_questions(),
            metadata={"scenario": "drop_1011_once", "hold_seconds": 5},
            max_buffer_frames=2,
        ) as stream,
    ):
        for seq in range(2):
            assert await stream.send_vp9(kf, t_ms=seq) == seq
        await asyncio.wait_for(reconnecting.wait(), 3)
        for seq in range(2, 5):
            assert await stream.send_vp9(kf, t_ms=seq) == seq
        resume.set()
        for seq in range(5):
            result = await stream.receive(wait_s=3)
            assert result is not None
            assert result["seq"] == seq
        info = await _inspect(mock_server_url, stream.stream_id)
        assert info["received_seqs"] == [0, 1, 0, 1, 2, 3, 4]


@pytest.mark.asyncio
async def test_image_drop_once(mock_server_url: str) -> None:
    async with (
        Span(api_key="test", base_url=mock_server_url) as client,
        await client.connect(
            questions=_default_questions(), res=854, metadata={"scenario": "image_drop_once"}
        ) as stream,
    ):
        for seq in range(2):
            assert await stream.send_image(bytes([255, 216, seq, 255, 217])) == seq
            result = await stream.receive(wait_s=3)
            assert result is not None
            assert result["seq"] == seq
    info = await _inspect(mock_server_url, stream.stream_id)
    assert info["deleted"]
    assert info["attach_count"] == 2
    assert info["received_seqs"] == [0, 1]


@pytest.mark.asyncio
async def test_image_lost_in_transit(mock_server_url: str) -> None:
    """Images written after the gateway's last one are resent from the oldest unanswered."""
    async with (
        Span(api_key="test", base_url=mock_server_url) as client,
        await client.connect(
            questions=_default_questions(), metadata={"scenario": "image_lost_in_transit"}
        ) as stream,
    ):
        assert await stream.send_image(bytes([255, 216, 0, 255, 217])) == 0
        first = await stream.receive(wait_s=3)
        assert first is not None
        assert first["client_seq"] == 0
        for index in range(1, 4):
            assert await stream.send_image(bytes([255, 216, index, 255, 217])) == index
        results = [await stream.receive(wait_s=3) for _ in range(3)]
        assert [r["client_seq"] for r in results if r is not None] == [1, 2, 3]
    info = await _inspect(mock_server_url, stream.stream_id)
    assert info["attach_count"] == 2
    assert info["received_seqs"] == [0, 1, 2, 3]


@pytest.mark.asyncio
async def test_mock_scenario_drop_1011_once(mock_server_url: str) -> None:
    """Scenario: drop_1011_once — reconnects with keyframe replay, zero duplicates."""
    await _reset(mock_server_url)
    kf = synthetic_vp9_keyframe(640, 480)
    delta = synthetic_vp9_delta()

    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=_default_questions(),
            metadata={"scenario": "drop_1011_once", "hold_seconds": 5},
        ) as stream,
    ):
        assert await stream.send_vp9(kf) == 0
        r0 = await stream.receive(wait_s=3.0)
        assert r0 is not None
        assert r0["seq"] == 0

        # Frame 1 triggers 1011 drop on first attach; client replays [0, 1] on reattach.
        assert await stream.send_vp9(delta) == 1
        r1 = await stream.receive(wait_s=5.0)
        assert r1 is not None
        assert r1["seq"] == 1

        assert await stream.send_vp9(delta) == 2
        r2 = await stream.receive(wait_s=3.0)
        assert r2 is not None
        assert r2["seq"] == 2

        info = await _inspect(mock_server_url, stream.stream_id)
        assert info["attach_count"] == 2
        assert info["vp9_errors"] == []
        assert info["out_of_order_seqs"] == []
        assert info["post_reconnect_duplicate_seqs"] == []


@pytest.mark.asyncio
async def test_mock_scenario_replay_duplicate_result_p4(mock_server_url: str) -> None:
    """Scenario: replay_duplicate_result — drops duplicate seq=0 before delivery & filters."""
    await _reset(mock_server_url)
    kf = synthetic_vp9_keyframe(640, 480)
    delta = synthetic_vp9_delta()

    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=[{"id": "door", "text": "is the door open?", "type": "yes_no"}],
            filters={"door": {"debounce": 0.2}},
            metadata={"scenario": "replay_duplicate_result", "hold_seconds": 5},
        ) as stream,
    ):
        assert await stream.send_vp9(kf, t_ms=0) == 0
        r0 = await stream.receive(wait_s=3.0)
        assert r0 is not None
        assert r0["seq"] == 0

        # Frame 1 drops WS; on reattach server intentionally re-sends result seq=0 then seq=1.
        assert await stream.send_vp9(delta, t_ms=200) == 1
        r1 = await stream.receive(wait_s=5.0)
        assert r1 is not None
        # duplicate seq=0 MUST have been dropped!
        assert r1["seq"] == 1

        assert await stream.send_vp9(delta, t_ms=400) == 2
        r2 = await stream.receive(wait_s=3.0)
        assert r2 is not None
        assert r2["seq"] == 2

        # Timeline observations must have strictly increasing timestamps (no backward t=0.0).
        obs_times = [o.t for o in stream.timeline._observations]
        assert obs_times == sorted(obs_times)
        assert obs_times.count(0.0) == 1


@pytest.mark.asyncio
async def test_replay_error_releases_chained_frames(
    mock_server_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = 0

    async def connect(url: str) -> WebSocketConnection:
        nonlocal attempts
        attempts += 1
        ws = await default_ws_connect(url)
        if attempts == 2:
            recv = ws.recv
            failed = asyncio.Event()

            async def write(data: bytes) -> None:
                failed.set()
                raise OSError("write failed")

            async def read() -> str | bytes:
                if not failed.is_set():
                    return await recv()
                failed.clear()
                return '{"type":"ended"}'

            monkeypatch.setattr(ws, "send_bytes", write)
            monkeypatch.setattr(ws, "recv", read)
        return ws

    async with (
        Span(api_key="test-key", base_url=mock_server_url, ws_connect=connect) as client,
        await client.connect(
            questions=_default_questions(), metadata={"scenario": "drop_1011_once"}
        ) as stream,
    ):
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        await stream.send_vp9(synthetic_vp9_delta())
        await asyncio.wait_for(asyncio.shield(stream._worker), 3)
        error = stream.error
        assert error is not None
        cause = error.__context__
        assert isinstance(cause, OSError)
        frames = [frame for frame, _ in traceback.walk_tb(cause.__traceback__)]
        assert any(frame.f_code.co_name == "_replay" for frame in frames)
        assert all("frames" not in frame.f_locals for frame in frames)


@pytest.mark.asyncio
async def test_internal_error_preserves_cause(
    mock_server_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SpanError) as invalid:
        parse_vp9_header(b"")
    child = invalid.value
    with pytest.raises(KeyError) as invalid_answer:
        AskVerifier(_default_questions()[0]).accept({})

    async def fail(*args: Any) -> None:
        raise ExceptionGroup("verification", [child, invalid_answer.value])

    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(questions=_default_questions()) as stream,
    ):
        monkeypatch.setattr(stream._engine, "process_verified", fail)
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        with pytest.raises(SpanError) as caught:
            await stream.receive(wait_s=3)
        group = caught.value.__cause__
        assert isinstance(group, ExceptionGroup)
        assert group.exceptions[0] is child
        for error, name, local in (
            (child, "parse_vp9_header", "data"),
            (invalid_answer.value, "_default_accept", "answer"),
        ):
            target = next(
                frame
                for frame, _ in traceback.walk_tb(error.__traceback__)
                if frame.f_code.co_name == name
            )
            assert local not in target.f_locals


def test_failure_does_not_close_suspended_application_frame() -> None:
    stopped = []

    async def verifier() -> None:
        try:
            try:
                raise RuntimeError("verification")
            except RuntimeError as exc:
                error.__cause__ = ExceptionGroup("verification", [exc])
            await asyncio.sleep(0)
        finally:
            stopped.append(True)

    error = SpanError("failed", code="transport")
    task = verifier()
    try:
        task.send(None)
        TerminalFailure(error)
        assert not stopped
    finally:
        task.close()


@pytest.mark.asyncio
async def test_terminal_failure_keeps_one_worker_trace(mock_server_url: str) -> None:
    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=_default_questions(), metadata={"scenario": "bad_answer"}
        ) as stream,
    ):
        frame = synthetic_vp9_keyframe(640, 480)
        await stream.send_vp9(frame)
        await asyncio.wait_for(asyncio.shield(stream._worker), 3)
        error = stream.error
        assert error is not None
        worker_trace = traceback.extract_tb(error.__traceback__)
        assert any(entry.name == "_pump" for entry in worker_trace)
        for tb_frame, _ in traceback.walk_tb(error.__traceback__):
            if tb_frame.f_code.co_name == "_pump":
                assert "payload" not in tb_frame.f_locals
            if tb_frame.f_code.co_name == "run":
                assert {"stream", "self", "ws", "new_ws"}.isdisjoint(tb_frame.f_locals)

        original_context = error.__context__
        try:
            raise LookupError("unrelated caller exception")
        except LookupError:
            with pytest.raises(SpanError):
                await stream.receive()
        assert error.__context__ is original_context

        for _ in range(3):
            for operation in (stream.receive, stream.receive_event, lambda: stream.send_vp9(frame)):
                with pytest.raises(SpanError) as caught:
                    await operation()
                assert caught.value is error
                names = [entry.name for entry in traceback.extract_tb(error.__traceback__)]
                assert names.count("test_terminal_failure_keeps_one_worker_trace") == 1
                assert names.count("_pump") == 1


@pytest.mark.asyncio
async def test_mock_scenario_ack_then_drop_loop_p3(mock_server_url: str) -> None:
    """Scenario: ack_then_drop_loop — hold deadline does NOT reset on reattach ack."""
    await _reset(mock_server_url)
    start = time.monotonic()

    async with Span(api_key="test-key", base_url=mock_server_url) as client:
        stream = await client.connect(
            questions=_default_questions(),
            metadata={"scenario": "ack_then_drop_loop", "hold_seconds": 1},
        )
        try:
            with pytest.raises(SpanError) as exc_info:
                await stream.receive(wait_s=5.0)
            assert exc_info.value.code == "transport"
            assert stream.state == "failed"
            assert stream.error is exc_info.value

            # error is preserved on subsequent receive() calls.
            with pytest.raises(SpanError) as exc_info2:
                await stream.receive(wait_s=1.0)
            assert exc_info2.value is stream.error

            # sending fails immediately once failed.
            with pytest.raises(SpanError):
                await stream.send_vp9(synthetic_vp9_keyframe(320, 240))
        finally:
            await stream.close()

    elapsed = time.monotonic() - start
    assert 0.8 <= elapsed < 3.0, f"ack_then_drop_loop should expire near 1s, took {elapsed:.2f}s"
    info = await _inspect(mock_server_url, stream.stream_id)
    assert 2 <= info["attach_count"] <= 3


@pytest.mark.asyncio
async def test_mock_scenario_fatal_on_connect_4001_p5(mock_server_url: str) -> None:
    """Scenario: fatal_on_connect_4001 — connect() fails on 4001 and DELETEs the stream."""
    await _reset(mock_server_url)
    seen_ids: list[str] = []

    async def tracking_ws_connect(url: str) -> WebSocketConnection:
        # Extract stream_id from /v1/streams/<id>/ws
        seen_ids.append(url.split("/v1/streams/")[1].split("/ws")[0])
        return await default_ws_connect(url)

    async with Span(
        api_key="test-key", base_url=mock_server_url, ws_connect=tracking_ws_connect
    ) as client:
        with pytest.raises(SpanError) as exc_info:
            await client.connect(
                questions=_default_questions(),
                metadata={"scenario": "fatal_on_connect_4001"},
            )
        assert exc_info.value.code == "unauthorized"

    assert len(seen_ids) == 1
    info = await _inspect(mock_server_url, seen_ids[0])
    assert info["deleted"] is True


@pytest.mark.asyncio
async def test_mock_scenario_clean_close_1000_p1(mock_server_url: str) -> None:
    """Scenario: clean_close_1000 — transitions to closed and rejects sends."""
    await _reset(mock_server_url)
    kf = synthetic_vp9_keyframe(640, 480)
    delta = synthetic_vp9_delta()

    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=_default_questions(),
            metadata={"scenario": "clean_close_1000"},
        ) as stream,
    ):
        with pytest.raises(TimeoutError):
            await stream.receive(wait_s=0)
        with pytest.raises(TimeoutError):
            await stream.receive_event(wait_s=0.002)
        assert await stream.send_vp9(kf) == 0
        assert await stream.send_vp9(delta) == 1

        r0 = await stream.receive(wait_s=3.0)
        r1 = await stream.receive(wait_s=3.0)
        assert r0 is not None
        assert r0["seq"] == 0
        assert r1 is not None
        assert r1["seq"] == 1

        # Next receive sees clean end (None), state == "closed", error is None.
        assert await stream.receive(wait_s=3.0) is None
        assert stream.state == "closed"
        assert stream.error is None

        # subsequent send_vp9 / send_image MUST fail immediately.
        with pytest.raises(SpanError) as exc_info:
            await stream.send_vp9(delta)
        assert exc_info.value.code == "closed"

        with pytest.raises(SpanError) as exc_info2:
            await stream.send_image(b"\xff\xd8\xff\xd9")
        assert exc_info2.value.code == "closed"


@pytest.mark.asyncio
async def test_mock_scenario_bad_answer_p2(mock_server_url: str) -> None:
    """Scenario: bad_answer — malformed answer values fail stream with protocol_error."""
    await _reset(mock_server_url)
    kf = synthetic_vp9_keyframe(640, 480)

    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=_default_questions(),
            metadata={"scenario": "bad_answer"},
        ) as stream,
    ):
        assert await stream.send_vp9(kf) == 0
        with pytest.raises(SpanError) as exc_info:
            await stream.receive(wait_s=3.0)
        assert exc_info.value.code == "protocol_error"
        assert stream.state == "failed"
        assert stream.client_ack == 0
        assert stream.error is exc_info.value
        # sending fails immediately once failed.
        with pytest.raises(SpanError):
            await stream.send_vp9(synthetic_vp9_delta())


@pytest.mark.parametrize(
    "scenario",
    [
        "malformed_message",
        "wrong_answer_kind",
        "ambiguous_answer",
        "server_error",
        "missing_payload",
        "missing_confidence",
    ],
)
@pytest.mark.asyncio
async def test_terminal_protocol_error(mock_server_url: str, scenario: str) -> None:
    await _reset(mock_server_url)
    kf = synthetic_vp9_keyframe(640, 480)

    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=[
                {"id": "entry", "text": "someone enters", "type": "moment"},
                {"id": "door", "text": "is the door open?", "type": "yes_no"},
            ],
            metadata={"scenario": scenario},
        ) as stream,
    ):
        assert await stream.send_vp9(kf) == 0
        with pytest.raises(SpanError) as exc_info:
            await stream.receive(wait_s=3.0)
        assert exc_info.value.code == "protocol_error"
        assert stream.state == "failed"
        assert stream.client_ack == 0
        assert stream.error is exc_info.value
        with pytest.raises(SpanError) as event_error:
            await stream.receive_event(wait_s=1)
        assert event_error.value is stream.error


@pytest.mark.asyncio
async def test_mock_scenario_cold_start_429_p9(mock_server_url: str) -> None:
    """Scenario: cold_start_429 — retries HTTP 429 on POST /v1/streams and succeeds."""
    await _reset(mock_server_url)
    kf = synthetic_vp9_keyframe(640, 480)

    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=_default_questions(),
            metadata={"scenario": "cold_start_429", "cold_start_key": "py_test_429"},
        ) as stream,
    ):
        assert stream.state == "open"
        assert await stream.send_vp9(kf) == 0
        r0 = await stream.receive(wait_s=3.0)
        assert r0 is not None
        assert r0["seq"] == 0


@pytest.mark.asyncio
async def test_mock_scenario_permanent_4001_on_reconnect_p16(mock_server_url: str) -> None:
    """Scenario: permanent_4001_on_reconnect — fails fast on 4001 during reconnect."""
    await _reset(mock_server_url)
    kf = synthetic_vp9_keyframe(640, 480)
    start = time.monotonic()

    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=_default_questions(),
            metadata={"scenario": "permanent_4001_on_reconnect", "hold_seconds": 60},
        ) as stream,
    ):
        assert await stream.send_vp9(kf) == 0
        with pytest.raises(SpanError) as exc_info:
            await stream.receive(wait_s=5.0)
        assert exc_info.value.code == "unauthorized"
        assert stream.state == "failed"
        assert stream.error is exc_info.value

        with pytest.raises(SpanError):
            await stream.send_vp9(synthetic_vp9_delta())

    elapsed = time.monotonic() - start
    assert elapsed < 3.0, f"permanent 4001 should fail fast, took {elapsed:.2f}s"


@pytest.mark.asyncio
async def test_send_vp9_never_drops_encoded_frames_with_max_fps_p6(mock_server_url: str) -> None:
    """set_max_fps makes should_send() advisory; send_vp9() never drops encoded VP9 frames."""
    await _reset(mock_server_url)
    kf = synthetic_vp9_keyframe(640, 480)
    delta = synthetic_vp9_delta()

    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=_default_questions(),
            max_fps=0.5,  # 2 seconds between paced frames
            metadata={"scenario": "normal"},
        ) as stream,
    ):
        assert stream.should_send() is True
        assert await stream.send_vp9(kf) == 0
        # Advisory should_send() reports False immediately after send...
        assert stream.should_send() is False
        # ...but send_vp9() MUST NOT drop already-encoded delta frames!
        assert await stream.send_vp9(delta) == 1
        assert await stream.send_vp9(delta) == 2

        seqs = []
        for _ in range(3):
            r = await stream.receive(wait_s=3.0)
            assert r is not None
            seqs.append(r["seq"])
        assert seqs == [0, 1, 2]


@pytest.mark.asyncio
async def test_reattach_503_and_429_are_retried_py1(mock_server_url: str) -> None:
    """HTTP 503 and 429 on reattach upgrade are retried, not fatal."""
    await _reset(mock_server_url)
    kf = synthetic_vp9_keyframe(640, 480)
    delta = synthetic_vp9_delta()

    connect_calls = 0

    async def flaky_ws_connect(url: str) -> WebSocketConnection:
        nonlocal connect_calls
        connect_calls += 1
        if connect_calls == 2:
            raise handshake_error(503, {})
        if connect_calls == 3:
            raise handshake_error(429, {})
        return await default_ws_connect(url)

    async with (
        Span(
            api_key="test-key",
            base_url=mock_server_url,
            ws_connect=flaky_ws_connect,
        ) as client,
        await client.connect(
            questions=_default_questions(),
            metadata={"scenario": "drop_1011_once", "hold_seconds": 5},
        ) as stream,
    ):
        assert await stream.send_vp9(kf) == 0
        r0 = await stream.receive(wait_s=3.0)
        assert r0 is not None
        assert r0["seq"] == 0

        # Frame 1 triggers 1011 drop -> reattach attempt #2 gets 4503, #3 gets 4029, #4 succeeds!
        assert await stream.send_vp9(delta) == 1
        r1 = await stream.receive(wait_s=5.0)
        assert r1 is not None
        assert r1["seq"] == 1
        assert connect_calls == 4


@pytest.mark.asyncio
async def test_close_after_client_aclose_still_deletes_stream_py2(mock_server_url: str) -> None:
    """Calling stream.close() after client.aclose() still sends DELETE /v1/streams/{id}."""
    await _reset(mock_server_url)
    client = Span(api_key="test-key", base_url=mock_server_url)
    stream = await client.connect(
        questions=_default_questions(),
        metadata={"scenario": "normal"},
    )
    stream_id = stream.stream_id
    # Close the parent client FIRST.
    await client.aclose()
    # Now close the stream — DELETE must still reach the server via fallback HTTP client!
    await stream.close()

    info = await _inspect(mock_server_url, stream_id)
    assert info["deleted"] is True


@pytest.mark.asyncio
async def test_ws_connect_timeout_enforced_p12(mock_server_url: str) -> None:
    """Stalled WS connect times out promptly and DELETEs the created stream."""
    await _reset(mock_server_url)
    seen_ids: list[str] = []

    async def hanging_ws_connect(url: str) -> WebSocketConnection:
        seen_ids.append(url.split("/v1/streams/")[1].split("/ws")[0])
        await asyncio.sleep(30.0)
        raise AssertionError("unreachable")

    start = time.monotonic()
    async with Span(
        api_key="test-key",
        base_url=mock_server_url,
        ws_connect=hanging_ws_connect,
        ws_connect_timeout_s=0.25,
    ) as client:
        with pytest.raises(SpanError) as exc_info:
            await client.connect(
                questions=_default_questions(),
                metadata={"scenario": "normal"},
            )
        assert exc_info.value.code == "transport"

    elapsed = time.monotonic() - start
    assert elapsed < 2.0, f"connect timeout should fire near 0.25s, took {elapsed:.2f}s"
    assert len(seen_ids) == 1
    info = await _inspect(mock_server_url, seen_ids[0])
    assert info["deleted"] is True


@pytest.mark.asyncio
async def test_bounded_queues_preserve_terminal_state_ended_p8(mock_server_url: str) -> None:
    """Result and event queues are bounded at 1024 and never drop final StateEnded events."""
    await _reset(mock_server_url)
    kf = synthetic_vp9_keyframe(640, 480)
    delta = synthetic_vp9_delta()

    async with Span(api_key="test-key", base_url=mock_server_url) as client:
        stream = await client.connect(
            questions=[{"id": "door", "text": "is the door open?", "type": "yes_no"}],
            filters={"door": {"debounce": 0.0}},
            metadata={"scenario": "normal"},
        )
        assert stream._result_queue.maxsize == MAX_RESULT_QUEUE
        assert stream._event_queue.maxsize == MAX_EVENT_QUEUE

        # Open a state ("door" -> True on seq=1).
        await stream.send_vp9(kf)
        await stream.send_vp9(delta)
        r0 = await stream.receive(wait_s=3.0)
        r1 = await stream.receive(wait_s=3.0)
        assert r0 is not None
        assert r1 is not None

        # Artificially fill the event queue to capacity before closing.
        for i in range(MAX_EVENT_QUEUE + 10):
            stream._event_queue.push(
                StateEnded(
                    t=0.0,
                    name="dummy",
                    source="test",
                    id=f"dummy-{i}",
                    value=True,
                    start_t=0.0,
                    peak_conf=1.0,
                    reason="changed",
                )
            )
        stream._event_queue.push(SignalEvent(t=0, name="noise", source="test"))
        assert stream._event_queue.qsize() == MAX_EVENT_QUEUE

        await stream.close()
        drained = [ev async for ev in stream.events()]
        assert len(drained) == MAX_EVENT_QUEUE + 1
        assert isinstance(drained[0], StateEnded)
        assert drained[0].id == "dummy-10"
        assert all(isinstance(event, StateEnded) for event in drained)
        assert drained[-1].name == "door"
        assert any(
            isinstance(ev, StateEnded) and ev.name == "door" and ev.reason == "stream_ended"
            for ev in drained
        )


@pytest.mark.asyncio
async def test_cancelled_verifier_during_close(mock_server_url: str) -> None:
    started = asyncio.Event()
    verdict: asyncio.Future[Verification] = asyncio.get_running_loop().create_future()

    async def verify(event: SignalEvent, context: VerifierContext) -> Verification:
        started.set()
        return await verdict

    async with Span(api_key="test-key", base_url=mock_server_url) as client:
        stream = await client.connect(
            questions=[{"id": "door", "type": "yes_no", "text": "Open?"}],
            filters={"door": {"debounce": 0}},
        )
        stream.signal("door").verify(verify, require=True)
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        await stream.send_vp9(synthetic_vp9_delta())
        assert await stream.receive(wait_s=2) is not None
        await asyncio.wait_for(started.wait(), 2)
        closing = asyncio.create_task(stream.close())
        await asyncio.wait_for(stream._close_event.wait(), 2)
        verdict.cancel()
        await asyncio.wait_for(closing, 2)
        assert (await _inspect(mock_server_url, stream.stream_id))["delete_attempts"] == 1
        with pytest.raises(SpanError) as error:
            await stream.receive(wait_s=1)
        assert error.value.code == "verification_error"


@pytest.mark.asyncio
async def test_required_verification_before_delivery(mock_server_url: str) -> None:
    seen: list[str] = []

    async def reject(event: SignalEvent, context: VerifierContext) -> Verification:
        await asyncio.sleep(0.01)
        seen.append(event.name)
        return Verification(passed=False, source="review")

    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=[{"id": "door", "type": "yes_no", "text": "Open?"}],
            filters={"door": {"debounce": 0}},
        ) as stream,
    ):
        stream.signal("door").verify(reject, require=True)
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        await stream.send_vp9(synthetic_vp9_delta())
        for seq in range(2):
            result = await stream.receive(wait_s=2)
            assert result is not None
            assert result["seq"] == seq
        assert seen == ["door"]
    assert await stream.receive_event(wait_s=0.1) is None
    assert not stream.timeline.events()


@pytest.mark.parametrize("image", [True, False])
@pytest.mark.asyncio
async def test_cancelled_blocked_send_preserves_sequence(
    mock_server_url: str, image: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=[{"id": "door", "text": "Open?", "type": "yes_no"}]
        ) as stream,
    ):
        # Force backpressure without depending on OS socket buffers.
        frame = synthetic_vp9_keyframe(640, 480)
        with monkeypatch.context() as m:
            m.setattr(stream._cmd_queue, "full", lambda: True)
            task = asyncio.create_task(
                stream.send_image(b"jpeg") if image else stream.send_vp9(frame)
            )
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not stream._log._timestamps
        assert stream._log._next_image_seq == 0
        assert await stream.send_vp9(frame) == 0


@pytest.mark.parametrize("payload", [{}, {"id": "s"}, {"id": "s", "ws_url": None, "token": "t"}])
@pytest.mark.asyncio
async def test_incomplete_create_response(payload: dict[str, Any]) -> None:
    deleted: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            deleted.append(request.url.path)
            return httpx.Response(503)
        return httpx.Response(201, json=payload)

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http,
        Span(api_key="test", base_url="https://example.test", http_client=http) as client,
    ):
        for create in (client.connect, client.create_stream):
            with pytest.raises(SpanError) as err:
                await create(questions=[{"id": "door", "text": "Open?", "type": "yes_no"}])
            # An explicitly invalid ws_url keeps the existing configuration error.
            expected = "invalid_config" if "ws_url" in payload else "transport"
            assert err.value.code == expected
    assert deleted == (["/v1/streams/s"] * 2 if "id" in payload else [])


@pytest.mark.parametrize("stream_id", ["bad_null", "bad_array", "bad_string", "bad_json"])
@pytest.mark.asyncio
async def test_non_object_status_is_rejected(mock_server_url: str, stream_id: str) -> None:
    async with Span(api_key="test", base_url=mock_server_url) as client:
        with pytest.raises(SpanError) as error:
            await client.get_stream(stream_id)
        assert error.value.code == "transport"
        assert "marker-" not in str(error.value)
        assert error.value.__context__ is None


@pytest.mark.parametrize(("scenario", "status"), [("redirect_delete", 307), ("redirect_get", 303)])
@pytest.mark.asyncio
async def test_redirect_does_not_confirm_deletion(
    mock_server_url: str, scenario: str, status: int
) -> None:
    async with httpx.AsyncClient(follow_redirects=True) as injected:
        for transport in (None, injected):
            async with Span(
                api_key="test", base_url=mock_server_url, http_client=transport
            ) as client:
                created = await client.create_stream(
                    questions=_default_questions(), metadata={"scenario": scenario}
                )
                with pytest.raises(SpanError) as error:
                    await client.delete_stream(created["id"])
                assert error.value.status == status
                assert (await _inspect(mock_server_url, created["id"]))["delete_attempts"] == 1
        assert injected.follow_redirects


@pytest.mark.asyncio
async def test_delete_ignores_stalled_success_body(mock_server_url: str) -> None:
    async with Span(api_key="test", base_url=mock_server_url) as client:
        created = await client.create_stream(
            questions=_default_questions(), metadata={"scenario": "stall_delete_body"}
        )
        await asyncio.wait_for(client.delete_stream(created["id"]), timeout=2)
        async with httpx.AsyncClient() as http:
            result = await http.get(f"{mock_server_url}/_inspect/{created['id']}")
            assert result.json()["delete_attempts"] == 1


@pytest.mark.asyncio
async def test_invalid_attach_does_not_chain_signed_url() -> None:
    with pytest.raises(SpanError) as invalid:
        await default_ws_connect("wss:///?token=marker-token")
    assert invalid.value.code == "transport"
    assert invalid.value.__context__ is None


@pytest.mark.asyncio
async def test_malformed_create_does_not_chain_response_body() -> None:
    async with (
        httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(201, text='{"token":"marker'))
        ) as http,
        Span(api_key="test", base_url="https://example.test", http_client=http) as client,
    ):
        with pytest.raises(SpanError) as invalid:
            await client.create_stream(questions=_default_questions())
    assert invalid.value.__context__ is None
    assert invalid.value.__cause__ is None


@pytest.mark.asyncio
async def test_invalid_base_url_hides_credentials() -> None:
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(400))) as http,
        Span(
            api_key="test", base_url="https://user:marker-key/path@host", http_client=http
        ) as client,
    ):
        with pytest.raises(httpx.InvalidURL) as invalid:
            await client.create_stream(questions=_default_questions())
    assert "marker-key" not in str(invalid.value)
    assert invalid.value.__context__ is None


@pytest.mark.asyncio
async def test_http_failure_omits_credentials() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot connect to {request.url}")

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(fail)) as http,
        Span(
            api_key="test", base_url="https://example.test/marker-base", http_client=http
        ) as client,
    ):
        with pytest.raises(SpanError) as caught:
            await client.create_stream(questions=_default_questions())
        assert caught.value.code == "transport"
        assert "marker-" not in "".join(traceback.format_exception(caught.value))
        assert caught.value.__context__ is None


@pytest.mark.asyncio
async def test_create_diagnostics_omit_credentials() -> None:
    payload = {
        "id": "s",
        "ws_url": "wss://example.invalid/?token=marker-url",
        "token": "marker-token",
    }

    async with (
        httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(201, json=payload))
        ) as http,
        Span(api_key="test", base_url="https://example.test", http_client=http) as client,
    ):
        created = await client.create_stream(questions=_default_questions())
        assert "marker-" not in repr(created)
        assert "marker-" not in str(created)
        assert dict(created) == payload
        assert json.loads(json.dumps(created)) == payload


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("hold_seconds", None, "protocol_error"),
        ("hold_seconds", "marker-invalid", "protocol_error"),
        ("hold_seconds", -1, "protocol_error"),
        ("hold_seconds", False, "protocol_error"),
        ("hold_seconds", True, "protocol_error"),
        ("hold_seconds", 10**400, "protocol_error"),
        ("ws_url", "wss://[", "invalid_config"),
        ("ws_url", "wss://example.test:marker-invalid/ws", "invalid_config"),
    ],
)
@pytest.mark.asyncio
async def test_invalid_credentials_rejected_before_attach(
    field: str, value: object, code: str
) -> None:
    methods: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(
            201,
            json={"id": "s", "ws_url": "wss://example.test/ws", "token": "t", field: value},
        )

    connect = AsyncMock()
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http,
        Span(
            api_key="test", base_url="https://example.test", http_client=http, ws_connect=connect
        ) as client,
    ):
        with pytest.raises(SpanError) as failed:
            await client.connect(questions=_default_questions())
        assert failed.value.code == code
        assert not failed.value.retryable
        assert "marker-" not in str(failed.value)
    connect.assert_not_awaited()
    assert methods == ["POST", "DELETE"]


@pytest.mark.parametrize("close_error", [None, OSError, asyncio.CancelledError])
@pytest.mark.asyncio
async def test_failed_worker_start_releases_acknowledged_stream(
    close_error: type[BaseException] | None,
) -> None:
    deleted: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            deleted.append(request.url.path)
            return httpx.Response(204)
        return httpx.Response(
            201,
            json={"id": "s", "ws_url": "wss://example.test/ws", "token": "t", "hold_seconds": 1.9},
        )

    ws = AsyncMock(spec=WebSocketConnection)
    ws.close.side_effect = close_error
    ws.recv.return_value = '{"type":"ack","seq":0}'
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http,
        Span(
            api_key="test",
            base_url="https://example.test",
            http_client=http,
            ws_connect=AsyncMock(return_value=ws),
        ) as client,
    ):
        with patch("respan.span03.api.Stream._start", side_effect=ValueError("marker-invalid")):
            if close_error is asyncio.CancelledError:
                with pytest.raises(asyncio.CancelledError):
                    await client.connect(questions=_default_questions())
            else:
                with pytest.raises(SpanError) as failed:
                    await client.connect(questions=_default_questions())
                assert failed.value.code == "transport"
                assert "marker-" not in str(failed.value)
                assert failed.value.__context__ is None
    assert deleted == ["/v1/streams/s"]
    ws.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_cleanup_delete_has_total_deadline() -> None:
    attempts = 0
    cancelled = asyncio.Event()

    async def stall(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        try:
            await asyncio.sleep(1)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return httpx.Response(204)

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(stall)) as http,
        Span(
            api_key="test", base_url="https://example.test", http_client=http, timeout=0.05
        ) as client,
    ):
        with pytest.raises(TimeoutError):
            await client._delete_stream_best_effort("s")
        assert cancelled.is_set()
        assert attempts == 1


@pytest.mark.asyncio
async def test_close_keeps_injected_http_transport(mock_server_url: str) -> None:
    methods: list[str] = []

    async def record(request: httpx.Request) -> None:
        methods.append(request.method)

    async with httpx.AsyncClient(event_hooks={"request": [record]}) as http:
        client = Span(api_key="test-key", base_url=mock_server_url, http_client=http)
        stream = await client.connect(questions=_default_questions())
        await client.aclose()
        await stream.close()
        assert not http.is_closed
        assert methods == ["POST", "DELETE"]
        assert (await _inspect(mock_server_url, stream.stream_id))["delete_attempts"] == 1


@pytest.mark.asyncio
async def test_stream_ids_are_single_path_segments() -> None:
    seen: list[bytes] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.raw_path)
        return httpx.Response(200, json={})

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http,
        Span(
            api_key="test", base_url="https://example.test/prefix", http_client=http
        ) as client,
    ):
        await client.get_stream("a/../b?#")
        await client.delete_stream("a/../b?#")
        await client._delete_stream_best_effort("a/../b?#")
        for invalid in ("", " ", ".", ".."):
            with pytest.raises(SpanError, match="invalid stream id"):
                await client.delete_stream(invalid)
            with pytest.raises(SpanError, match="invalid stream id"):
                await client.get_stream(invalid)
    assert seen == [b"/prefix/v1/streams/a%2F..%2Fb%3F%23"] * 3


@pytest.mark.asyncio
async def test_sequenced_drop_and_terminal_error(mock_server_url: str) -> None:
    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=_default_questions(), metadata={"scenario": "drop_then_failure"}
        ) as stream,
    ):
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        with pytest.raises(SpanError) as exc:
            await stream.receive(wait_s=3)
        assert exc.value.code == "out_of_credits"
        assert stream.client_ack == 1
        assert stream.dropped_frames == {"overloaded": 1}


@pytest.mark.asyncio
async def test_two_boxes(mock_server_url: str) -> None:
    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=[
                {"id": "objects", "text": "where?", "type": {"boxes": {"heatmap": False}}},
                {"id": "people", "text": "how many?", "type": "count"},
            ],
            filters={"objects": {}},
            metadata={"scenario": "two_boxes"},
        ) as stream,
    ):
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        result = await stream.receive(wait_s=3)
        assert result is not None
        assert result["answers"][1]["value"] == {"count": 1}
        with pytest.raises(SpanError, match="no filter configured"):
            stream.signal("people")
        assert set(stream.values) == {"objects"}
        assert len(stream.timeline) == 1
        with pytest.raises(SpanError, match="cannot mix"):
            await stream.send_image(b"x")
        boxes = stream.values["objects"]
        assert len(boxes) == 2
        assert boxes[1]["x0"] == 0.5


@pytest.mark.parametrize("scenario", ["credits_with_backlog", "credits_during_replay"])
@pytest.mark.asyncio
async def test_credits_with_backlog(mock_server_url: str, scenario: str) -> None:
    async with Span(api_key="test-key", base_url=mock_server_url) as client:
        stream = await client.connect(
            questions=_default_questions(), metadata={"scenario": scenario}
        )
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        packet = synthetic_vp9_delta() + bytes(65536)
        for _ in range(64):
            try:
                await stream.send_vp9(packet)
            except SpanError as error:
                if error.code != "out_of_credits":
                    raise
                break
        if scenario == "credits_with_backlog":
            await stream.close()
        first = await stream.receive(wait_s=5)
        assert first is not None
        assert first["seq"] == 0
        with pytest.raises(SpanError) as exc:
            await stream.receive(wait_s=5)
        await stream.close()
        assert exc.value.code == "out_of_credits"


@pytest.mark.asyncio
async def test_unacked_reattach_cannot_close_cleanly(mock_server_url: str) -> None:
    async with (
        Span(api_key="test-key", base_url=mock_server_url) as client,
        await client.connect(
            questions=_default_questions(), metadata={"scenario": "unacked_reattach"}
        ) as stream,
    ):
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        with pytest.raises(SpanError) as exc:
            await stream.receive(wait_s=5)
        assert exc.value.code == "transport"


@pytest.mark.asyncio
async def test_fatal_close_during_drain(mock_server_url: str) -> None:
    async with Span(api_key="test-key", base_url=mock_server_url) as client:
        stream = await client.connect(
            questions=_default_questions(), metadata={"scenario": "credits_during_drain"}
        )
        await stream.close()
        assert stream.error is not None
        assert stream.error.code == "out_of_credits"
        for read in (stream.receive, stream.receive_event, stream.receive):
            with pytest.raises(SpanError) as exc:
                await read(wait_s=0)
            assert exc.value is stream.error


@pytest.mark.parametrize("scenario", ["error_before_ack", "error_on_resume"])
@pytest.mark.asyncio
async def test_error_before_ack(mock_server_url: str, scenario: str) -> None:
    async with Span(api_key="test-key", base_url=mock_server_url) as client:
        attach = client.connect(questions=_default_questions(), metadata={"scenario": scenario})
        if scenario == "error_before_ack":
            with pytest.raises(SpanError) as exc:
                await attach
        else:
            async with await attach as stream:
                await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
                with pytest.raises(SpanError) as exc:
                    await stream.receive(wait_s=4)
        assert exc.value.code == "out_of_credits"


@pytest.mark.parametrize("image", [True, False])
@pytest.mark.asyncio
async def test_close_with_pending_input(mock_server_url: str, image: bool) -> None:
    async with Span(api_key="test-key", base_url=mock_server_url) as client:
        stream = await client.connect(
            questions=_default_questions(), metadata={"scenario": "close_with_pending"}
        )
        async with asyncio.timeout(3):
            for _ in range(300):
                if stream.state == "reconnecting":
                    break
                await asyncio.sleep(0.005)
            assert stream.state == "reconnecting"
            if image:
                await stream.send_image(b"\xff\xd8\xff\xd9")
            else:
                await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
            await stream.close()
        assert stream.error is not None
        assert "undelivered" in str(stream.error)
        assert stream._cmd_queue.empty()
        assert len(stream._log.replay) == 0


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.asyncio
async def test_retry_preserves_submitted_body(status: int) -> None:
    choices = ["亮", "暗"]
    props = {"room": "kitchen"}
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            choices[0] = "changed"
            props["room"] = "hall"
            return httpx.Response(status)
        return httpx.Response(
            201, json={"id": "s", "ws_url": "ws://example.test/s", "token": "mock"}
        )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http,
        Span(api_key="test", base_url="https://example.test", http_client=http) as client,
    ):
        await client.create_stream(
            questions=[{"id": "light", "text": "Light?", "type": {"choice": choices}}],
            metadata={"props": props},
        )
    first, retry = requests
    assert first.headers["Idempotency-Key"] == retry.headers["Idempotency-Key"]
    assert first.headers["Content-Type"] == retry.headers["Content-Type"] == "application/json"
    assert json.loads(first.content)["metadata"]["props"]["room"] == "kitchen"
    assert first.content == retry.content


@pytest.mark.parametrize("invalid", ["\ud800", float("nan"), object()])
@pytest.mark.asyncio
async def test_invalid_stream_json_fails_before_request(invalid: object) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        pytest.fail("invalid config reached the transport")

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(fail)) as http,
        Span(api_key="test", base_url="https://example.test", http_client=http) as client,
    ):
        with pytest.raises(SpanError) as caught:
            await client.create_stream(
                questions=[{"id": "q", "text": "Open?", "type": "yes_no"}],
                metadata={"private": invalid},
            )
    assert caught.value.code == "invalid_config"
    assert "private" not in str(caught.value)
    assert caught.value.__context__ is None


@pytest.mark.parametrize("scenario", ["ack_burst", "ack_split"])
@pytest.mark.asyncio
async def test_acks_every_32_results_and_once_more_before_end(
    mock_server_url: str, scenario: str
) -> None:
    """The cursor is acked at 32 results without waiting for the timer, and flushed before end."""
    async with Span(api_key="test-key", base_url=mock_server_url) as client:
        stream = await client.connect(
            questions=_default_questions(), ack_interval_s=30.0, metadata={"scenario": scenario}
        )
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        start = 0
        for stop in [33, 100] if scenario == "ack_split" else [100]:
            for _ in range(max(start, 1), stop):
                await stream.send_vp9(synthetic_vp9_delta())
            for seq in range(start, stop):
                res = await stream.receive(wait_s=3.0)
                assert res is not None
                assert res["seq"] == seq
            start = stop
        await stream.close()
        assert stream.error is None
        info = await _inspect(mock_server_url, stream.stream_id)
    # N means "every result below N": the last result seq + 1.
    assert info["client_messages"] == [
        {"type": "ack", "seq": 32},
        {"type": "ack", "seq": 64},
        {"type": "ack", "seq": 96},
        {"type": "ack", "seq": 100},
        {"type": "end"},
    ]


@pytest.mark.asyncio
async def test_ack_window_warning_does_not_end_the_stream(mock_server_url: str) -> None:
    async with Span(api_key="test-key", base_url=mock_server_url) as client:
        stream = await client.connect(
            questions=_default_questions(), metadata={"scenario": "ack_window_warning"}
        )
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        await stream.send_vp9(synthetic_vp9_delta())
        assert [(await stream.receive(wait_s=3.0) or {}).get("seq") for _ in range(2)] == [0, 1]
        assert stream.state == "open"
        await stream.close()
        assert stream.state == "closed"
        assert stream.error is None


@pytest.mark.asyncio
async def test_close_4408_is_final_and_keeps_its_reason(mock_server_url: str) -> None:
    async with Span(api_key="test-key", base_url=mock_server_url) as client:
        stream = await client.connect(
            questions=_default_questions(), metadata={"scenario": "close_4408", "hold_seconds": 5}
        )
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        await stream.send_vp9(synthetic_vp9_delta())
        assert (await stream.receive(wait_s=3.0) or {}).get("seq") == 0
        with pytest.raises(SpanError) as exc:
            await stream.receive(wait_s=3.0)
        assert exc.value.code == "ack_timeout"
        assert not exc.value.retryable
        assert "no ack for 60 s" in str(exc.value)
        assert stream.state == "failed"
        await stream.close()
        info = await _inspect(mock_server_url, stream.stream_id)
        assert info["attach_count"] == 1


@pytest.mark.asyncio
async def test_unknown_close_code_reattaches_with_the_ack_cursor(mock_server_url: str) -> None:
    async with Span(api_key="test-key", base_url=mock_server_url) as client:
        stream = await client.connect(
            questions=_default_questions(),
            metadata={"scenario": "unknown_close_once", "hold_seconds": 5},
        )
        await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
        assert (await stream.receive(wait_s=3.0) or {}).get("seq") == 0
        await stream.send_vp9(synthetic_vp9_delta())
        assert (await stream.receive(wait_s=5.0) or {}).get("seq") == 1
        await stream.close()
        assert stream.error is None
        info = await _inspect(mock_server_url, stream.stream_id)
    assert info["attach_count"] == 2
    assert info["attach_acks"] == [0, 1]


def test_sync_watch_public_api(mock_server_url: str) -> None:
    source = mock_server_url + "/source/clip.mp4"
    client = Span(api_key="test", base_url=mock_server_url)
    rows = list(client.watch(source, "Is an animal visible?"))
    assert [r.t for r in rows] == [0, 0.2, 0.4, 0.6, 0.8]
    assert all(isinstance(r, FrameResult) for r in rows)
    assert rows[0].answers[0]["question"] == "q1"
    assert "yes_no" in rows[0].answers[0]["value"]
    for row in rows:
        assert row.answers is row["answers"]
        assert row.t == row["t"]
        assert row.seq == row["seq"]
        assert row.latency_ms == row["latency_ms"]
        assert row.client_seq == row.get("client_seq")
        assert row.error is None
        assert json.loads(json.dumps(row)) == row
    with client:
        assert len(list(client.watch(source, Question.count("How many?")))) == 5
        with pytest.raises(SpanError, match="text"):
            list(client.watch(source, " "))
        more = client.watch(source, questions=["Door?", Question.count("Count", id="q1")])
        assert [a["question"] for a in next(more).answers] == ["q2", "q1"]
    assert next(more, None) is None
    client.close()
    with pytest.raises(SpanError, match="closed"):
        next(client.watch(source, "New?"))


def test_sync_watch_break_closes_camera(mock_server_url: str) -> None:
    stopped = False

    def frames() -> Generator[bytes]:
        nonlocal stopped
        try:
            yield b"\xff\xd8\xff\xe0\x00\x04OW\xff\xd9"
            yield b"\xff\xd8\xff\xe0\x00\x04OW\xff\xd9"
        finally:
            stopped = True

    with Span(api_key="test", base_url=mock_server_url) as client:
        results = client.watch(frames(), Question.yes_no("Is it visible?"))
        assert next(results).seq == 0
    assert stopped


@pytest.mark.parametrize("factory", [AsyncSpan, Span])
@pytest.mark.asyncio
async def test_watch_async_public_api(factory: type[AsyncSpan], mock_server_url: str) -> None:
    async with factory(api_key="test", base_url=mock_server_url) as client:
        rows = [r async for r in client.watch(mock_server_url + "/source/clip.mp4", "Open?")]
        assert rows[-1].t == 0.8
        assert rows[0].answers[0]["question"] == "q1"
        async with await client.connect(questions=Question.count("Count?", id="people")) as stream:
            await stream.send_image(b"\xff\xd8\xff\xe0\x00\x04OW\xff\xd9")
            result = await stream.receive(wait_s=5)
            assert result is not None
            assert result.answers[0]["question"] == "people"
            assert result.seq == 0


def test_sync_watch_shutdown_during_camera_read(mock_server_url: str) -> None:
    reading = threading.Event()
    stopped = threading.Event()

    async def camera() -> AsyncGenerator[bytes]:
        try:
            reading.set()
            await asyncio.sleep(5)
            yield b""
        finally:
            stopped.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with Span(api_key="test", base_url=mock_server_url) as client:
            rows = client.watch(camera(), "Open?")
            pending = pool.submit(next, rows, None)
            assert reading.wait(2)
        assert pending.result(timeout=2) is None
        assert stopped.is_set()
        assert next(rows, None) is None


@pytest.mark.asyncio
async def test_watch_iteration_modes(mock_server_url: str) -> None:
    source = mock_server_url + "/source/clip.mp4"
    client = Span(api_key="test", base_url=mock_server_url)
    sync_rows = client.watch(source, "Open?")
    async_rows = client.watch(source, "Visible?")
    assert next(sync_rows).t == (await anext(async_rows)).t == 0
    with pytest.raises(RuntimeError, match="cannot mix"):
        await anext(sync_rows)
    with pytest.raises(RuntimeError, match="cannot mix"):
        next(async_rows)
    await client.aclose()
    assert next(sync_rows, None) is None
    assert await anext(async_rows, None) is None
    await client.aclose()


def test_respan_sync_streams(mock_server_url: str) -> None:
    from respan import Respan

    with Respan(api_key="test-key", gateway_url=mock_server_url) as client:
        for _ in range(2):
            with client.streams.connect(questions=_default_questions()) as stream:
                stream.send_vp9(synthetic_vp9_keyframe(640, 480), 0)
                stream.send_vp9(synthetic_vp9_delta(), 200)
                assert [stream.receive(wait_s=3)["seq"] for _ in range(2)] == [0, 1]
        pending = client.streams.connect(questions=_default_questions())
    pending.close()
    with pytest.raises(RuntimeError, match="closed"):
        client.streams.connect(questions=_default_questions())


@pytest.mark.asyncio
async def test_respan_async_streams(mock_server_url: str) -> None:
    from respan import AsyncRespan

    async with AsyncRespan(api_key="test-key", gateway_url=mock_server_url) as client:
        async with await client.streams.connect(questions=_default_questions()) as stream:
            await stream.send_vp9(synthetic_vp9_keyframe(640, 480))
            assert (await stream.receive(wait_s=3))["seq"] == 0
