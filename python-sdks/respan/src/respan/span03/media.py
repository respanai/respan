from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
from collections.abc import AsyncGenerator
from importlib.util import find_spec
from pathlib import Path
from typing import Literal

from .errors import SpanError
from .ffmpeg import vp9_output
from .vp9 import parse_ivf_frames, read_ivf_frame

EncoderBackend = Literal["auto", "gstreamer", "ffmpeg"]


class Vp9Source:
    """Read raw VP9 from a file or RTSP. Use aclosing(frames()) when breaking early.

    The optional openwatch-gst-vp9 worker calls GStreamer directly. Auto may try
    FFmpeg only before yielding a frame. Restarting later would replay the input.
    """

    def __init__(
        self,
        source: str,
        *,
        fps: int = 5,
        res: int = 640,
        keyint: int | None = None,
        backend: EncoderBackend = "auto",
        gst_bin: str = "openwatch-gst-vp9",
        ffmpeg_bin: str = "ffmpeg",
    ) -> None:
        if not source or "\0" in source or backend not in ("auto", "gstreamer", "ffmpeg"):
            raise ValueError("invalid video source or backend")
        if not 1 <= fps <= 240 or not 64 <= res <= 8192:
            raise ValueError("fps must be 1..240 and res must be 64..8192")
        self.source = source
        self.fps = fps
        self.res = res
        self.keyint = keyint if keyint is not None else fps * 2
        if not 1 <= self.keyint <= 65535:
            raise ValueError("keyint must be 1..65535")
        if gst_bin == "openwatch-gst-vp9":
            gst_bin = worker_path()
        self._gst_bin = gst_bin
        self._ffmpeg_bin = ffmpeg_bin
        self._mode: EncoderBackend = backend
        self.backend: Literal["gstreamer", "ffmpeg"] = (
            "ffmpeg" if backend == "ffmpeg" else "gstreamer"
        )

    def _command(self) -> list[str]:
        if self.backend == "gstreamer":
            return [self._gst_bin, str(self.fps), str(self.res), str(self.keyint), self.source]
        source = (
            ["-rtsp_transport", "tcp", "-timeout", "15000000", "-i", self.source]
            if self.source.startswith(("rtsp://", "rtsps://"))
            else ["-i", "file:" + self.source]
        )
        scale = (
            f"fps={self.fps},scale='min({self.res},iw)':'min({self.res},ih)'"
            ":force_original_aspect_ratio=decrease:force_divisible_by=2"
        )
        return [
            self._ffmpeg_bin,
            "-nostdin",
            "-v",
            "error",
            *source,
            "-an",
            "-vf",
            scale,
            *vp9_output(self.keyint),
        ]

    async def frames(self) -> AsyncGenerator[bytes]:
        """Yield complete frames in order. Explicit backend selections never fall back."""
        emitted = False
        modes: tuple[Literal["gstreamer", "ffmpeg"], ...] = (
            ("gstreamer", "ffmpeg") if self._mode == "auto" else (self._mode,)
        )
        for mode in modes:
            self.backend = mode
            try:
                async with contextlib.aclosing(self._capture()) as frames:
                    async for frame in frames:
                        emitted = True
                        yield frame
                return
            except (OSError, TimeoutError, asyncio.IncompleteReadError, SpanError) as exc:
                if emitted or mode == modes[-1]:
                    raise SpanError(
                        f"{mode} capture failed. Check the input, decoder and VP9 encoder.",
                        code="encode_failed",
                    ) from exc

    async def _capture(self) -> AsyncGenerator[bytes]:
        async with worker_pipe(self._command()) as (proc, reader):
            first = True
            while True:
                async with asyncio.timeout(20):
                    frame = await read_ivf_frame(reader, first=first, code="invalid_vp9")
                    if frame is None:
                        if await proc.wait() != 0 or first:
                            raise SpanError("unexpected encoder exit", code="encode_failed")
                        return
                first = False
                yield frame


def worker_path() -> str:
    override = os.getenv("RESPAN_MEDIA_BIN") or os.getenv("OPENWATCH_MEDIA_BIN")
    if override:
        return override
    if (spec := find_spec("openwatch_media")) and spec.origin:
        exe = "openwatch-gst-vp9.exe" if os.name == "nt" else "openwatch-gst-vp9"
        return str(Path(spec.origin).parent / "bin" / exe)
    return "openwatch-gst-vp9"


@contextlib.asynccontextmanager
async def worker_pipe(
    command: list[str],
) -> AsyncGenerator[tuple[asyncio.subprocess.Process, asyncio.StreamReader]]:
    proc = await asyncio.create_subprocess_exec(
        *command,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    reader = proc.stdout
    try:
        yield proc, reader
    finally:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            # A paused StreamReader with unread data can otherwise block wait().
            while await reader.read(65536):
                pass
        await proc.wait()


def encode_video_to_vp9_frames(
    source_args: list[str],
    *,
    fps: int = 5,
    res: int = 640,
    keyint: int | None = None,
    ffmpeg_bin: str = "ffmpeg",
) -> list[bytes]:
    """Run local FFmpeg ``libvpx-vp9`` to produce raw VP9 frames with a 2s keyframe cadence."""
    gop = keyint if keyint is not None else max(1, fps * 2)
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        *source_args,
        "-vf",
        f"fps={fps},scale='if(gte(iw,ih),min({res},iw),-2)':'if(lt(iw,ih),min({res},ih),-2)'",
        *vp9_output(gop, streaming=False),
    ]
    # The caller supplies the local executable and arguments. No shell is used.
    proc = subprocess.run(cmd, capture_output=True, check=False)  # noqa: S603
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise SpanError(f"ffmpeg libvpx-vp9 failed: {err}", code="encode_failed")
    return parse_ivf_frames(proc.stdout)
