"""Local, incremental VP9 encoding for applications that own their capture loop."""

from __future__ import annotations

import asyncio
import contextlib
import math
from typing import Any

from .errors import SpanError
from .ffmpeg import vp9_output
from .vp9 import read_ivf_frame


def _pack_bgr(image: Any, bgr: bool) -> tuple[int, int, bytes]:
    # Duck typing keeps NumPy, OpenCV and Pillow optional. Packing also handles
    # cropped views with gaps between rows and negative channel strides.
    if hasattr(image, "convert") and hasattr(image, "tobytes"):
        width, height = int(image.width), int(image.height)
        pixels = image.convert("RGB").tobytes("raw", "BGR")
    else:
        shape: tuple[int, ...] = tuple(getattr(image, "shape", ()))
        if len(shape) != 3 or shape[2] not in (3, 4) or str(image.dtype) != "uint8":
            raise ValueError("expected a Pillow image or an H x W x 3/4 uint8 array")
        height, width = shape[0], shape[1]
        pixels = (image[:, :, :3] if bgr else image[:, :, 2::-1]).tobytes()
    if width <= 0 or height <= 0 or len(pixels) != width * height * 3:
        raise ValueError("invalid frame dimensions or pixel data")
    return width, height, pixels


class Vp9FrameEncoder:
    """Encode OpenCV/NumPy or Pillow images into raw VP9 frames for Stream.

    Use one async context per stream. The first image sets the input size and
    starts a local FFmpeg process with libvpx-vp9. The default keyframe interval
    is two seconds. Apply pacing *before* encoding, then send every output in order.
    """

    def __init__(
        self,
        *,
        fps: int = 5,
        keyint: int | None = None,
        ffmpeg_bin: str = "ffmpeg",
        timeout_s: float = 10.0,
    ) -> None:
        if type(fps) is not int or fps <= 0:
            raise ValueError("fps must be a positive integer")
        if keyint is not None and (type(keyint) is not int or keyint <= 0):
            raise ValueError("keyint must be a positive integer")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        self._fps = fps
        self._keyint = keyint if keyint is not None else fps * 2
        self._ffmpeg_bin = ffmpeg_bin
        self._timeout_s = timeout_s
        self._size: tuple[int, int] | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._closed = False

    async def _start(self, width: int, height: int) -> asyncio.subprocess.Process:
        # Disable lookahead and flush each packet. The caller waits for the
        # current frame before it provides the next one.
        args = [
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(self._fps),
            "-probesize",
            "32",
            "-i",
            "pipe:0",
            *vp9_output(self._keyint, threads=2),
        ]
        try:
            return await asyncio.create_subprocess_exec(
                self._ffmpeg_bin,
                *args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            raise SpanError(
                f"Cannot start {self._ffmpeg_bin!r}. Install FFmpeg with libvpx-vp9.",
                code="encode_failed",
            ) from exc

    async def encode(self, image: Any, *, bgr: bool = True) -> bytes:
        """Encode one fixed-size image. Pass bgr=False for RGB/RGBA arrays."""
        async with self._lock:
            if self._closed:
                raise SpanError("VP9 encoder is closed", code="closed")
            width, height, pixels = await asyncio.to_thread(_pack_bgr, image, bgr)
            if self._size is not None and self._size != (width, height):
                raise ValueError("frame dimensions changed. Start a new encoder for the new size")
            first = self._proc is None
            if self._proc is None:
                self._proc = await self._start(width, height)
                self._size = (width, height)
            proc = self._proc
            assert proc.stdin is not None
            assert proc.stdout is not None
            try:
                async with asyncio.timeout(self._timeout_s):
                    proc.stdin.write(pixels)
                    await proc.stdin.drain()
                    frame = await read_ivf_frame(proc.stdout, first=first, code="encode_failed")
                    if frame is None:
                        raise SpanError("FFmpeg ended unexpectedly", code="encode_failed")
                    return frame
            except (OSError, asyncio.IncompleteReadError, TimeoutError) as exc:
                await self._stop()
                reason = "timed out" if isinstance(exc, TimeoutError) else "ended unexpectedly"
                raise SpanError(
                    f"FFmpeg {reason}. Check libvpx-vp9 support and FFmpeg diagnostics.",
                    code="encode_failed",
                ) from exc
            except BaseException:
                # Cancellation or a corrupt packet can leave the pipes out of sync.
                await self._stop()
                raise

    async def _stop(self) -> None:
        self._closed = True
        proc, self._proc = self._proc, None
        if proc is not None:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
            await proc.communicate()

    async def aclose(self) -> None:
        """Release the local FFmpeg process."""
        async with self._lock:
            # Signal EOF on normal exit. Every requested packet has already
            # been read. A stalled or cancelled close still reaps the child.
            try:
                if self._proc is not None:
                    assert self._proc.stdin is not None
                    self._proc.stdin.close()
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(self._proc.wait(), timeout=1.0)
            finally:
                await self._stop()

    async def __aenter__(self) -> Vp9FrameEncoder:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()
