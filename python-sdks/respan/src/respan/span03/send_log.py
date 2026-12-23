"""Track one input sequence per stream, including reconnect replay timestamps."""

import time

from .errors import SpanError
from .image_resend import ImageResend
from .vp9 import DEFAULT_MAX_BUFFER_FRAMES, BufferedFrame, ReplayBuffer


class SendLog:
    def __init__(self, replay: ReplayBuffer) -> None:
        self.replay = replay
        self.images = ImageResend()
        self._next_image_seq = 0
        self._started_ns = time.monotonic_ns()
        self._last_ms = -1
        self._timestamps: dict[int, int] = {}

    def elapsed_ms(self) -> int:
        return (time.monotonic_ns() - self._started_ns) // 1_000_000

    def _record_time(self, seq: int, t_ms: int) -> None:
        self._last_ms = t_ms
        self._timestamps[seq] = t_ms
        self._timestamps.pop(seq - DEFAULT_MAX_BUFFER_FRAMES, None)

    def vp9(self, vp9_bytes: bytes, t_ms: int | None) -> BufferedFrame:
        if self._next_image_seq:
            raise SpanError("cannot mix images and VP9 on one stream", code="invalid_config")
        if t_ms is None:
            t_ms = max(self._last_ms + 1, self.elapsed_ms())
        if type(t_ms) is not int or not self._last_ms < t_ms < 1 << 64:
            raise SpanError(
                "t_ms must strictly increase and fit in uint64", code="invalid_config"
            )
        frame = self.replay.reserve(vp9_bytes, t_ms)
        self._record_time(frame.seq, t_ms)
        return frame

    def has_pending(self, attempted_images: int) -> bool:
        return self._next_image_seq > attempted_images or self.replay.has_pending

    def image(self) -> int:
        if not self._next_image_seq and self._timestamps:
            raise SpanError("cannot mix images and VP9 on one stream", code="invalid_config")
        seq = self._next_image_seq
        self._next_image_seq += 1
        self._record_time(seq, self.elapsed_ms())
        return seq

    def finish(self) -> None:
        self.replay.clear_frames()
        self._timestamps.clear()

    def result_time(self, seq: int) -> float:
        timestamp = self._timestamps.get(seq)
        if timestamp is None:
            timestamp = self.replay.retained_timestamp(seq)
        return (timestamp if timestamp is not None else self.elapsed_ms()) / 1000
