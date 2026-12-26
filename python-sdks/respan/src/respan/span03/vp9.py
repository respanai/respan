from __future__ import annotations

import asyncio
import ctypes
import hashlib
import hmac
import json
import os
import re
import struct
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from .errors import SpanError

MAX_VP9_FRAME_BYTES = 1024 * 1024
DEFAULT_MAX_BUFFER_BYTES = 40 * 1024 * 1024
DEFAULT_MAX_BUFFER_FRAMES = 3_600
_NYTRO_ENV_VAR = "RESPAN_NYTRO_VP9_DIR"
_NYTRO_MANIFEST_NAME = "parse_vp9_full.native-manifest.json"
_NYTRO_SCHEMA = "nytro.native_lib.v1"
_NYTRO_MODULE = "parse_vp9_full"
_NYTRO_SYMBOL_NAME = "parse_vp9_full_parse_vp9_full_rt"
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

_nytro_lock = threading.Lock()
_nytro_loaded_dir: Path | None = None
_nytro_full_fn = None
_nytro_c_int64_6 = ctypes.c_int64 * 6


def _is_plain_relative_filename(name: object) -> bool:
    return (
        isinstance(name, str)
        and bool(name)
        and name not in (".", "..")
        and "/" not in name
        and "\\" not in name
        and Path(name).name == name
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_nytro_full_fn():
    """Optionally load and SHA-256-verify the Nytro C11 full VP9 header parser."""
    global _nytro_loaded_dir, _nytro_full_fn
    artifact_dir_str = os.environ.get(_NYTRO_ENV_VAR, "").strip()
    if not artifact_dir_str:
        return None
    artifact_dir = Path(artifact_dir_str)
    resolved_dir = artifact_dir.resolve()

    with _nytro_lock:
        if resolved_dir == _nytro_loaded_dir and _nytro_full_fn is not None:
            return _nytro_full_fn

        manifest_path = artifact_dir / _NYTRO_MANIFEST_NAME
        if (
            manifest_path.is_symlink()
            or not manifest_path.resolve().is_relative_to(resolved_dir)
            or not manifest_path.is_file()
        ):
            raise RuntimeError(f"Nytro manifest missing or escapes directory: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise RuntimeError("Nytro manifest must be a JSON object")
        if manifest.get("schema") != _NYTRO_SCHEMA:
            raise RuntimeError(f"Unexpected Nytro manifest schema: {manifest.get('schema')!r}")
        module = manifest.get("module")
        if module != _NYTRO_MODULE:
            raise RuntimeError(f"Unexpected Nytro manifest module: {module!r}")

        shared_lib_name = manifest.get("shared_lib")
        if not _is_plain_relative_filename(shared_lib_name):
            raise RuntimeError(f"Invalid Nytro shared_lib filename: {shared_lib_name!r}")

        expected_hashes = {
            f"{module}.pyvir": manifest.get("pyvir_sha256"),
            f"{module}.pyrcert": manifest.get("pyrcert_sha256"),
            shared_lib_name: manifest.get("shared_lib_sha256"),
        }
        for rel_name, expected in expected_hashes.items():
            if not _is_plain_relative_filename(rel_name):
                raise RuntimeError(f"Invalid Nytro artifact filename: {rel_name!r}")
            if not isinstance(expected, str) or not _SHA256_HEX_RE.fullmatch(expected):
                raise RuntimeError(f"Invalid SHA-256 digest for {rel_name}: {expected!r}")
            target = artifact_dir / rel_name
            if target.is_symlink():
                raise RuntimeError(f"Nytro artifact must not be a symlink: {rel_name!r}")
            resolved_target = target.resolve()
            if not resolved_target.is_relative_to(resolved_dir) or not resolved_target.is_file():
                raise RuntimeError(
                    f"Nytro artifact escapes directory or is missing: {rel_name!r}"
                )
            actual = _sha256_file(resolved_target)
            if not hmac.compare_digest(actual, expected):
                raise RuntimeError(
                    f"Nytro artifact SHA-256 mismatch for {rel_name}: "
                    f"expected {expected}, got {actual}"
                )

        lib_path = (artifact_dir / shared_lib_name).resolve()
        lib = ctypes.CDLL(str(lib_path))
        fn = getattr(lib, _NYTRO_SYMBOL_NAME)
        fn.argtypes = (
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int64),
        )
        fn.restype = ctypes.c_int

        _nytro_loaded_dir = resolved_dir
        _nytro_full_fn = fn
        return fn


def _raise_nytro_vp9_error(code: int, out) -> None:
    if code == -1:
        raise SpanError(
            f"invalid VP9 frame_marker {int(out[0])} (expected 2)",
            code="invalid_vp9",
        )
    if code == -2:
        raise SpanError("invalid VP9 profile 3 reserved bit", code="invalid_vp9")
    if code == -3:
        raise SpanError("truncated VP9 frame header", code="invalid_vp9")
    if code == -4:
        raise SpanError("truncated keyframe sync code", code="invalid_vp9")
    if code == -5:
        raise SpanError(
            f"invalid VP9 keyframe sync code: "
            f"0x{int(out[0]):02x} 0x{int(out[1]):02x} 0x{int(out[2]):02x}",
            code="invalid_vp9",
        )
    if code == -6:
        raise SpanError("truncated bit_depth", code="invalid_vp9")
    if code == -7:
        raise SpanError("truncated color_space", code="invalid_vp9")
    if code == -8:
        raise SpanError("truncated color_range", code="invalid_vp9")
    if code == -9:
        raise SpanError("truncated subsampling", code="invalid_vp9")
    if code == -10:
        raise SpanError("truncated color_config reserved bit", code="invalid_vp9")
    if code == -11:
        raise SpanError("truncated keyframe dimensions", code="invalid_vp9")
    raise SpanError(
        f"unexpected Nytro VP9 parser error code: {code}",
        code="invalid_vp9",
    )


@dataclass(frozen=True, slots=True)
class Vp9FrameInfo:
    """Parsed metadata from a raw VP9 frame's uncompressed header."""

    profile: int
    is_keyframe: bool
    show_frame: bool
    width: int | None = None
    height: int | None = None


class _BitReader:
    """MSB-first bit reader over a raw byte buffer."""

    __slots__ = ("_bit_pos", "_data")

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._bit_pos = 0

    def read_bits(self, count: int) -> int | None:
        if count == 0:
            return 0
        if self._bit_pos + count > len(self._data) * 8:
            return None
        out = 0
        for _ in range(count):
            byte = self._data[self._bit_pos >> 3]
            shift = 7 - (self._bit_pos & 7)
            out = (out << 1) | ((byte >> shift) & 1)
            self._bit_pos += 1
        return out

    def read_bit(self) -> int | None:
        return self.read_bits(1)


def parse_vp9_header(data: bytes) -> Vp9FrameInfo:
    """Parse a raw VP9 frame's uncompressed header (VP9 Bitstream Specification).

    Validates ``frame_marker == 2``, valid profile (including profile 3's reserved zero bit),
    and for keyframes the mandatory 3-byte sync code ``0x49 0x83 0x42``.
    """
    if not data:
        raise SpanError("empty VP9 frame", code="invalid_vp9")
    if len(data) > MAX_VP9_FRAME_BYTES:
        raise SpanError(
            f"VP9 frame exceeds {MAX_VP9_FRAME_BYTES} bytes (got {len(data)})",
            code="invalid_vp9",
        )

    nytro_fn = _get_nytro_full_fn()
    if nytro_fn is not None and isinstance(data, bytes):
        out = _nytro_c_int64_6()
        ret = ctypes.c_int64(0)
        status = nytro_fn(data, len(data), out, 6, ctypes.byref(ret))
        if status == 0:
            code = ret.value
            if code == 3:
                profile = int(out[0])
                width = int(out[3])
                height = int(out[4])
                if not (0 <= profile <= 3 and 1 <= width <= 65536 and 1 <= height <= 65536):
                    raise SpanError(
                        f"invalid Nytro VP9 keyframe output: profile={profile}, "
                        f"width={width}, height={height}",
                        code="invalid_vp9",
                    )
                return Vp9FrameInfo(
                    profile=profile,
                    is_keyframe=True,
                    show_frame=out[2] == 1,
                    width=width,
                    height=height,
                )
            if code == 2:
                return Vp9FrameInfo(
                    profile=int(out[0]),
                    is_keyframe=False,
                    show_frame=out[2] == 1,
                    width=None,
                    height=None,
                )
            if code == 1:
                return Vp9FrameInfo(
                    profile=int(out[0]),
                    is_keyframe=False,
                    show_frame=True,
                    width=None,
                    height=None,
                )
            _raise_nytro_vp9_error(code, out)

    r = _BitReader(data)
    frame_marker = r.read_bits(2)
    if frame_marker is None:
        raise SpanError("truncated frame_marker", code="invalid_vp9")
    if frame_marker != 2:
        raise SpanError(
            f"invalid VP9 frame_marker {frame_marker} (expected 2)", code="invalid_vp9"
        )

    profile_low = r.read_bit()
    profile_high = r.read_bit()
    if profile_low is None or profile_high is None:
        raise SpanError("truncated profile", code="invalid_vp9")
    profile = (profile_high << 1) | profile_low

    if profile == 3:
        reserved = r.read_bit()
        if reserved is None:
            raise SpanError("truncated profile reserved bit", code="invalid_vp9")
        if reserved != 0:
            raise SpanError("invalid VP9 profile 3 reserved bit", code="invalid_vp9")

    show_existing_frame = r.read_bit()
    if show_existing_frame is None:
        raise SpanError("truncated show_existing_frame", code="invalid_vp9")
    if show_existing_frame == 1:
        return Vp9FrameInfo(
            profile=profile,
            is_keyframe=False,
            show_frame=True,
            width=None,
            height=None,
        )

    frame_type = r.read_bit()
    show_frame_bit = r.read_bit()
    error_resilient = r.read_bit()
    if frame_type is None or show_frame_bit is None or error_resilient is None:
        raise SpanError("truncated VP9 frame header", code="invalid_vp9")

    is_keyframe = frame_type == 0
    show_frame = show_frame_bit == 1
    if not is_keyframe:
        return Vp9FrameInfo(
            profile=profile,
            is_keyframe=False,
            show_frame=show_frame,
            width=None,
            height=None,
        )

    return _parse_vp9_keyframe_tail(r, profile, show_frame)


def _parse_vp9_keyframe_tail(
    r: _BitReader, profile: int, show_frame: bool
) -> Vp9FrameInfo:
    sync0 = r.read_bits(8)
    sync1 = r.read_bits(8)
    sync2 = r.read_bits(8)
    if sync0 is None or sync1 is None or sync2 is None:
        raise SpanError("truncated keyframe sync code", code="invalid_vp9")
    if (sync0, sync1, sync2) != (0x49, 0x83, 0x42):
        raise SpanError(
            f"invalid VP9 keyframe sync code: 0x{sync0:02x} 0x{sync1:02x} 0x{sync2:02x}",
            code="invalid_vp9",
        )

    # Color config (VP9 spec section 6.2.2) before frame_size().
    if profile >= 2 and r.read_bit() is None:
        raise SpanError("truncated bit_depth", code="invalid_vp9")
    color_space = r.read_bits(3)
    if color_space is None:
        raise SpanError("truncated color_space", code="invalid_vp9")
    if color_space != 7:
        if r.read_bit() is None:  # color_range
            raise SpanError("truncated color_range", code="invalid_vp9")
        if profile in (1, 3) and (
            r.read_bit() is None or r.read_bit() is None or r.read_bit() is None
        ):
            raise SpanError("truncated subsampling", code="invalid_vp9")
    elif profile in (1, 3) and r.read_bit() is None:  # reserved_zero
        raise SpanError("truncated color_config reserved bit", code="invalid_vp9")

    raw_w = r.read_bits(16)
    raw_h = r.read_bits(16)
    if raw_w is None or raw_h is None:
        raise SpanError("truncated keyframe dimensions", code="invalid_vp9")
    width = raw_w + 1
    height = raw_h + 1
    return Vp9FrameInfo(
        profile=profile,
        is_keyframe=True,
        show_frame=show_frame,
        width=width,
        height=height,
    )


def is_vp9_keyframe(data: bytes) -> bool:
    """Return ``True`` if ``data`` is a valid VP9 keyframe, ``False`` for a valid non-keyframe."""
    return parse_vp9_header(data).is_keyframe


def encode_frame(seq: int, vp9_bytes: bytes, t_ms: int = 0) -> bytes:
    """Encode a protocol v2 binary frame as ``seq:u64 BE | t_ms:u64 BE | vp9_bytes``."""
    if seq < 0 or seq >= (1 << 64):
        raise SpanError(f"seq must be in 0..2^64-1, got {seq}", code="invalid_config")
    parse_vp9_header(vp9_bytes)
    if type(t_ms) is not int or not 0 <= t_ms < 1 << 64:
        raise SpanError("t_ms must be an unsigned 64-bit integer", code="invalid_config")
    return pack_frame(seq, vp9_bytes, t_ms)


def pack_frame(seq: int, vp9_bytes: bytes, t_ms: int) -> bytes:
    return struct.pack(">QQ", seq, t_ms) + vp9_bytes


@dataclass(frozen=True, slots=True)
class BufferedFrame:
    """One buffered VP9 frame retained for reconnect replay."""

    seq: int
    is_keyframe: bool
    vp9: bytes
    t_ms: int = 0


class ReplayBuffer:
    """Keyframe-aligned VP9 replay buffer for Span-03 protocol v2 reconnect recovery.

    * Enforces that frame 0 (``seq == 0``) is a VP9 keyframe.
    * Retains frames until acknowledged by ``{"type": "ack", "seq"}``, snapping trims back
      to the preceding keyframe when an ack falls mid-GOP.
    * Replays from the keyframe at or before the server's reconnect ack.
    * Tracks monotonic ``client_ack = max(client_ack, result_seq + 1)``.
    * Evicts whole GOPs when ``max_bytes`` or ``max_frames`` is exceeded so the buffer head
      stays decodable.
    """

    def __init__(
        self,
        *,
        max_bytes: int = DEFAULT_MAX_BUFFER_BYTES,
        max_frames: int = DEFAULT_MAX_BUFFER_FRAMES,
    ) -> None:
        self._frames: deque[BufferedFrame] = deque()
        self._total_bytes = 0
        self._max_bytes = max(1, int(max_bytes))
        self._max_frames = max(1, int(max_frames))
        self._next_seq = 0
        self._attempted = 0
        self._server_ack = 0
        self._client_ack = 0
        self._awaiting_keyframe = False

    @property
    def server_ack(self) -> int:
        return self._server_ack

    @property
    def client_ack(self) -> int:
        return self._client_ack

    @property
    def has_pending(self) -> bool:
        return self._next_seq > max(self._server_ack, self._client_ack)

    def retained_timestamp(self, seq: int) -> int | None:
        """An oversized replay window can outlive the recent timestamp cache."""
        if not self._frames:
            return None
        index = seq - self._frames[0].seq
        if 0 <= index < len(self._frames):
            frame = self._frames[index]
            if frame.seq == seq:
                return frame.t_ms
        return None

    def resume(self, ack: int) -> list[BufferedFrame]:
        """Apply the attachment ACK and reject gaps before selecting a replay batch."""
        self.apply_server_ack(ack)
        first = self._frames[0].seq if self._frames else self._attempted
        if first > ack:
            raise SpanError("VP9 replay history exhausted", code="transport")
        return self.frames_from(ack)

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def seqs(self) -> list[int]:
        return [f.seq for f in self._frames]

    def __len__(self) -> int:
        return len(self._frames)

    def push(self, vp9: bytes, t_ms: int = 0) -> int:
        """Validate and buffer one VP9 frame, returning its assigned ``seq``."""
        frame = self.reserve(vp9, t_ms)
        self.retain(frame)
        return frame.seq

    def reserve(self, vp9: bytes, t_ms: int) -> BufferedFrame:
        """Assign a position without evicting frames needed for a pending reconnect."""
        info = parse_vp9_header(vp9)
        if self._next_seq == 0 and not info.is_keyframe:
            raise SpanError(
                "the first VP9 frame (seq=0) must be a keyframe",
                code="invalid_vp9",
            )
        frame = BufferedFrame(self._next_seq, info.is_keyframe, bytes(vp9), t_ms)
        self._next_seq += 1
        return frame

    def retain(self, frame: BufferedFrame) -> None:
        """Transfer a dequeued frame to replay before attempting its first write."""
        self._attempted = frame.seq + 1
        if frame.is_keyframe:
            self._awaiting_keyframe = False
        elif self._awaiting_keyframe:
            return
        self._total_bytes += len(frame.vp9)
        self._frames.append(frame)
        self._enforce_caps()

    def record_result_received(self, seq: int) -> None:
        """Advance ``client_ack`` monotonically to ``max(client_ack, seq + 1)``."""
        candidate = seq + 1
        if candidate > self._client_ack:
            self._client_ack = candidate

    def apply_server_ack(self, ack_seq: int) -> None:
        """Trim frames strictly below ``ack_seq``, snapped back to preserve keyframe alignment."""
        if ack_seq > self._server_ack:
            self._server_ack = ack_seq
        trim_before = self._server_ack

        pos: int | None = None
        for idx, frame in enumerate(self._frames):
            if frame.seq >= self._server_ack:
                pos = idx
                break
        if pos is not None and not self._frames[pos].is_keyframe:
            for idx in range(pos - 1, -1, -1):
                if self._frames[idx].is_keyframe:
                    trim_before = self._frames[idx].seq
                    break

        while self._frames and self._frames[0].seq < trim_before:
            removed = self._frames.popleft()
            self._total_bytes = max(0, self._total_bytes - len(removed.vp9))

    def frames_from(self, from_seq: int) -> list[BufferedFrame]:
        """Return buffered frames starting at the keyframe at or before ``from_seq``."""
        if not self._frames:
            return []
        idx: int | None = None
        for i, frame in enumerate(self._frames):
            if frame.seq >= from_seq:
                idx = i
                break
        if idx is None:
            return []
        start_idx = idx
        if not self._frames[idx].is_keyframe:
            for i in range(idx - 1, -1, -1):
                if self._frames[i].is_keyframe:
                    start_idx = i
                    break
        return list(self._frames)[start_idx:]

    def clear_frames(self) -> None:
        self._frames.clear()
        self._total_bytes = 0

    def _enforce_caps(self) -> None:
        while self._frames and (
            self._total_bytes > self._max_bytes or len(self._frames) > self._max_frames
        ):
            next_kf_idx: int | None = None
            for idx in range(1, len(self._frames)):
                if self._frames[idx].is_keyframe:
                    next_kf_idx = idx
                    break
            if next_kf_idx is not None:
                for _ in range(next_kf_idx):
                    removed = self._frames.popleft()
                    self._total_bytes = max(0, self._total_bytes - len(removed.vp9))
            else:
                # A single GOP exceeded the buffer cap. Evicting only its head keyframe
                # would leave undecodable delta frames at the head, so clear the GOP and wait
                # for the next keyframe before buffering again.
                self.clear_frames()
                self._awaiting_keyframe = True
                break


def _check_ivf_header(header: bytes, code: str) -> None:
    if len(header) != 32 or header[:12] != b"DKIF\x00\x00\x20\x00VP90":
        raise SpanError("expected VP9 IVF header", code=code)


def _packet_size(packet: bytes, code: str) -> int:
    if len(packet) != 12:
        raise SpanError("truncated IVF packet header", code=code)
    size = int.from_bytes(packet[:4], "little")
    if not 0 < size <= MAX_VP9_FRAME_BYTES:
        raise SpanError(f"invalid IVF packet size {size}", code=code)
    return size


async def read_ivf_frame(reader: asyncio.StreamReader, *, first: bool, code: str) -> bytes | None:
    """Return None only for a clean EOF between complete frames."""
    if first:
        _check_ivf_header(await reader.readexactly(32), code)
    start = await reader.read(1)
    if not start:
        return None
    size = _packet_size(start + await reader.readexactly(11), code)
    frame = await reader.readexactly(size)
    if first and not parse_vp9_header(frame).is_keyframe:
        raise SpanError("expected a VP9 keyframe", code=code)
    return frame


def parse_ivf_frames(ivf_bytes: bytes) -> list[bytes]:
    """Extract complete raw VP9 frames from an in-memory IVF file."""
    _check_ivf_header(ivf_bytes[:32], "invalid_vp9")
    pos = 32
    frames: list[bytes] = []
    while pos < len(ivf_bytes):
        size = _packet_size(ivf_bytes[pos : pos + 12], "invalid_vp9")
        pos += 12
        if pos + size > len(ivf_bytes):
            raise SpanError("truncated IVF packet", code="invalid_vp9")
        frames.append(ivf_bytes[pos : pos + size])
        pos += size
    return frames
