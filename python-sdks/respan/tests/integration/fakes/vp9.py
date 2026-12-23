import struct
from typing import NamedTuple

from respan.span03.errors import SpanError
from respan.span03.vp9 import parse_vp9_header

FRAME_HEADER_BYTES = 16


class V2Frame(NamedTuple):
    seq: int
    t_ms: int
    vp9: bytes


def decode_frame(payload: bytes) -> V2Frame:
    """Decode a Span-03 protocol v2 binary WebSocket frame into ``(seq, t_ms, vp9_bytes)``."""
    if len(payload) <= FRAME_HEADER_BYTES:
        raise SpanError(
            f"binary frame too short ({len(payload)} bytes; expected > {FRAME_HEADER_BYTES})",
            code="invalid_vp9",
        )
    seq, t_ms = struct.unpack(">QQ", payload[:FRAME_HEADER_BYTES])
    vp9 = payload[FRAME_HEADER_BYTES:]
    parse_vp9_header(vp9)
    return V2Frame(int(seq), int(t_ms), vp9)


def synthetic_vp9_keyframe(width: int, height: int, extra: bytes = b"") -> bytes:
    """Build a minimal valid VP9 profile 0 keyframe with dimensions ``width x height``."""
    w = max(1, min(int(width), 0x10000))
    h = max(1, min(int(height), 0x10000))
    bits: list[int] = []

    def push_bits(val: int, count: int) -> None:
        for i in range(count - 1, -1, -1):
            bits.append((val >> i) & 1)

    push_bits(0b10, 2)  # frame_marker = 2
    push_bits(0, 2)  # profile 0
    push_bits(0, 1)  # show_existing_frame = 0
    push_bits(0, 1)  # frame_type = 0 (keyframe)
    push_bits(1, 1)  # show_frame = 1
    push_bits(0, 1)  # error_resilient = 0
    push_bits(0x49, 8)
    push_bits(0x83, 8)
    push_bits(0x42, 8)
    push_bits(0, 3)  # color_space = 0
    push_bits(0, 1)  # color_range = 0
    push_bits(w - 1, 16)
    push_bits(h - 1, 16)

    out = bytearray()
    for i in range(0, len(bits), 8):
        chunk = bits[i : i + 8]
        b = 0
        for idx, bit in enumerate(chunk):
            b |= bit << (7 - idx)
        out.append(b)
    if extra:
        out.extend(extra)
    return bytes(out)


def synthetic_vp9_delta(extra: bytes = b"") -> bytes:
    """Build a minimal valid VP9 profile 0 inter (delta) frame."""
    return b"\x86\x00\x00" + extra
