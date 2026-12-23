import { SpanError } from "../../src/span03/error.js";
import { FRAME_HEADER_BYTES, parseVp9Header } from "../../src/span03/vp9.js";

export function decodeFrame(payload: Uint8Array): { seq: number; tMs: bigint; vp9: Uint8Array } {
  if (payload.length <= FRAME_HEADER_BYTES) {
    throw new SpanError("v2 binary frame shorter than 16-byte frame header", "invalid_vp9");
  }
  const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  const seq = Number(view.getBigUint64(0, false));
  const vp9 = payload.subarray(FRAME_HEADER_BYTES);
  parseVp9Header(vp9);
  return { seq, tMs: view.getBigUint64(8, false), vp9 };
}

export function syntheticVp9Keyframe(
  width: number,
  height: number,
  payload: Uint8Array = new Uint8Array([0xaa, 0xbb]),
): Uint8Array {
  const w = Math.max(width, 1) - 1;
  const h = Math.max(height, 1) - 1;
  const bits: number[] = [1, 0, 0, 0, 0, 0, 1, 0];
  for (const b of [0x49, 0x83, 0x42]) {
    for (let i = 7; i >= 0; i -= 1) {
      bits.push((b >> i) & 1);
    }
  }
  bits.push(0, 0, 0, 0);
  for (let i = 15; i >= 0; i -= 1) {
    bits.push((w >> i) & 1);
  }
  for (let i = 15; i >= 0; i -= 1) {
    bits.push((h >> i) & 1);
  }
  while (bits.length % 8 !== 0) {
    bits.push(0);
  }
  const headerLen = bits.length / 8;
  const out = new Uint8Array(headerLen + payload.length);
  for (let i = 0; i < headerLen; i += 1) {
    let byte = 0;
    for (let j = 0; j < 8; j += 1) {
      byte = (byte << 1) | (bits[i * 8 + j] ?? 0);
    }
    out[i] = byte;
  }
  out.set(payload, headerLen);
  return out;
}

export function syntheticVp9Delta(payload: Uint8Array = new Uint8Array([0xcc, 0xdd])): Uint8Array {
  const out = new Uint8Array(2 + payload.length);
  out[0] = 0x86;
  out[1] = 0x00;
  out.set(payload, 2);
  return out;
}
