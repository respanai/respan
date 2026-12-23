import { SpanError } from "./error.js";

export const FRAME_HEADER_BYTES = 16;
export const MAX_VP9_FRAME_BYTES = 1024 * 1024;
export const DEFAULT_MAX_BUFFER_BYTES = 40 * 1024 * 1024;
export const DEFAULT_MAX_BUFFER_FRAMES = 3_600;
export interface Vp9FrameInfo {
  profile: number;
  isKeyframe: boolean;
  showFrame: boolean;
  width?: number;
  height?: number;
}

class BitReader {
  private bitPos = 0;

  constructor(private readonly data: Uint8Array) {}

  readBit(): number {
    const byteIdx = this.bitPos >> 3;
    if (byteIdx >= this.data.length) {
      throw new SpanError("truncated VP9 header", "invalid_vp9");
    }
    const bitInByte = 7 - (this.bitPos & 7);
    this.bitPos += 1;
    return ((this.data[byteIdx] ?? 0) >> bitInByte) & 1;
  }

  readBits(n: number): number {
    let val = 0;
    for (let i = 0; i < n; i += 1) {
      val = (val << 1) | this.readBit();
    }
    return val;
  }
}

export function parseVp9Header(data: Uint8Array): Vp9FrameInfo {
  if (data.length === 0) {
    throw new SpanError("empty VP9 frame", "invalid_vp9");
  }
  if (data.length > MAX_VP9_FRAME_BYTES) {
    throw new SpanError(
      `VP9 frame exceeds ${MAX_VP9_FRAME_BYTES} byte limit (${data.length} bytes)`,
      "invalid_vp9",
    );
  }
  const r = new BitReader(data);
  if (r.readBits(2) !== 0b10) {
    throw new SpanError("invalid VP9 frame marker (expected 0b10)", "invalid_vp9");
  }
  const profileLow = r.readBit();
  const profileHigh = r.readBit();
  const profile = (profileHigh << 1) | profileLow;
  if (profile === 3) {
    if (r.readBit() !== 0) {
      throw new SpanError("invalid VP9 profile 3 reserved bit", "invalid_vp9");
    }
  }
  const showExisting = r.readBit() === 1;
  if (showExisting) {
    r.readBits(3);
    return { profile, isKeyframe: false, showFrame: true };
  }
  const isKeyframe = r.readBit() === 0;
  const showFrame = r.readBit() === 1;
  r.readBit(); // error_resilient_mode

  let width: number | undefined;
  let height: number | undefined;
  if (isKeyframe) {
    const s0 = r.readBits(8);
    const s1 = r.readBits(8);
    const s2 = r.readBits(8);
    if (s0 !== 0x49 || s1 !== 0x83 || s2 !== 0x42) {
      throw new SpanError("invalid VP9 keyframe sync code", "invalid_vp9");
    }
    if (profile >= 2) {
      r.readBit();
    }
    const colorSpace = r.readBits(3);
    if (colorSpace !== 7) {
      r.readBit();
      if (profile === 1 || profile === 3) {
        r.readBits(2);
        r.readBit();
      }
    } else if (profile === 1 || profile === 3) {
      r.readBit();
    }
    width = r.readBits(16) + 1;
    height = r.readBits(16) + 1;
  }

  return { profile, isKeyframe, showFrame, width, height };
}

export function encodeFrame(
  seq: number | bigint,
  vp9: Uint8Array,
  tMs: number | bigint = 0,
): Uint8Array {
  const seqBig = typeof seq === "bigint" ? seq : BigInt(seq);
  if (
    (typeof tMs === "number" && !Number.isSafeInteger(tMs)) ||
    tMs < 0 ||
    tMs > 0xffffffffffffffffn
  ) {
    throw new SpanError("invalid t_ms", "invalid_config");
  }
  if (seqBig < 0n || seqBig > 0xffffffffffffffffn) {
    throw new SpanError("seq must be >= 0", "invalid_config");
  }
  parseVp9Header(vp9);
  return packFrame(seqBig, vp9, tMs);
}

// ReplayBuffer has already validated the payload.
export function packFrame(seq: number | bigint, vp9: Uint8Array, tMs: number | bigint) {
  const seqBig = BigInt(seq);
  const out = new Uint8Array(FRAME_HEADER_BYTES + vp9.length);
  const view = new DataView(out.buffer);
  view.setBigUint64(0, seqBig, false);
  view.setBigUint64(8, BigInt(tMs), false);
  out.set(vp9, FRAME_HEADER_BYTES);
  return out;
}

export type Vp9Delivery = "buffered" | ((seq: number, tMs: number) => void);

export interface BufferedVp9Frame {
  tMs: number;
  seq: number;
  vp9: Uint8Array;
  isKeyframe: boolean;
}

export class Vp9ReplayBuffer {
  private frames: BufferedVp9Frame[] = [];
  private totalBytes = 0;
  private nextSeq = 0;
  private awaitingKeyframe = false;
  private _serverAck = 0;
  private _clientAck = 0;
  private readonly maxFrames: number;
  private readonly maxBytes: number;

  constructor(opts?: { maxFrames?: number; maxBytes?: number }) {
    this.maxFrames = Math.max(opts?.maxFrames ?? DEFAULT_MAX_BUFFER_FRAMES, 1);
    this.maxBytes = Math.max(opts?.maxBytes ?? DEFAULT_MAX_BUFFER_BYTES, 1);
  }

  get serverAck(): number {
    return this._serverAck;
  }

  get clientAck(): number {
    return this._clientAck;
  }

  resume(ack: number): BufferedVp9Frame[] {
    this.applyServerAck(ack);
    const first = this.frames[0]?.seq ?? this.nextSeq;
    if (first > ack) throw new SpanError("VP9 replay history exhausted", "transport_error");
    return this.framesFrom(ack);
  }

  get hasPending(): boolean {
    return this.nextSeq > Math.max(this.serverAck, this.clientAck);
  }

  get length(): number {
    return this.frames.length;
  }

  push(vp9: Uint8Array, tMs = 0, delivery?: Vp9Delivery): number {
    const info = parseVp9Header(vp9);
    if (this.nextSeq === 0 && !info.isKeyframe) {
      throw new SpanError("first frame (seq 0) must be a VP9 keyframe", "invalid_vp9");
    }
    // During reconnect this buffer is also the outbound queue. Never evict
    // an unsent frame or reserve a sequence number that cannot be replayed.
    if (
      delivery === "buffered" &&
      ((!info.isKeyframe && this.awaitingKeyframe) ||
        this.frames.length >= this.maxFrames ||
        this.totalBytes + vp9.length > this.maxBytes)
    ) {
      throw new SpanError(
        "VP9 frame cannot be queued for replay (backpressure)",
        "backpressure",
        undefined,
        true,
      );
    }
    const seq = this.nextSeq;
    // A synchronous socket failure must leave the caller free to retry this frame.
    if (typeof delivery === "function") delivery(seq, tMs);
    this.nextSeq += 1;
    if (info.isKeyframe) this.awaitingKeyframe = false;
    else if (this.awaitingKeyframe) return seq;
    this.frames.push({ seq, tMs, vp9: new Uint8Array(vp9), isKeyframe: info.isKeyframe });
    this.totalBytes += vp9.length;
    this.enforceBounds();
    return seq;
  }

  applyServerAck(ackSeq: number): void {
    if (ackSeq > this._serverAck) {
      this._serverAck = ackSeq;
    }
    this.trimBelowKeyframeBoundary(this._serverAck);
  }

  recordResultReceived(seq: number): void {
    if (seq + 1 > this._clientAck) {
      this._clientAck = seq + 1;
    }
  }

  framesFrom(ackSeq: number): BufferedVp9Frame[] {
    if (this.frames.length === 0) {
      return [];
    }
    const pos = this.frames.findIndex((f) => f.seq >= ackSeq);
    if (pos < 0) {
      return [];
    }
    let startIdx = pos;
    if (!this.frames[pos]!.isKeyframe) {
      for (let i = pos - 1; i >= 0; i -= 1) {
        if (this.frames[i]!.isKeyframe) {
          startIdx = i;
          break;
        }
      }
    }
    // A caught-up peer already holds the preceding keyframe.
    return this.frames.slice(startIdx);
  }

  private trimBelowKeyframeBoundary(targetSeq: number): void {
    let trimBefore = targetSeq;
    const pos = this.frames.findIndex((f) => f.seq >= targetSeq);
    if (pos >= 0 && !this.frames[pos]!.isKeyframe) {
      for (let i = pos - 1; i >= 0; i -= 1) {
        if (this.frames[i]!.isKeyframe) {
          trimBefore = this.frames[i]!.seq;
          break;
        }
      }
    }
    let dropCount = 0;
    while (dropCount < this.frames.length && this.frames[dropCount]!.seq < trimBefore) {
      dropCount += 1;
    }
    if (dropCount > 0) {
      const removed = this.frames.splice(0, dropCount);
      for (const r of removed) {
        this.totalBytes -= r.vp9.length;
      }
    }
  }

  clearFrames(): void {
    this.frames.length = 0;
    this.totalBytes = 0;
  }

  private enforceBounds(): void {
    while (
      (this.frames.length > this.maxFrames || this.totalBytes > this.maxBytes) &&
      this.frames.length > 0
    ) {
      const nextKf = this.frames.findIndex((f, i) => i > 0 && f.isKeyframe);
      if (nextKf > 0) {
        const removed = this.frames.splice(0, nextKf);
        for (const r of removed) {
          this.totalBytes -= r.vp9.length;
        }
      } else {
        // Single GOP exceeds cap with no later keyframe — clear cleanly rather than
        // dropping the keyframe and leaving an undecodable delta frame at the head.
        this.awaitingKeyframe = true;
        this.clearFrames();
        break;
      }
    }
  }
}
