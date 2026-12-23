import { SpanError } from "./error.js";

/**
 * Browser WebCodecs VP9 encoder helper.
 *
 * Encodes VideoFrame inputs into raw VP9 chunks (no WebM container), forcing a keyframe on
 * frame 0 and every 2 seconds as required by Span-03 v2.
 */
export class WebCodecsVp9Encoder {
  private readonly keyframeIntervalFrames: number;
  private frameIndex = 0;
  private encoder: {
    configure(cfg: Record<string, unknown>): void;
    encode(frame: unknown, opts: { keyFrame: boolean }): void;
    flush(): Promise<void>;
    close(): void;
  };

  constructor(opts: {
    width: number;
    height: number;
    fps?: number;
    bitrate?: number;
    onChunk: (vp9Bytes: Uint8Array, isKeyframe: boolean) => void;
    onError?: (err: Error) => void;
  }) {
    const g = globalThis as unknown as {
      VideoEncoder?: new (init: {
        output: (chunk: {
          byteLength: number;
          type: string;
          copyTo(dst: Uint8Array): void;
        }) => void;
        error: (err: Error) => void;
      }) => {
        configure(cfg: Record<string, unknown>): void;
        encode(frame: unknown, opts: { keyFrame: boolean }): void;
        flush(): Promise<void>;
        close(): void;
      };
    };
    if (!g.VideoEncoder) {
      throw new SpanError(
        "WebCodecs VideoEncoder is not available in this runtime; use stream.sendImage() with image transcoding or encode VP9 with GStreamer/FFmpeg",
        "unsupported_runtime",
      );
    }
    const fps = opts.fps ?? 5;
    if (!Number.isFinite(fps) || fps <= 0) throw new RangeError("fps must be positive");
    this.keyframeIntervalFrames = Math.max(1, Math.round(fps * 2));
    this.encoder = new g.VideoEncoder({
      output: (chunk) => {
        const buf = new Uint8Array(chunk.byteLength);
        chunk.copyTo(buf);
        opts.onChunk(buf, chunk.type === "key");
      },
      error: (err) => {
        opts.onError?.(err);
      },
    });
    this.encoder.configure({
      codec: "vp09.00.10.08",
      width: opts.width,
      height: opts.height,
      framerate: fps,
      bitrate: opts.bitrate ?? 600_000,
      latencyMode: "realtime",
    });
  }

  encode(videoFrame: unknown): void {
    const keyFrame = this.frameIndex % this.keyframeIntervalFrames === 0;
    this.frameIndex += 1;
    this.encoder.encode(videoFrame, { keyFrame });
  }

  async flush(): Promise<void> {
    await this.encoder.flush();
  }

  close(): void {
    this.encoder.close();
  }
}
