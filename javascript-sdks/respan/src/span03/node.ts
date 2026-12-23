/** Node-only capture. No Node imports enter the browser entry point. */
import { mediaWorker, worker } from "./internal/worker.js";

type Encoder = "gstreamer" | "ffmpeg";
export interface Vp9SourceOptions {
  backend?: "auto" | Encoder;
  fps?: number;
  res?: number;
  keyint?: number;
}

export class Vp9Source {
  private readonly modes: Encoder[];
  private readonly fps: number;
  private readonly res: number;
  private readonly keyint: number;
  private selected?: Encoder;

  constructor(
    private readonly source: string,
    options: Vp9SourceOptions = {},
  ) {
    const { backend = "auto", fps = 5, res = 640, keyint = 2 * fps } = options;
    if (
      !source ||
      source.includes("\0") ||
      !["auto", "gstreamer", "ffmpeg"].includes(backend) ||
      ![fps, res, keyint].every(Number.isInteger) ||
      fps < 1 ||
      fps > 240 ||
      res < 64 ||
      res > 8192 ||
      keyint < 1 ||
      keyint > 65535
    )
      throw new RangeError("Invalid VP9 source or capture settings");
    this.modes = backend === "auto" ? ["gstreamer", "ffmpeg"] : [backend];
    this.fps = fps;
    this.res = res;
    this.keyint = keyint;
  }

  get backend(): Encoder | undefined {
    return this.selected;
  }

  private command(mode: Encoder): [string, string[]] {
    const { fps, res, keyint, source } = this;
    if (mode === "gstreamer")
      return [mediaWorker(), [String(fps), String(res), String(keyint), source]];
    const input = /^rtsps?:\/\//.test(source)
      ? ["-rtsp_transport", "tcp", "-timeout", "15000000", "-i", source]
      : ["-i", "file:" + source];
    const scale = `fps=${fps},scale='min(${res},iw)':'min(${res},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2`;
    return [
      "ffmpeg",
      [
        "-nostdin",
        "-v",
        "error",
        ...input,
        "-an",
        "-vf",
        scale,
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libvpx-vp9",
        "-g",
        String(keyint),
        "-deadline",
        "realtime",
        "-cpu-used",
        "8",
        "-lag-in-frames",
        "0",
        "-auto-alt-ref",
        "0",
        "-flush_packets",
        "1",
        "-f",
        "ivf",
        "pipe:1",
      ],
    ];
  }

  /** Breaking out of for-await stops the child. Pass a signal to interrupt a pending read. */
  async *frames(signal?: AbortSignal): AsyncGenerator<Uint8Array> {
    let emitted = false;
    for (const mode of this.modes) {
      signal?.throwIfAborted();
      const [bin, args] = this.command(mode);
      try {
        for await (const frame of worker(bin, args, false, signal)) {
          signal?.throwIfAborted();
          this.selected = mode;
          emitted = true;
          yield frame.bytes;
        }
        return;
      } catch (error) {
        signal?.throwIfAborted();
        if (emitted || mode === this.modes.at(-1))
          throw new Error(mode + " capture failed", { cause: error });
      }
    }
  }
}
