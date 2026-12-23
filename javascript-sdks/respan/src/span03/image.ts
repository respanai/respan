/** Encoded frame data types, browser/WebCodecs capture, and header sniffing helpers. */

export type ImageType =
  | "image/jpeg"
  | "image/png"
  | "image/webp"
  | "image/gif"
  | "image/bmp"
  | "image/tiff"
  | "image/heic"
  | "image/heif"
  | "image/avif";

/** Structural type for `OffscreenCanvas` (works in both browser and Node typings). */
export interface OffscreenCanvasLike {
  readonly width: number;
  readonly height: number;
  convertToBlob(options?: { type?: string; quality?: number }): Promise<Blob>;
}

/** Structural type for `HTMLCanvasElement`. */
export interface HtmlCanvasLike {
  readonly width: number;
  readonly height: number;
  toBlob(callback: (blob: Blob | null) => void, type?: string, quality?: number): void;
}

/** Structural type for `HTMLVideoElement`. */
export interface HtmlVideoLike {
  readonly videoWidth: number;
  readonly videoHeight: number;
}

/** Structural type for `ImageBitmap`. */
export interface ImageBitmapLike {
  readonly width: number;
  readonly height: number;
  close(): void;
}

/** Structural type for WebCodecs `VideoFrame`. */
export interface VideoFrameLike {
  readonly displayWidth?: number;
  readonly displayHeight?: number;
  readonly codedWidth: number;
  readonly codedHeight: number;
  close(): void;
}

/** Input types converted to encoded bytes by imageBytes(). */
export type FrameData =
  | Blob
  | Uint8Array
  | ArrayBuffer
  | ArrayBufferView
  | OffscreenCanvasLike
  | HtmlCanvasLike
  | HtmlVideoLike
  | ImageBitmapLike
  | VideoFrameLike;

function startsWith(bytes: Uint8Array, prefix: readonly number[]): boolean {
  return bytes.length >= prefix.length && prefix.every((b, i) => bytes[i] === b);
}

const JPEG_MAGIC = [0xff, 0xd8, 0xff] as const;
const PNG_MAGIC = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a] as const;
const RIFF_MAGIC = [0x52, 0x49, 0x46, 0x46] as const;
const WEBP_MAGIC = [0x57, 0x45, 0x42, 0x50] as const;

/** Content type of an encoded frame. Detect common image types by signature rather than file extension. */
export function sniffImageType(bytes: Uint8Array): ImageType {
  if (startsWith(bytes, JPEG_MAGIC)) return "image/jpeg";
  if (startsWith(bytes, PNG_MAGIC)) return "image/png";
  if (
    bytes.byteLength >= 12 &&
    startsWith(bytes, RIFF_MAGIC) &&
    WEBP_MAGIC.every((b, i) => bytes[8 + i] === b)
  ) {
    return "image/webp";
  }
  const header = String.fromCharCode(...bytes.subarray(0, 12));
  if (/^GIF8[79]a/.test(header)) return "image/gif";
  if (header.startsWith("BM")) return "image/bmp";
  if (header.startsWith("II*\0") || header.startsWith("MM\0*")) return "image/tiff";
  if (header.slice(4, 8) === "ftyp") {
    const brand = header.slice(8, 12);
    if (/^(avif|avis)$/.test(brand)) return "image/avif";
    if (/^hei[cxsm]$/.test(brand)) return "image/heic";
    if (/^(mif1|msf1|hev[cx])$/.test(brand)) return "image/heif";
  }
  throw new TypeError("unrecognized image signature");
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

async function canvasToJpegBytes(
  canvas: OffscreenCanvasLike | HtmlCanvasLike,
  quality: number,
): Promise<Uint8Array> {
  if ("convertToBlob" in canvas && typeof canvas.convertToBlob === "function") {
    const blob = await canvas.convertToBlob({ type: "image/jpeg", quality });
    return new Uint8Array(await blob.arrayBuffer());
  }
  const htmlCanvas = canvas as HtmlCanvasLike;
  const blob = await new Promise<Blob>((resolve, reject) => {
    htmlCanvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error("canvas.toBlob returned null"))),
      "image/jpeg",
      quality,
    );
  });
  return new Uint8Array(await blob.arrayBuffer());
}

async function drawMediaToJpegBytes(
  source: HtmlVideoLike | ImageBitmapLike | VideoFrameLike,
  width: number,
  height: number,
  quality: number,
): Promise<Uint8Array> {
  if (width <= 0 || height <= 0) {
    throw new RangeError(`media frame has non-positive dimensions (${width}x${height})`);
  }
  const g = globalThis as unknown as {
    OffscreenCanvas?: new (
      w: number,
      h: number,
    ) => OffscreenCanvasLike & {
      getContext(type: "2d"): { drawImage(src: unknown, dx: number, dy: number): void } | null;
    };
    document?: {
      createElement(tag: "canvas"): HtmlCanvasLike & {
        width: number;
        height: number;
        getContext(type: "2d"): { drawImage(src: unknown, dx: number, dy: number): void } | null;
      };
    };
  };
  if (typeof g.OffscreenCanvas === "function") {
    const canvas = new g.OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("failed to acquire 2D context on OffscreenCanvas");
    ctx.drawImage(source, 0, 0);
    return canvasToJpegBytes(canvas, quality);
  }
  if (g.document && typeof g.document.createElement === "function") {
    const canvas = g.document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("failed to acquire 2D context on canvas");
    ctx.drawImage(source, 0, 0);
    return canvasToJpegBytes(canvas, quality);
  }
  throw new Error(
    "encoding HTMLVideoElement, ImageBitmap, or VideoFrame requires OffscreenCanvas or document.createElement('canvas')",
  );
}

/** Pass through encoded image bytes or convert a drawable frame to JPEG. */
export async function imageBytes(
  image: FrameData,
  opts: { quality?: number } = {},
): Promise<Uint8Array> {
  const quality = opts.quality ?? 0.85;
  if (image instanceof Uint8Array) return image;
  if (image instanceof ArrayBuffer) return new Uint8Array(image);
  if (ArrayBuffer.isView(image)) {
    return new Uint8Array(image.buffer, image.byteOffset, image.byteLength);
  }
  if (isObject(image) && typeof image["arrayBuffer"] === "function") {
    return new Uint8Array(await (image as Blob).arrayBuffer());
  }
  if (isObject(image) && typeof image["convertToBlob"] === "function") {
    return canvasToJpegBytes(image as unknown as OffscreenCanvasLike, quality);
  }
  if (isObject(image) && typeof image["toBlob"] === "function") {
    return canvasToJpegBytes(image as unknown as HtmlCanvasLike, quality);
  }
  if (
    isObject(image) &&
    typeof image["videoWidth"] === "number" &&
    typeof image["videoHeight"] === "number"
  ) {
    return drawMediaToJpegBytes(
      image as unknown as HtmlVideoLike,
      image["videoWidth"],
      image["videoHeight"],
      quality,
    );
  }
  if (
    isObject(image) &&
    typeof image["codedWidth"] === "number" &&
    typeof image["codedHeight"] === "number"
  ) {
    const w =
      typeof image["displayWidth"] === "number" ? image["displayWidth"] : image["codedWidth"];
    const h =
      typeof image["displayHeight"] === "number" ? image["displayHeight"] : image["codedHeight"];
    return drawMediaToJpegBytes(image as unknown as VideoFrameLike, w, h, quality);
  }
  if (
    isObject(image) &&
    typeof image["width"] === "number" &&
    typeof image["height"] === "number" &&
    typeof image["close"] === "function"
  ) {
    return drawMediaToJpegBytes(
      image as unknown as ImageBitmapLike,
      image["width"],
      image["height"],
      quality,
    );
  }
  throw new TypeError(
    "frame must be Uint8Array, ArrayBuffer, Blob, HTMLCanvasElement, OffscreenCanvas, HTMLVideoElement, ImageBitmap, or VideoFrame",
  );
}
