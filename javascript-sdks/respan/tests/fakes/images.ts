/** A minimal JPEG: valid SOI/SOF0/EOI markers (enough for size sniffing), no image data. */
export function jpeg(width = 1280, height = 720): Uint8Array<ArrayBuffer> {
  const sof = [
    0x08,
    height >> 8,
    height & 0xff,
    width >> 8,
    width & 0xff,
    0x03,
    ...Array(9).fill(0),
  ];
  const length = sof.length + 2;
  return new Uint8Array([0xff, 0xd8, 0xff, 0xc0, length >> 8, length & 0xff, ...sof, 0xff, 0xd9]);
}

export const JPEG = jpeg();
export const PNG = new Uint8Array([
  0x89,
  0x50,
  0x4e,
  0x47,
  0x0d,
  0x0a,
  0x1a,
  0x0a,
  ...Array(16).fill(0),
]);
