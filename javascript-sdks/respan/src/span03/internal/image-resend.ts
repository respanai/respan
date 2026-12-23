/**
 * The images a stream sent and has no answer for yet, kept to resend after a reconnect.
 *
 * Results come in input order, so a result naming `client_seq` k answers every image up
 * to k: an earlier image with no result of its own was dropped. A reattach names the oldest
 * image kept as `image_base` and resends the kept images in order; the gateway skips the
 * ones it already received and encodes the ones lost with the old socket. Shared cases:
 * `spec/protocol/image_resend.json`.
 */
export const MAX_RESEND_IMAGES = 256;
export const MAX_RESEND_BYTES = 32 * 1024 * 1024;

export class ImageResend {
  private readonly kept: { index: number; image: Uint8Array }[] = [];
  private keptBytes = 0;
  private sentCount = 0;
  private answeredUpTo = 0;

  constructor(
    private readonly maxImages = MAX_RESEND_IMAGES,
    private readonly maxBytes = MAX_RESEND_BYTES,
  ) {}

  /** Images written to a socket at least once (each one's index is its order). */
  get sent(): number {
    return this.sentCount;
  }

  /** Keeps an image about to be written; past the limits the oldest go, never the newest. */
  recordSent(image: Uint8Array): void {
    this.kept.push({ index: this.sentCount, image });
    this.keptBytes += image.byteLength;
    this.sentCount += 1;
    while (
      this.kept.length > 1 &&
      (this.kept.length > this.maxImages || this.keptBytes > this.maxBytes)
    ) {
      this.keptBytes -= this.kept.shift()!.image.byteLength;
    }
  }

  /** Records a result for image `clientSeq`. False for a duplicate of one answered. */
  answered(clientSeq: number): boolean {
    if (clientSeq < this.answeredUpTo) return false;
    this.answeredUpTo = clientSeq + 1;
    while (this.kept.length && this.kept[0]!.index <= clientSeq) {
      this.keptBytes -= this.kept.shift()!.image.byteLength;
    }
    return true;
  }

  /** The index the next socket's first image has: undefined on a stream that sent none. */
  imageBase(): number | undefined {
    if (this.sentCount === 0) return undefined;
    return this.kept.length ? this.kept[0]!.index : this.sentCount;
  }

  /** The kept images, oldest first: resent on a new socket before any new image. */
  unanswered(): Uint8Array[] {
    return this.kept.map((k) => k.image);
  }
}
