"""The images a stream sent and has no answer for yet, kept to resend after a reconnect.

Results come in input order, so a result naming ``client_seq`` k answers every image up
to k: an earlier image with no result of its own was dropped. A reattach names the oldest
image kept as ``image_base`` and resends the kept images in order; the gateway skips the
ones it already received and encodes the ones lost with the old socket. Shared cases:
``spec/protocol/image_resend.json``.
"""

from collections import deque

MAX_RESEND_IMAGES = 256
MAX_RESEND_BYTES = 32 * 1024 * 1024


class ImageResend:
    def __init__(
        self, max_images: int = MAX_RESEND_IMAGES, max_bytes: int = MAX_RESEND_BYTES
    ) -> None:
        self._max_images = max_images
        self._max_bytes = max_bytes
        self._kept: deque[tuple[int, bytes]] = deque()
        self._kept_bytes = 0
        self._sent = 0
        self._answered = 0

    @property
    def sent(self) -> int:
        """Images written to a socket at least once (each one's index is its order)."""
        return self._sent

    def record_sent(self, image: bytes) -> None:
        """Keeps an image about to be written; past the limits the oldest go, never the newest."""
        self._kept.append((self._sent, image))
        self._kept_bytes += len(image)
        self._sent += 1
        while len(self._kept) > 1 and (
            len(self._kept) > self._max_images or self._kept_bytes > self._max_bytes
        ):
            self._kept_bytes -= len(self._kept.popleft()[1])

    def answered(self, client_seq: int) -> bool:
        """Records a result for image ``client_seq``. False for a duplicate of one answered."""
        if client_seq < self._answered:
            return False
        self._answered = client_seq + 1
        while self._kept and self._kept[0][0] <= client_seq:
            self._kept_bytes -= len(self._kept.popleft()[1])
        return True

    def image_base(self) -> int | None:
        """The index the next socket's first image has: None on a stream that sent none."""
        if not self._sent:
            return None
        return self._kept[0][0] if self._kept else self._sent

    def unanswered(self) -> list[bytes]:
        """The kept images, oldest first: resent on a new socket before any new image."""
        return [image for _, image in self._kept]
