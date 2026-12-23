//! The images a stream sent and has no answer for yet, kept to resend after a reconnect.
//!
//! Results come in input order, so a result naming `client_seq` k answers every image up
//! to k: an earlier image with no result of its own was dropped. A reattach names the
//! oldest image kept as `image_base` and resends the kept images in order; the gateway
//! skips the ones it already received and encodes the ones lost with the old socket.
//! Shared cases: `spec/protocol/image_resend.json`.

use std::collections::VecDeque;

pub(crate) const MAX_RESEND_IMAGES: usize = 256;
pub(crate) const MAX_RESEND_BYTES: usize = 32 * 1024 * 1024;

pub(crate) struct ImageResend {
    max_images: usize,
    max_bytes: usize,
    kept: VecDeque<(u64, Vec<u8>)>,
    kept_bytes: usize,
    sent: u64,
    answered: u64,
}

impl Default for ImageResend {
    fn default() -> Self {
        Self::new(MAX_RESEND_IMAGES, MAX_RESEND_BYTES)
    }
}

impl ImageResend {
    pub(crate) fn new(max_images: usize, max_bytes: usize) -> Self {
        Self {
            max_images,
            max_bytes,
            kept: VecDeque::new(),
            kept_bytes: 0,
            sent: 0,
            answered: 0,
        }
    }

    /// Images written to a socket at least once (each one's index is its order).
    pub(crate) fn sent(&self) -> u64 {
        self.sent
    }

    /// Keeps an image about to be written; past the limits the oldest go, never the newest.
    pub(crate) fn record_sent(&mut self, image: Vec<u8>) {
        self.kept_bytes += image.len();
        self.kept.push_back((self.sent, image));
        self.sent += 1;
        while self.kept.len() > 1
            && (self.kept.len() > self.max_images || self.kept_bytes > self.max_bytes)
        {
            self.pop_oldest();
        }
    }

    /// Records a result for image `client_seq`. False for a duplicate of one answered.
    pub(crate) fn answered(&mut self, client_seq: u64) -> bool {
        if client_seq < self.answered {
            return false;
        }
        self.answered = client_seq + 1;
        while self.kept.front().is_some_and(|(i, _)| *i <= client_seq) {
            self.pop_oldest();
        }
        true
    }

    /// The index the next socket's first image has: None on a stream that sent none.
    pub(crate) fn image_base(&self) -> Option<u64> {
        if self.sent == 0 {
            return None;
        }
        Some(self.kept.front().map_or(self.sent, |(i, _)| *i))
    }

    /// The kept images, oldest first: resent on a new socket before any new image.
    pub(crate) fn unanswered(&self) -> Vec<Vec<u8>> {
        self.kept.iter().map(|(_, image)| image.clone()).collect()
    }

    fn pop_oldest(&mut self) {
        if let Some((_, image)) = self.kept.pop_front() {
            self.kept_bytes -= image.len();
        }
    }
}
