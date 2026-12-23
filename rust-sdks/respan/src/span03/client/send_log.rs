use super::{BTreeMap, BufferedFrame, Instant, SpanError, ReplayBuffer, Result};
use crate::span03::image_resend::ImageResend;

pub(super) struct SendLog {
    pub(super) replay: ReplayBuffer,
    pub(super) images: ImageResend,
    next_image: u64,
    started: Instant,
    times: BTreeMap<u64, u64>,
}

impl SendLog {
    pub(super) fn new(replay: ReplayBuffer) -> Self {
        Self {
            replay,
            images: ImageResend::default(),
            next_image: 0,
            started: Instant::now(),
            times: BTreeMap::new(),
        }
    }

    pub(super) fn elapsed_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    fn record(&mut self, seq: u64, ms: u64) {
        self.times.insert(seq, ms);
        if self.times.len() > crate::span03::replay_buffer::DEFAULT_MAX_BUFFER_FRAMES {
            self.times.pop_first();
        }
    }

    pub(super) fn vp9(&mut self, bytes: Vec<u8>, timestamp: Option<u64>) -> Result<BufferedFrame> {
        if self.next_image != 0 {
            return Err(Self::mixed_input());
        }
        let last = self.times.last_key_value().map(|(_, ms)| *ms);
        let ms = timestamp.unwrap_or_else(|| {
            self.elapsed_ms()
                .max(last.map_or(0, |t| t.saturating_add(1)))
        });
        if last.is_some_and(|t| ms <= t) {
            return Err(SpanError::InvalidConfig(
                "t_ms must strictly increase".into(),
            ));
        }
        let frame = self.replay.reserve(bytes, ms)?;
        self.record(frame.seq, ms);
        Ok(frame)
    }

    /// Frames or images accepted and not yet written, or an image whose write failed.
    pub(super) fn has_pending(&self, image_write_failed: bool) -> bool {
        image_write_failed || self.next_image > self.images.sent() || self.replay.has_pending()
    }

    pub(super) fn image(&mut self) -> Result<u64> {
        if self.replay.next_seq() != 0 {
            return Err(Self::mixed_input());
        }
        let seq = self.next_image;
        self.next_image += 1;
        self.record(seq, self.elapsed_ms());
        Ok(seq)
    }

    pub(super) fn finish(&mut self) {
        self.replay.clear_frames();
        self.times.clear();
    }

    pub(super) fn result_time(&self, input: u64) -> f64 {
        self.times
            .get(&input)
            .copied()
            .unwrap_or_else(|| self.elapsed_ms()) as f64
            / 1000.0
    }

    fn mixed_input() -> SpanError {
        SpanError::InvalidConfig("cannot mix images and VP9 on one stream".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attempted_image_is_pending_when_the_write_failed() {
        let mut log = SendLog::new(ReplayBuffer::with_defaults());
        assert_eq!(log.image().unwrap(), 0);
        assert!(log.has_pending(false));
        log.images.record_sent(vec![0]);
        assert!(log.has_pending(true));
        assert!(!log.has_pending(false));
    }
}
