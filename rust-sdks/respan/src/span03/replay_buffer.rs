//! Keyframe-aligned VP9 replay buffer for Span-03 v2 reconnect & GPU failover recovery.
//!
//! Per Span-03 v2 design:
//! * The first frame in a stream MUST be a VP9 keyframe.
//! * Clients retain sent frames until the server sends `{"type":"ack","seq"}`.
//! * On reconnect, the server sends its current `ack` as the first message; the client
//!   resends from the keyframe at or before that `ack` (and never loses frames during a
//!   GPU move or network drop).

use std::collections::VecDeque;

use crate::span03::error::{SpanError, Result};
use crate::span03::vp9::parse_vp9_header;

/// Default maximum buffered bytes (~40 MiB, covering 5 minutes of 10fps VP9).
pub const DEFAULT_MAX_BUFFER_BYTES: usize = 40 * 1024 * 1024;

/// Default maximum buffered frames (3,600 frames = 6 minutes @ 10fps).
pub const DEFAULT_MAX_BUFFER_FRAMES: usize = 3_600;

#[derive(Debug, Clone)]
pub struct BufferedFrame {
    pub seq: u64,
    pub t_ms: u64,
    pub is_keyframe: bool,
    pub vp9: Vec<u8>,
}

/// Client-side VP9 frame buffer retaining frames unacked by the Span-03 v2 controller.
#[derive(Debug)]
pub struct ReplayBuffer {
    frames: VecDeque<BufferedFrame>,
    total_bytes: usize,
    max_bytes: usize,
    max_frames: usize,
    next_seq: u64,
    attempted: u64,
    server_ack: u64,
    client_ack: u64,
    awaiting_keyframe: bool,
}

impl ReplayBuffer {
    pub fn new(max_bytes: usize, max_frames: usize) -> Self {
        Self {
            frames: VecDeque::new(),
            total_bytes: 0,
            max_bytes: max_bytes.max(64 * 1024),
            max_frames: max_frames.max(1),
            next_seq: 0,
            attempted: 0,
            server_ack: 0,
            client_ack: 0,
            awaiting_keyframe: false,
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(DEFAULT_MAX_BUFFER_BYTES, DEFAULT_MAX_BUFFER_FRAMES)
    }

    pub(crate) fn next_seq(&self) -> u64 {
        self.next_seq
    }

    pub(crate) fn resume(&mut self, ack: u64) -> Result<Vec<BufferedFrame>> {
        self.apply_server_ack(ack);
        let first = self
            .frames
            .front()
            .map_or(self.attempted, |frame| frame.seq);
        if first > ack {
            return Err(SpanError::ReplayExhausted);
        }
        Ok(self.frames_from(ack).into_iter().cloned().collect())
    }

    pub(crate) fn has_pending(&self) -> bool {
        self.next_seq > self.server_ack.max(self.client_ack)
    }

    /// Frames strictly below this sequence are durable on the server.
    pub fn server_ack(&self) -> u64 {
        self.server_ack
    }

    /// Latest `client -> server` ack (results strictly below this seq have been received).
    pub fn client_ack(&self) -> u64 {
        self.client_ack
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    #[cfg(test)]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Record a new VP9 frame, validating its header and ensuring frame 0 is a keyframe.
    #[cfg(test)]
    pub fn push(&mut self, vp9: Vec<u8>) -> Result<u64> {
        let frame = self.reserve(vp9, 0)?;
        let seq = frame.seq;
        self.retain(frame);
        Ok(seq)
    }

    pub fn reserve(&mut self, vp9: Vec<u8>, t_ms: u64) -> Result<BufferedFrame> {
        let info = parse_vp9_header(&vp9)?;
        if self.next_seq == 0 && !info.is_keyframe {
            return Err(SpanError::InvalidVp9(
                "the first VP9 frame (seq=0) must be a keyframe".to_string(),
            ));
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        Ok(BufferedFrame {
            seq,
            t_ms,
            is_keyframe: info.is_keyframe,
            vp9,
        })
    }

    /// Transfer a frame from the outbound queue before its first write.
    pub fn retain(&mut self, frame: BufferedFrame) {
        self.attempted = frame.seq + 1;
        if frame.is_keyframe {
            self.awaiting_keyframe = false;
        } else if self.awaiting_keyframe {
            return;
        }
        self.total_bytes += frame.vp9.len();
        self.frames.push_back(frame);
        self.enforce_caps();
    }

    /// Record that the client received result `seq` (monotonic).
    pub fn record_result_received(&mut self, seq: u64) {
        let candidate = seq.saturating_add(1);
        if candidate > self.client_ack {
            self.client_ack = candidate;
        }
    }

    /// Apply a server `{"type":"ack","seq"}`: delete frames strictly below `ack_seq`,
    /// preserving keyframe alignment when `ack_seq` falls mid-GOP.
    pub fn apply_server_ack(&mut self, ack_seq: u64) {
        if ack_seq > self.server_ack {
            self.server_ack = ack_seq;
        }
        // Snap trim boundary to the latest keyframe at or before ack_seq so any remaining
        // delta frames are always decodable from the head of the buffer.
        let mut trim_before = self.server_ack;
        if let Some(pos) = self.frames.iter().position(|f| f.seq >= self.server_ack) {
            if !self.frames[pos].is_keyframe {
                if let Some(kf) = self.frames.iter().take(pos).rev().find(|f| f.is_keyframe) {
                    trim_before = kf.seq;
                }
            }
        }
        while let Some(front) = self.frames.front() {
            if front.seq < trim_before {
                if let Some(removed) = self.frames.pop_front() {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.vp9.len());
                }
            } else {
                break;
            }
        }
    }

    /// Return all buffered frames starting at the keyframe at or before `from_seq` (for reconnect replay).
    pub fn frames_from(&self, from_seq: u64) -> Vec<&BufferedFrame> {
        if self.frames.is_empty() {
            return Vec::new();
        }
        let start_idx = match self.frames.iter().position(|f| f.seq >= from_seq) {
            Some(idx) => {
                if self.frames[idx].is_keyframe {
                    idx
                } else {
                    self.frames
                        .iter()
                        .enumerate()
                        .take(idx)
                        .rev()
                        .find(|(_, f)| f.is_keyframe)
                        .map(|(i, _)| i)
                        .unwrap_or(idx)
                }
            }
            None => return Vec::new(),
        };
        self.frames.iter().skip(start_idx).collect()
    }

    pub(crate) fn clear_frames(&mut self) {
        self.frames.clear();
        self.total_bytes = 0;
    }

    fn enforce_caps(&mut self) {
        while (self.total_bytes > self.max_bytes || self.frames.len() > self.max_frames)
            && !self.frames.is_empty()
        {
            // Drop oldest GOP (up to the next keyframe) when possible so buffer head stays decodable.
            if let Some(next_kf_idx) = self.frames.iter().skip(1).position(|f| f.is_keyframe) {
                let drop_count = next_kf_idx + 1;
                for _ in 0..drop_count {
                    if let Some(removed) = self.frames.pop_front() {
                        self.total_bytes = self.total_bytes.saturating_sub(removed.vp9.len());
                    }
                }
            } else {
                // Single GOP (or lone oversized keyframe) exceeds cap: never pop only the head
                // keyframe (which would leave an undecodable delta frame at index 0). Clear the
                // buffer and wait for the next keyframe before buffering deltas again.
                self.clear_frames();
                self.awaiting_keyframe = true;
                break;
            }
        }
    }
}
