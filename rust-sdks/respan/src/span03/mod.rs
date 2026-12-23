//! Pure Rust SDK for Span (Span-03 protocol v2 real-time video intelligence).
//!
//! Provides:
//! * Span-03 protocol v2 HTTP & WebSocket wire protocol (`/v1/streams`, `questions`, `res`, 16-byte `seq:u64 | t_ms:u64 | vp9`)
//! * Real VP9 uncompressed header parsing (keyframe/profile/dimensions)
//! * Keyframe-aligned 5-minute VP9 replay buffer & bidirectional acks
//! * Reconnection and close-code handling
//! * Client-side 8-filter state machines (`debounce`, `hysteresis`, `throttle`, `timeout`,
//!   `window`, `deadband`, `integer`, `min_conf`), Events, `stream.values`, and `Timeline`

mod client;
mod engine;
mod error;
mod image_resend;
mod media_runtime;
mod protocol;
mod replay_buffer;
mod vp9;
mod vp9_source;
mod watch_questions;

pub use client::{LiveStream, SpanClient, WatchOptions};
pub use engine::{DebounceSpec, FilterEngine, FilterOptions, StreamEvent, WhereLoc};
pub use error::{ErrorCode, SpanError, Result};
pub use protocol::{
    Answer, CreateStreamResponse, FrameResult, Heatmap, Kind, Point, Question, Rect, StreamConfig,
    StreamState, StreamStatus, Value, DEFAULT_BASE_URL, DEFAULT_MODEL,
};
pub use vp9::{is_vp9_keyframe, parse_vp9_header, Vp9FrameInfo};
pub use vp9_source::{Vp9Backend, Vp9Source, Vp9SourceOptions};

#[cfg(test)]
fn shared_spec_dir(suite: &str) -> Option<std::path::PathBuf> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    // A standalone Cargo archive cannot include the repository-level fixtures.
    if root.join("Cargo.toml.orig").is_file() {
        eprintln!("spec/{suite} conformance requires the Span repository");
        return None;
    }
    Some(root.join("../../tests/models/spec").join(suite))
}

#[cfg(test)]
#[path = "../../tests/support/vp9.rs"]
mod fixtures;
#[cfg(test)]
use vp9::V2Frame;
#[cfg(test)]
#[path = "../../tests/internal/integration_v2.rs"]
mod integration_v2;
#[cfg(test)]
#[path = "../../tests/internal/protocol_conformance.rs"]
mod protocol_conformance;
#[cfg(test)]
#[path = "../../tests/internal/spec_conformance.rs"]
mod spec_conformance;
