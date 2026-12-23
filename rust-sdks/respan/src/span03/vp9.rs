//! VP9 uncompressed header inspection and Span-03 protocol v2 binary framing (`seq:u64 | t_ms:u64 | data`).

use serde::{Deserialize, Serialize};

use crate::span03::error::{SpanError, Result};

/// Size of the Span-03 protocol v2 binary WebSocket frame header (sequence and elapsed milliseconds).
pub const FRAME_HEADER_BYTES: usize = 16;

/// Maximum single VP9 frame payload size (1 MiB).
pub const MAX_VP9_FRAME_BYTES: usize = 1024 * 1024;

/// Parsed metadata from a raw VP9 frame's uncompressed header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Vp9FrameInfo {
    pub profile: u8,
    pub is_keyframe: bool,
    pub show_frame: bool,
    pub width: Option<u32>,
    pub height: Option<u32>,
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bits(&mut self, count: usize) -> Option<u32> {
        if count == 0 {
            return Some(0);
        }
        if self.bit_pos + count > self.data.len() * 8 {
            return None;
        }
        let mut out: u32 = 0;
        for _ in 0..count {
            let byte = self.data[self.bit_pos / 8];
            let shift = 7 - (self.bit_pos % 8);
            out = (out << 1) | u32::from((byte >> shift) & 1);
            self.bit_pos += 1;
        }
        Some(out)
    }

    fn read_bit(&mut self) -> Option<u8> {
        self.read_bits(1).map(|v| v as u8)
    }
}

/// Inspect a raw VP9 frame (no WebM/IVF container) and extract keyframe/profile/size metadata.
///
/// Validates VP9 bitstream syntax (`frame_marker == 2`, valid profile, and for keyframes the
/// mandatory 3-byte sync code `0x49 0x83 0x42`).
pub fn parse_vp9_header(bytes: &[u8]) -> Result<Vp9FrameInfo> {
    if bytes.is_empty() {
        return Err(SpanError::InvalidVp9("empty VP9 frame".to_string()));
    }
    if bytes.len() > MAX_VP9_FRAME_BYTES {
        return Err(SpanError::InvalidVp9(format!(
            "VP9 frame exceeds {} bytes (got {})",
            MAX_VP9_FRAME_BYTES,
            bytes.len()
        )));
    }
    let mut r = BitReader::new(bytes);
    let frame_marker = r.read_bits(2).ok_vp9("truncated frame_marker")?;
    if frame_marker != 2 {
        return Err(SpanError::InvalidVp9(format!(
            "invalid VP9 frame_marker {frame_marker} (expected 2)"
        )));
    }
    let profile_low = r.read_bit().ok_vp9("truncated profile")?;
    let profile_high = r.read_bit().ok_vp9("truncated profile")?;
    let profile = (profile_high << 1) | profile_low;
    if profile == 3 {
        let reserved = r.read_bit().ok_vp9("truncated profile reserved bit")?;
        if reserved != 0 {
            return Err(SpanError::InvalidVp9(
                "invalid VP9 profile 3 reserved bit".to_string(),
            ));
        }
    }

    let show_existing_frame = r.read_bit().ok_vp9("truncated show_existing_frame")?;
    if show_existing_frame == 1 {
        return Ok(Vp9FrameInfo {
            profile,
            is_keyframe: false,
            show_frame: true,
            width: None,
            height: None,
        });
    }

    let frame_type = r.read_bit().ok_vp9("truncated frame_type")?;
    let show_frame = r.read_bit().ok_vp9("truncated show_frame")? == 1;
    let _error_resilient = r.read_bit().ok_vp9("truncated error_resilient")?;

    let is_keyframe = frame_type == 0;
    if !is_keyframe {
        return Ok(Vp9FrameInfo {
            profile,
            is_keyframe: false,
            show_frame,
            width: None,
            height: None,
        });
    }

    // Keyframes carry sync code 0x49 0x83 0x42 immediately after error_resilient_mode
    // (bit 7 for profiles 0-2, bit 8 for profile 3; read bit-aligned per VP9 spec).
    let sync0 = r.read_bits(8).ok_vp9("truncated keyframe sync code")?;
    let sync1 = r.read_bits(8).ok_vp9("truncated keyframe sync code")?;
    let sync2 = r.read_bits(8).ok_vp9("truncated keyframe sync code")?;
    if [sync0, sync1, sync2] != [0x49, 0x83, 0x42] {
        return Err(SpanError::InvalidVp9(format!(
            "invalid VP9 keyframe sync code: {sync0:#04x} {sync1:#04x} {sync2:#04x}"
        )));
    }

    // Color config (VP9 spec section 6.2.2) before frame_size.
    if profile >= 2 {
        let _ten_or_twelve_bit = r.read_bit().ok_vp9("truncated bit_depth")?;
    }
    let color_space = r.read_bits(3).ok_vp9("truncated color_space")?;
    if color_space != 7 {
        // CS_RGB == 7
        let _color_range = r.read_bit().ok_vp9("truncated color_range")?;
        if profile == 1 || profile == 3 {
            let _subsampling_x = r.read_bit().ok_vp9("truncated subsampling_x")?;
            let _subsampling_y = r.read_bit().ok_vp9("truncated subsampling_y")?;
            let _reserved_zero = r.read_bit().ok_vp9("truncated color_config reserved bit")?;
        }
    } else if profile == 1 || profile == 3 {
        let _reserved_zero = r.read_bit().ok_vp9("truncated color_config reserved bit")?;
    }

    // frame_size(): 16-bit (width - 1), 16-bit (height - 1).
    let width = Some(r.read_bits(16).ok_vp9("truncated frame width")? + 1);
    let height = Some(r.read_bits(16).ok_vp9("truncated frame height")? + 1);

    Ok(Vp9FrameInfo {
        profile,
        is_keyframe: true,
        show_frame,
        width,
        height,
    })
}

/// Convenience helper: returns `true` iff `bytes` is a valid VP9 keyframe.
pub fn is_vp9_keyframe(bytes: &[u8]) -> Result<bool> {
    Ok(parse_vp9_header(bytes)?.is_keyframe)
}

pub(crate) fn pack_vp9(seq: u64, vp9_bytes: &[u8], t_ms: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(FRAME_HEADER_BYTES + vp9_bytes.len());
    out.extend_from_slice(&seq.to_be_bytes());
    out.extend_from_slice(&t_ms.to_be_bytes());
    out.extend_from_slice(vp9_bytes);
    out
}

// Allow `?` on Option inside parse_vp9_header via local helper trait.
trait OptionExt<T> {
    fn ok_vp9(self, msg: &str) -> Result<T>;
}

impl<T> OptionExt<T> for Option<T> {
    fn ok_vp9(self, msg: &str) -> Result<T> {
        self.ok_or_else(|| SpanError::InvalidVp9(msg.to_string()))
    }
}

#[cfg(test)]
#[path = "../../tests/internal/wire.rs"]
mod wire;
#[cfg(test)]
pub(crate) use wire::*;
