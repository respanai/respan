use super::*;
/// Encode a Span-03 protocol v2 binary WebSocket frame: 16-byte big-endian header followed by VP9 bytes.
pub fn encode_v2_frame(seq: u64, vp9_bytes: &[u8]) -> Result<Vec<u8>> {
    encode_v2_frame_at(seq, vp9_bytes, 0)
}

/// Encode using the original stream-relative timestamp in milliseconds.
pub fn encode_v2_frame_at(seq: u64, vp9_bytes: &[u8], t_ms: u64) -> Result<Vec<u8>> {
    parse_vp9_header(vp9_bytes)?;
    Ok(pack_vp9(seq, vp9_bytes, t_ms))
}

/// A validated VP9 payload borrowed from a v2 wire message.
#[derive(Debug, PartialEq, Eq)]
pub struct V2Frame<'a> {
    pub seq: u64,
    pub t_ms: u64,
    pub vp9: &'a [u8],
}

pub fn decode_v2_frame(payload: &[u8]) -> Result<V2Frame<'_>> {
    if payload.len() <= FRAME_HEADER_BYTES {
        return Err(SpanError::InvalidVp9(format!(
            "binary frame too short ({} bytes; expected > 16)",
            payload.len()
        )));
    }
    let seq = u64::from_be_bytes(payload[..8].try_into().unwrap());
    let t_ms = u64::from_be_bytes(payload[8..16].try_into().unwrap());
    let vp9 = &payload[FRAME_HEADER_BYTES..];
    parse_vp9_header(vp9)?;
    Ok(V2Frame { seq, t_ms, vp9 })
}
