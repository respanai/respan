/// Helper for unit tests / synthetic keyframe generation (minimal valid VP9 profile 0 keyframe).
pub fn synthetic_vp9_keyframe(width: u16, height: u16, extra: &[u8]) -> Vec<u8> {
    // Bits:
    // frame_marker = 10 (2b)
    // profile_low = 0, profile_high = 0 (2b)
    // show_existing_frame = 0 (1b)
    // frame_type = 0 (keyframe, 1b)
    // show_frame = 1 (1b)
    // error_resilient = 0 (1b)
    // => first byte = 0b1000_0010 = 0x82
    // Next 3 bytes (byte-aligned because 8 bits written!): sync code 0x49 0x83 0x42
    // Next: color_space = 000 (3b), color_range = 0 (1b)
    // Then 16-bit (width - 1), 16-bit (height - 1)
    let mut bits: Vec<u8> = Vec::new();
    let push_bits = |buf: &mut Vec<u8>, val: u32, count: usize| {
        for i in (0..count).rev() {
            buf.push(((val >> i) & 1) as u8);
        }
    };
    push_bits(&mut bits, 0b10, 2); // frame_marker = 2
    push_bits(&mut bits, 0, 2); // profile 0
    push_bits(&mut bits, 0, 1); // show_existing_frame = 0
    push_bits(&mut bits, 0, 1); // frame_type = 0 (keyframe)
    push_bits(&mut bits, 1, 1); // show_frame = 1
    push_bits(&mut bits, 0, 1); // error_resilient = 0
    push_bits(&mut bits, 0x49, 8);
    push_bits(&mut bits, 0x83, 8);
    push_bits(&mut bits, 0x42, 8);
    push_bits(&mut bits, 0, 3); // color_space = 0
    push_bits(&mut bits, 0, 1); // color_range = 0
    push_bits(&mut bits, u32::from(width.saturating_sub(1)), 16);
    push_bits(&mut bits, u32::from(height.saturating_sub(1)), 16);

    let mut bytes = Vec::with_capacity(bits.len().div_ceil(8) + extra.len());
    for chunk in bits.chunks(8) {
        let mut b = 0u8;
        for (idx, &bit) in chunk.iter().enumerate() {
            b |= bit << (7 - idx);
        }
        bytes.push(b);
    }
    bytes.extend_from_slice(extra);
    bytes
}

/// Helper for unit tests: minimal valid VP9 profile 0 delta (inter) frame.
pub fn synthetic_vp9_delta(extra: &[u8]) -> Vec<u8> {
    // frame_marker = 10, profile = 00, show_existing = 0, frame_type = 1 (inter), show_frame = 1, err_res = 0
    // => 0b1000_0110 = 0x86
    let mut out = vec![0x86, 0x00, 0x00];
    out.extend_from_slice(extra);
    out
}
