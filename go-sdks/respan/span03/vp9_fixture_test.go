package span03_test

// SyntheticVP9Keyframe constructs a minimal valid VP9 profile 0 keyframe for tests.
func SyntheticVP9Keyframe(width, height uint16, extra []byte) []byte {
	var bits []uint8
	pushBits := func(val uint32, count int) {
		for i := count - 1; i >= 0; i-- {
			bits = append(bits, uint8((val>>uint(i))&1))
		}
	}

	pushBits(0b10, 2) // frame_marker = 2
	pushBits(0, 2)    // profile = 0
	pushBits(0, 1)    // show_existing_frame = 0
	pushBits(0, 1)    // frame_type = 0 (keyframe)
	pushBits(1, 1)    // show_frame = 1
	pushBits(0, 1)    // error_resilient = 0
	pushBits(0x49, 8)
	pushBits(0x83, 8)
	pushBits(0x42, 8)
	pushBits(0, 3) // color_space = 0
	pushBits(0, 1) // color_range = 0
	var wMinus1, hMinus1 uint32
	if width > 0 {
		wMinus1 = uint32(width - 1)
	}
	if height > 0 {
		hMinus1 = uint32(height - 1)
	}
	pushBits(wMinus1, 16)
	pushBits(hMinus1, 16)

	numBytes := (len(bits) + 7) / 8
	out := make([]byte, numBytes, numBytes+len(extra))
	for i, bit := range bits {
		if bit != 0 {
			out[i/8] |= 1 << uint(7-(i%8))
		}
	}
	out = append(out, extra...)
	return out
}

// SyntheticVP9Delta constructs a minimal valid VP9 profile 0 delta (inter) frame for tests.
func SyntheticVP9Delta(extra []byte) []byte {
	out := make([]byte, 3, 3+len(extra))
	out[0] = 0x86
	out = append(out, extra...)
	return out
}
