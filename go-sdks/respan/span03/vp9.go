package span03

import (
	"encoding/binary"
	"fmt"
)

// frameHeaderBytes is the size of the Span-03 protocol v2 binary WebSocket frame header
// (two big-endian uint64 fields, seq and t_ms).
const frameHeaderBytes = 16

// MaxVP9FrameBytes is the maximum permitted single VP9 frame payload size (1 MiB).
const MaxVP9FrameBytes = 1024 * 1024

// Vp9FrameInfo holds parsed metadata from a raw VP9 frame's uncompressed header.
type Vp9FrameInfo struct {
	Profile    uint8   `json:"profile"`
	IsKeyframe bool    `json:"is_keyframe"`
	ShowFrame  bool    `json:"show_frame"`
	Width      *uint32 `json:"width"`
	Height     *uint32 `json:"height"`
}

type bitReader struct {
	data   []byte
	bitPos int
}

func (r *bitReader) readBits(count int) (uint32, bool) {
	if count == 0 {
		return 0, true
	}
	if r.bitPos+count > len(r.data)*8 {
		return 0, false
	}
	var out uint32
	for i := 0; i < count; i++ {
		b := r.data[r.bitPos/8]
		shift := uint(7 - (r.bitPos % 8))
		out = (out << 1) | uint32((b>>shift)&1)
		r.bitPos++
	}
	return out, true
}

func (r *bitReader) readBit() (uint8, bool) {
	v, ok := r.readBits(1)
	return uint8(v), ok
}

func (r *bitReader) byteAlign() {
	if rem := r.bitPos % 8; rem != 0 {
		r.bitPos += 8 - rem
	}
}

// ParseVP9Header inspects a raw VP9 frame (no WebM/IVF container) and extracts
// keyframe, profile, and dimension metadata.
//
// It validates VP9 bitstream syntax (frame_marker == 2, valid profile, and for
// keyframes the mandatory 3-byte sync code 0x49 0x83 0x42).
func ParseVP9Header(data []byte) (Vp9FrameInfo, error) {
	if len(data) == 0 {
		return Vp9FrameInfo{}, fmt.Errorf("%w: empty VP9 frame", ErrInvalidVP9)
	}
	if len(data) > MaxVP9FrameBytes {
		return Vp9FrameInfo{}, fmt.Errorf("%w: VP9 frame exceeds %d bytes (got %d)", ErrInvalidVP9, MaxVP9FrameBytes, len(data))
	}

	r := bitReader{data: data}
	frameMarker, ok := r.readBits(2)
	if !ok {
		return Vp9FrameInfo{}, fmt.Errorf("%w: truncated frame_marker", ErrInvalidVP9)
	}
	if frameMarker != 2 {
		return Vp9FrameInfo{}, fmt.Errorf("%w: invalid VP9 frame_marker %d (expected 2)", ErrInvalidVP9, frameMarker)
	}

	profileLow, ok := r.readBit()
	if !ok {
		return Vp9FrameInfo{}, fmt.Errorf("%w: truncated profile", ErrInvalidVP9)
	}
	profileHigh, ok := r.readBit()
	if !ok {
		return Vp9FrameInfo{}, fmt.Errorf("%w: truncated profile", ErrInvalidVP9)
	}
	profile := (profileHigh << 1) | profileLow
	if profile == 3 {
		reserved, ok := r.readBit()
		if !ok {
			return Vp9FrameInfo{}, fmt.Errorf("%w: truncated profile reserved bit", ErrInvalidVP9)
		}
		if reserved != 0 {
			return Vp9FrameInfo{}, fmt.Errorf("%w: invalid VP9 profile 3 reserved bit", ErrInvalidVP9)
		}
	}

	showExistingFrame, ok := r.readBit()
	if !ok {
		return Vp9FrameInfo{}, fmt.Errorf("%w: truncated show_existing_frame", ErrInvalidVP9)
	}
	if showExistingFrame == 1 {
		return Vp9FrameInfo{
			Profile:    profile,
			IsKeyframe: false,
			ShowFrame:  true,
		}, nil
	}

	frameType, ok := r.readBit()
	if !ok {
		return Vp9FrameInfo{}, fmt.Errorf("%w: truncated frame_type", ErrInvalidVP9)
	}
	showFrameBit, ok := r.readBit()
	if !ok {
		return Vp9FrameInfo{}, fmt.Errorf("%w: truncated show_frame", ErrInvalidVP9)
	}
	showFrame := showFrameBit == 1
	if _, ok := r.readBit(); !ok {
		return Vp9FrameInfo{}, fmt.Errorf("%w: truncated error_resilient", ErrInvalidVP9)
	}

	isKeyframe := frameType == 0
	if !isKeyframe {
		return Vp9FrameInfo{
			Profile:    profile,
			IsKeyframe: false,
			ShowFrame:  showFrame,
		}, nil
	}

	// Keyframes carry sync code 0x49 0x83 0x42 immediately after error_resilient_mode.
	sync0, ok0 := r.readBits(8)
	sync1, ok1 := r.readBits(8)
	sync2, ok2 := r.readBits(8)
	if !ok0 || !ok1 || !ok2 {
		return Vp9FrameInfo{}, fmt.Errorf("%w: truncated keyframe sync code", ErrInvalidVP9)
	}
	if sync0 != 0x49 || sync1 != 0x83 || sync2 != 0x42 {
		return Vp9FrameInfo{}, fmt.Errorf("%w: invalid VP9 keyframe sync code: 0x%02x 0x%02x 0x%02x", ErrInvalidVP9, sync0, sync1, sync2)
	}

	// Color config (VP9 spec section 6.2.2) before frame_size.
	if profile >= 2 {
		if _, ok := r.readBit(); !ok {
			return Vp9FrameInfo{}, fmt.Errorf("%w: truncated bit_depth", ErrInvalidVP9)
		}
	}
	colorSpace, ok := r.readBits(3)
	if !ok {
		return Vp9FrameInfo{}, fmt.Errorf("%w: truncated color_space", ErrInvalidVP9)
	}
	if colorSpace != 7 {
		// CS_RGB == 7
		if _, ok := r.readBit(); !ok { // color_range
			return Vp9FrameInfo{}, fmt.Errorf("%w: truncated color_range", ErrInvalidVP9)
		}
		if profile == 1 || profile == 3 {
			if _, ok := r.readBit(); !ok { // subsampling_x
				return Vp9FrameInfo{}, fmt.Errorf("%w: truncated subsampling_x", ErrInvalidVP9)
			}
			if _, ok := r.readBit(); !ok { // subsampling_y
				return Vp9FrameInfo{}, fmt.Errorf("%w: truncated subsampling_y", ErrInvalidVP9)
			}
			if _, ok := r.readBit(); !ok { // reserved_zero
				return Vp9FrameInfo{}, fmt.Errorf("%w: truncated color reserved_zero", ErrInvalidVP9)
			}
		}
	} else if profile == 1 || profile == 3 {
		if _, ok := r.readBit(); !ok { // reserved_zero
			return Vp9FrameInfo{}, fmt.Errorf("%w: truncated color reserved_zero", ErrInvalidVP9)
		}
	}

	// frame_size(): 16-bit (width - 1), 16-bit (height - 1).
	w, ok := r.readBits(16)
	if !ok {
		return Vp9FrameInfo{}, fmt.Errorf("%w: truncated frame width", ErrInvalidVP9)
	}
	h, ok := r.readBits(16)
	if !ok {
		return Vp9FrameInfo{}, fmt.Errorf("%w: truncated frame height", ErrInvalidVP9)
	}
	wv := uint32(w + 1)
	hv := uint32(h + 1)
	widthPtr := &wv
	heightPtr := &hv
	r.byteAlign()

	return Vp9FrameInfo{
		Profile:    profile,
		IsKeyframe: true,
		ShowFrame:  showFrame,
		Width:      widthPtr,
		Height:     heightPtr,
	}, nil
}

// IsVP9Keyframe returns true iff data is a valid VP9 keyframe.
func IsVP9Keyframe(data []byte) (bool, error) {
	info, err := ParseVP9Header(data)
	if err != nil {
		return false, err
	}
	return info.IsKeyframe, nil
}

// packFrame receives a payload already validated by the replay buffer.
func packFrame(seq uint64, vp9 []byte, tMS uint64) []byte {
	out := make([]byte, frameHeaderBytes+len(vp9))
	binary.BigEndian.PutUint64(out[:8], seq)
	binary.BigEndian.PutUint64(out[8:16], tMS)
	copy(out[frameHeaderBytes:], vp9)
	return out
}
