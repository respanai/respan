package span03

// The images a stream sent and has no answer for yet, kept to resend after a reconnect.
//
// Results come in input order, so a result naming client_seq k answers every image up to
// k: an earlier image with no result of its own was dropped. A reattach names the oldest
// image kept as image_base and resends the kept images in order; the gateway skips the
// ones it already received and encodes the ones lost with the old socket. Shared cases:
// spec/protocol/image_resend.json.

const (
	maxResendImages = 256
	maxResendBytes  = 32 * 1024 * 1024
)

type keptImage struct {
	index uint64
	image []byte
}

type imageResend struct {
	maxImages, maxBytes int
	kept                []keptImage
	keptBytes           int
	sent, answered      uint64
}

func newImageResend(maxImages, maxBytes int) imageResend {
	return imageResend{maxImages: maxImages, maxBytes: maxBytes}
}

// recordSent keeps an image about to be written; past the limits the oldest go, never the newest.
func (r *imageResend) recordSent(image []byte) {
	r.kept = append(r.kept, keptImage{index: r.sent, image: image})
	r.keptBytes += len(image)
	r.sent++
	for len(r.kept) > 1 && (len(r.kept) > r.maxImages || r.keptBytes > r.maxBytes) {
		r.dropOldest()
	}
}

func (r *imageResend) dropOldest() {
	r.keptBytes -= len(r.kept[0].image)
	r.kept[0] = keptImage{}
	r.kept = r.kept[1:]
}

// answer records a result for image clientSeq. False for a duplicate of one answered.
func (r *imageResend) answer(clientSeq uint64) bool {
	if clientSeq < r.answered {
		return false
	}
	r.answered = clientSeq + 1
	for len(r.kept) > 0 && r.kept[0].index <= clientSeq {
		r.dropOldest()
	}
	return true
}

// imageBase is the index the next socket's first image has: nil on a stream that sent none.
func (r *imageResend) imageBase() *uint64 {
	if r.sent == 0 {
		return nil
	}
	base := r.sent
	if len(r.kept) > 0 {
		base = r.kept[0].index
	}
	return &base
}

// unanswered returns the kept images, oldest first: resent before any new image.
func (r *imageResend) unanswered() [][]byte {
	out := make([][]byte, len(r.kept))
	for i, k := range r.kept {
		out[i] = k.image
	}
	return out
}
