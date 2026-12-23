package span03

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

// Sentinel errors returned by the Span SDK.
var (
	ErrClosed          = errors.New("span03: stream closed")
	ErrInvalidVP9      = errors.New("span03: invalid VP9 frame")
	ErrInvalidConfig   = errors.New("span03: invalid configuration")
	ErrTransport       = errors.New("span03: transport error")
	ErrProtocol        = errors.New("span03: protocol error")
	ErrReplayExhausted = fmt.Errorf("%w: VP9 replay history exhausted", ErrTransport)
	ErrResultOverflow  = errors.New("span03: unread results were evicted")
	ErrQueueFull       = errors.New("span03: outbound queue full")
	ErrFrameSkipped    = errors.New("span03: frame skipped by max_fps pacing")
)

// ErrorType is the canonical cross-SDK error category defined in spec/protocol/http_errors.json.
type ErrorType string

const (
	ErrorTypeInvalidRequest ErrorType = "invalid_request"
	ErrorTypeAuth           ErrorType = "auth"
	ErrorTypeOutOfCredits   ErrorType = "out_of_credits"
	ErrorTypeNotFound       ErrorType = "not_found"
	ErrorTypeConflict       ErrorType = "conflict"
	ErrorTypeRateLimited    ErrorType = "rate_limited"
	ErrorTypeServerError    ErrorType = "server_error"
	ErrorTypeProtocol       ErrorType = "protocol_error"
	ErrorTypeTransport      ErrorType = "transport"
	ErrorTypeUnknown        ErrorType = "unknown"
)

// IsHTTPRetryStatus reports whether status is retryable per spec/protocol/state_machine.json.
func IsHTTPRetryStatus(status int) bool {
	switch status {
	case 429, 500, 502, 503, 504:
		return true
	default:
		return false
	}
}

// classifyHTTPError maps an HTTP status and optional body error code to the canonical
// (ErrorType, retryable) pair defined in spec/protocol/http_errors.json.
func classifyHTTPError(status int, bodyCode string) (ErrorType, bool) {
	switch status {
	case 400, 422:
		return ErrorTypeInvalidRequest, false
	case 401, 403:
		return ErrorTypeAuth, false
	case 402:
		return ErrorTypeOutOfCredits, false
	case 404:
		return ErrorTypeNotFound, false
	case 409:
		return ErrorTypeConflict, false
	case 429:
		return ErrorTypeRateLimited, true
	case 500, 502, 503, 504:
		return ErrorTypeServerError, true
	}
	if status >= 500 && status <= 599 {
		return ErrorTypeServerError, false
	}
	switch errorCodeFromAPICode(bodyCode, 0) {
	case ErrorCodeBadRequest, ErrorCodeUnknownModel:
		return ErrorTypeInvalidRequest, false
	case ErrorCodeUnauthorized:
		return ErrorTypeAuth, false
	case ErrorCodeOutOfCredits:
		return ErrorTypeOutOfCredits, false
	case ErrorCodeNotFound:
		return ErrorTypeNotFound, false
	case ErrorCodeAlreadyAttached:
		return ErrorTypeConflict, false
	case ErrorCodeBadFrame:
		return ErrorTypeProtocol, false
	case ErrorCodeNoRoom:
		return ErrorTypeRateLimited, true
	case ErrorCodeServer:
		return ErrorTypeServerError, true
	default:
		return ErrorTypeUnknown, false
	}
}

// ErrorCode represents canonical error codes returned by the Span-03 v2 controller or client transport.
type ErrorCode string

const (
	ErrorCodeUnauthorized    ErrorCode = "unauthorized"
	ErrorCodeNotFound        ErrorCode = "not_found"
	ErrorCodeNoRoom          ErrorCode = "no_room"
	ErrorCodeUnknownModel    ErrorCode = "unknown_model"
	ErrorCodeOutOfCredits    ErrorCode = "out_of_credits"
	ErrorCodeAlreadyAttached ErrorCode = "already_attached"
	ErrorCodeBadFrame        ErrorCode = "bad_frame"
	ErrorCodeBadRequest      ErrorCode = "bad_request"
	ErrorCodeTransport       ErrorCode = "transport"
	ErrorCodeServer          ErrorCode = "server"
)

// errorCodeFromAPICode maps a wire API error code string and optional HTTP status to an ErrorCode.
func errorCodeFromAPICode(code string, status int) ErrorCode {
	switch code {
	case "unauthorized", "forbidden":
		return ErrorCodeUnauthorized
	case "not_found", "no_such_stream", "unknown_stream":
		return ErrorCodeNotFound
	case "no_room", "too_many_streams", "capacity_exceeded", "rate_limited":
		return ErrorCodeNoRoom
	case "unknown_model":
		return ErrorCodeUnknownModel
	case "out_of_credits":
		return ErrorCodeOutOfCredits
	case "already_attached", "conflict":
		return ErrorCodeAlreadyAttached
	case "bad_frame", "seq_gap":
		return ErrorCodeBadFrame
	case "bad_request", "invalid_request", "validation_error":
		return ErrorCodeBadRequest
	case "internal_error", "bad_gateway", "service_unavailable", "gateway_timeout", "server_error":
		return ErrorCodeServer
	case "":
		switch {
		case status == 401 || status == 403:
			return ErrorCodeUnauthorized
		case status == 404:
			return ErrorCodeNotFound
		case status == 409:
			return ErrorCodeAlreadyAttached
		case status == 429:
			return ErrorCodeNoRoom
		case status == 402:
			return ErrorCodeOutOfCredits
		case status == 400 || status == 422:
			return ErrorCodeBadRequest
		case status >= 500:
			return ErrorCodeServer
		default:
			return ErrorCode("unknown")
		}
	default:
		return ErrorCode(code)
	}
}

// APIError represents an error returned by the Span HTTP API or WebSocket close code.
type APIError struct {
	Status    int
	WSCode    int
	Code      ErrorCode
	Type      ErrorType
	Message   string
	retryable bool
}

// Retryable reports whether this APIError is transient and eligible for retry.
func (e *APIError) Retryable() bool {
	return e.retryable
}

func (e *APIError) Error() string {
	if e.Status != 0 {
		return fmt.Sprintf("span03 API error [%d %s]: %s", e.Status, e.Code, e.Message)
	}
	if e.WSCode != 0 {
		return fmt.Sprintf("span03 WS error [%d %s]: %s", e.WSCode, e.Code, e.Message)
	}
	return fmt.Sprintf("span03 API error [%s]: %s", e.Code, e.Message)
}

// parseHTTPError parses both v2 flat error bodies ({"error":"no_room","message":"..."})
// and nested legacy error envelopes ({"error":{"code":"...","message":"..."}}).
func parseHTTPError(status int, body string) *APIError {
	var raw struct {
		Error   json.RawMessage `json:"error"`
		Message string          `json:"message"`
	}
	if err := json.Unmarshal([]byte(body), &raw); err == nil && len(raw.Error) > 0 {
		var codeStr string
		if err := json.Unmarshal(raw.Error, &codeStr); err == nil {
			msg := raw.Message
			if msg == "" {
				msg = codeStr
			}
			errType, retryable := classifyHTTPError(status, codeStr)
			return &APIError{
				Status:    status,
				Code:      errorCodeFromAPICode(codeStr, status),
				Type:      errType,
				Message:   msg,
				retryable: retryable,
			}
		}
		var nested struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		}
		if err := json.Unmarshal(raw.Error, &nested); err == nil {
			msg := nested.Message
			if msg == "" {
				msg = body
			}
			errType, retryable := classifyHTTPError(status, nested.Code)
			return &APIError{
				Status:    status,
				Code:      errorCodeFromAPICode(nested.Code, status),
				Type:      errType,
				Message:   msg,
				retryable: retryable,
			}
		}
	}
	trimmed := strings.TrimSpace(body)
	if trimmed == "" {
		trimmed = fmt.Sprintf("HTTP %d", status)
	} else if len(trimmed) > 300 {
		trimmed = trimmed[:300]
	}
	errType, retryable := classifyHTTPError(status, "")
	return &APIError{
		Status:    status,
		Code:      errorCodeFromAPICode("", status),
		Type:      errType,
		Message:   trimmed,
		retryable: retryable,
	}
}
