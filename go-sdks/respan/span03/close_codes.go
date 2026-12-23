package span03

import "fmt"

// closeAction describes how the SDK must react to a Span-03 v2 WebSocket close code.
type closeAction string

const (
	closeActionCleanEnd      closeAction = "clean_end"
	closeActionReconnect     closeAction = "reconnect"
	closeActionFatalAuth     closeAction = "fatal_auth"
	closeActionFatalNotFound closeAction = "fatal_not_found"
	closeActionFatalConflict closeAction = "fatal_conflict"
	closeActionFatalProtocol closeAction = "fatal_protocol"
	closeActionFatalCredits  closeAction = "fatal_credits"
)

// Retryable reports whether the close action permits automatic reconnection.
func (a closeAction) Retryable() bool {
	return a == closeActionReconnect
}

type closeDisposition struct {
	action closeAction
	kind   ErrorType
	code   ErrorCode
}

func closePolicy(code int) closeDisposition {
	switch code {
	case 1000:
		return closeDisposition{closeActionCleanEnd, ErrorTypeUnknown, "ws_1000"}
	case 4001:
		return closeDisposition{closeActionFatalAuth, ErrorTypeAuth, ErrorCodeUnauthorized}
	case 4004:
		return closeDisposition{closeActionFatalNotFound, ErrorTypeNotFound, ErrorCodeNotFound}
	case 4009:
		return closeDisposition{closeActionFatalConflict, ErrorTypeConflict, ErrorCodeAlreadyAttached}
	case 4400:
		return closeDisposition{closeActionFatalProtocol, ErrorTypeProtocol, ErrorCodeBadFrame}
	case 4402:
		return closeDisposition{closeActionFatalCredits, ErrorTypeOutOfCredits, ErrorCodeOutOfCredits}
	case 4029, 4408, 4413, 4503:
		return closeDisposition{closeActionFatalProtocol, ErrorTypeProtocol, ErrorCode(fmt.Sprintf("ws_%d", code))}
	default:
		return closeDisposition{closeActionReconnect, ErrorTypeTransport, ErrorCodeTransport}
	}
}

func classifyCloseCode(code int) closeAction { return closePolicy(code).action }
