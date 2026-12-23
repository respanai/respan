from __future__ import annotations


class SpanError(Exception):
    """Error raised by the Span-03 protocol v2 client, VP9 parser, or media pipeline."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "error",
        status: int | None = None,
        retryable: bool = False,
        error_type: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.retryable = retryable
        self.error_type = error_type or code
        self.retry_after = retry_after
