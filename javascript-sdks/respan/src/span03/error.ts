export class SpanError extends Error {
  readonly code: string;
  readonly status?: number;
  readonly retryable: boolean;
  readonly bodyCode?: string;

  constructor(
    message: string,
    code = "error",
    status?: number,
    retryable = false,
    bodyCode?: string,
  ) {
    super(message);
    this.name = "SpanError";
    this.code = code;
    this.status = status;
    this.retryable = retryable;
    this.bodyCode = bodyCode;
  }
}
