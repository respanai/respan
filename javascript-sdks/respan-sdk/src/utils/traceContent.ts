import { context, createContextKey, type Context } from "@opentelemetry/api";

export const ALLOW_TRACE_CONTENT_CONTEXT_KEY = createContextKey(
  "allow_trace_content",
);

const TRACE_CONTENT_DISABLED_VALUES = new Set(["0", "false", "no", "off"]);

function isTraceContentEnvValueDisabled(value: string | undefined): boolean {
  if (typeof value !== "string") {
    return false;
  }
  return TRACE_CONTENT_DISABLED_VALUES.has(value.trim().toLowerCase());
}

export function isTraceContentDisabledByEnv(): boolean {
  const env = typeof process !== "undefined" ? process.env : undefined;
  if (!env) {
    return false;
  }
  return (
    isTraceContentEnvValueDisabled(env.RESPAN_TRACE_CONTENT) ||
    isTraceContentEnvValueDisabled(env.TRACELOOP_TRACE_CONTENT)
  );
}

export interface ShouldCaptureTraceContentOptions {
  traceContent?: boolean;
  context?: Context;
}

export function shouldCaptureTraceContent(
  options?: ShouldCaptureTraceContentOptions,
): boolean {
  if (isTraceContentDisabledByEnv()) {
    return false;
  }
  const activeContext = options?.context ?? context.active();
  if (activeContext?.getValue(ALLOW_TRACE_CONTENT_CONTEXT_KEY) === false) {
    return false;
  }
  if (options?.traceContent === false) {
    return false;
  }
  return true;
}
