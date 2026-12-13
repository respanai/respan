import { context, Context, createContextKey } from "@opentelemetry/api";
import {
  CONTEXT_KEY_ALLOW_TRACE_CONTENT,
  SpanAttributes,
} from "@traceloop/ai-semantic-conventions";
import { RespanParams } from "@respan/respan-sdk";

/**
 * Context Keys: Type-safe identifiers for storing values in OpenTelemetry context
 *
 * Why context keys are needed:
 * 1. Type safety - prevents runtime errors from typos in key names
 * 2. Namespace isolation - prevents key collisions between different libraries
 * 3. Hierarchical data flow - allows parent spans to pass data to child spans
 * 4. Cross-cutting concerns - enables data to flow across async boundaries
 */

// Stores the name of the current workflow (top-level operation)
export const WORKFLOW_NAME_KEY = createContextKey(
  SpanAttributes.TRACELOOP_WORKFLOW_NAME
);

// Stores the hierarchical path of the current entity (e.g., "workflow.task.subtask")
export const ENTITY_NAME_KEY = createContextKey(
  SpanAttributes.TRACELOOP_ENTITY_NAME
);

// Stores custom properties for associating related spans
export const ASSOCIATION_PROPERTIES_KEY = createContextKey(
  SpanAttributes.TRACELOOP_ASSOCIATION_PROPERTIES
);

/**
 * Retrieves the current entity path from the active context.
 * This builds the hierarchical path like "workflow.task.subtask".
 *
 * @param ctx - The context to read from (defaults to current active context)
 * @returns The entity path string or undefined if not set
 */
export const getEntityPath = (ctx = context.active()): string | undefined => {
  // First check for full entity name (set by TOOL/TASK spans)
  const entityName = ctx.getValue(ENTITY_NAME_KEY) as string | undefined;
  if (entityName) {
    return entityName;
  }
  
  // Fall back to workflow name (set by WORKFLOW/AGENT spans)
  const workflowName = ctx.getValue(WORKFLOW_NAME_KEY) as string | undefined;
  return workflowName;
};

// Stores propagated Respan attributes (customer_identifier, thread_identifier, etc.)
// These are merged onto every span created within the context scope.
export const PROPAGATED_ATTRIBUTES_KEY = createContextKey(
  "respan.propagated_attributes"
);

/**
 * Get propagated attributes from the given context.
 */
export const getPropagatedAttributes = (
  ctx: Context = context.active()
): Partial<RespanParams> | undefined => {
  return ctx.getValue(PROPAGATED_ATTRIBUTES_KEY) as
    | Partial<RespanParams>
    | undefined;
};

/**
 * Determines whether trace content (input/output data) should be captured.
 * This can be controlled via environment variable for security/privacy.
 *
 * @returns true if traces should include content, false otherwise
 */
const TRACE_CONTENT_ENV_VARS = ["TRACELOOP_TRACE_CONTENT", "RESPAN_TRACE_CONTENT"];
const TRACE_CONTENT_OFF_VALUES = new Set(["0", "false", "no", "off"]);

export const shouldSendTraces = (ctx: Context = context.active()): boolean => {
  if (ctx.getValue(CONTEXT_KEY_ALLOW_TRACE_CONTENT) === false) {
    return false;
  }
  return TRACE_CONTENT_ENV_VARS.every(
    (name) =>
      !TRACE_CONTENT_OFF_VALUES.has((process.env[name] ?? "").trim().toLowerCase())
  );
}; 