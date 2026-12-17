import { safeJsonStringify, toJsonable } from "@respan/respan-sdk";
import { own } from "./_privacy.js";
import type { McpClientMethod, OperationConfig } from "./_constants.js";

/** Snapshot data properties without invoking application getters or toJSON. */
export function toSerializableValue(value: unknown): unknown {
  if (value === undefined) return undefined;
  return toJsonable(value);
}
export function safeJson(value: unknown): string {
  return safeJsonStringify(value);
}
function firstObjectArg(args: unknown[]): Record<string, unknown> {
  const arg = args[0];
  return arg && typeof arg === "object" && !Array.isArray(arg)
    ? (arg as Record<string, unknown>)
    : {};
}
export function resolveClientEntityName(
  methodName: McpClientMethod,
  args: unknown[],
  config: OperationConfig,
): string {
  const params = firstObjectArg(args);
  const name = own(params, methodName === "readResource" ? "uri" : "name");
  return ["callTool", "getPrompt", "readResource"].includes(methodName) &&
    typeof name === "string" &&
    name
    ? name
    : config.entityName;
}
export function resolveClientSpanName(
  methodName: McpClientMethod,
  entityName: string,
  config: OperationConfig,
): string {
  return methodName === "callTool"
    ? `mcp.tool.${entityName}`
    : methodName === "getPrompt"
      ? `mcp.prompt.${entityName}`
      : config.spanName;
}
export function clientMethodInput(
  methodName: McpClientMethod,
  args: unknown[],
): Record<string, unknown> {
  if (methodName === "connect")
    return { method: methodName, transport: "Transport" };
  const params = firstObjectArg(args);
  if (methodName === "callTool" || methodName === "getPrompt")
    return { name: own(params, "name"), arguments: own(params, "arguments") };
  if (methodName === "readResource") return { uri: own(params, "uri") };
  return { method: methodName, params };
}
export function errorOutput(error: unknown): Record<string, string> {
  const message = own(error, "message");
  const name = own(error, "name");
  return {
    error: typeof name === "string" ? name : "Error",
    message:
      typeof message === "string"
        ? message
        : typeof error === "string"
          ? error
          : "MCP operation failed",
  };
}
export function findLastFunctionIndex(args: unknown[]): number {
  for (let i = args.length - 1; i >= 0; i--)
    if (typeof args[i] === "function") return i;
  return -1;
}
