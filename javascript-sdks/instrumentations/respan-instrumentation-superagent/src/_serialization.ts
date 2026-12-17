import { types } from "node:util";
import { safeJsonStringify as sdkSafeJsonStringify } from "@respan/respan-sdk";
import { data, snapshot } from "./_privacy.js";

export function serializeValue(value: unknown): unknown {
  if (
    value &&
    (typeof value === "object" || typeof value === "function") &&
    types.isProxy(value)
  ) {
    return undefined;
  }
  return snapshot(value);
}
export function safeJsonStringify(value: unknown): string {
  return sdkSafeJsonStringify(serializeValue(value));
}
export function normalizeCallInput(
  methodName: string,
  args: unknown[],
): Record<string, unknown> {
  const fields =
    methodName === "guard"
      ? ["input", "model", "systemPrompt", "fallbackModel", "chunkSize"]
      : methodName === "redact"
        ? ["input", "model", "entities", "rewrite", "fallbackModel"]
        : methodName === "scan"
          ? ["repo", "branch", "model", "fallbackModel"]
          : [];
  const options: Record<string, unknown> = {};
  for (const field of fields) {
    const value = data(args[0], field);
    if (value !== undefined) options[field] = serializeValue(value);
  }
  return methodName === "guard"
    ? { method: methodName, arguments: options }
    : { name: `superagent.${methodName}`, arguments: options };
}
export function extractModel(args: unknown[]): string | undefined {
  const value = data(args[0], "model");
  return typeof value === "string" && value.length ? value : undefined;
}
export function extractPrimaryInput(
  methodName: string,
  args: unknown[],
): unknown {
  return data(args[0], methodName === "scan" ? "repo" : "input");
}
export const getAttr = data;
