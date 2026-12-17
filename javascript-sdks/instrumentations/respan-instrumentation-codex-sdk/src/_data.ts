import { types } from "node:util";
import { safeJsonStringify, toJsonable } from "@respan/respan-sdk";
export type Row = Record<string, unknown>;
export function data(value: unknown, key: string): unknown {
  if (!value || typeof value !== "object" || types.isProxy(value))
    return undefined;
  const descriptor = Object.getOwnPropertyDescriptor(value, key);
  return descriptor && "value" in descriptor ? descriptor.value : undefined;
}
export function primitive(value: unknown): value is string | number | boolean {
  return (
    typeof value === "string" ||
    typeof value === "boolean" ||
    (typeof value === "number" && Number.isFinite(value))
  );
}
export function record(value: unknown): value is Row {
  return Boolean(
    value &&
    typeof value === "object" &&
    !Array.isArray(value) &&
    !types.isProxy(value),
  );
}
export function snapshot(value: unknown): unknown {
  if (value === undefined) return undefined;
  return toJsonable(value);
}
export function json(value: unknown): string {
  return safeJsonStringify(value);
}
