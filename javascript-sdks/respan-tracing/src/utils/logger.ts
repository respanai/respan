import type { RespanOptions } from "../types/clientTypes.js";

export type RespanLogLevel = NonNullable<RespanOptions["logLevel"]>;

const LOG_LEVEL_PRIORITY: Record<RespanLogLevel, number> = {
  debug: 0,
  info: 1,
  warn: 2,
  error: 3,
};

let currentLogLevel: RespanLogLevel = "error";

export function setLogLevel(level?: RespanLogLevel): void {
  if (level && level in LOG_LEVEL_PRIORITY) {
    currentLogLevel = level;
    return;
  }
  currentLogLevel = "error";
}

export function getLogLevel(): RespanLogLevel {
  return currentLogLevel;
}

export function isDebugLoggingEnabled(): boolean {
  return LOG_LEVEL_PRIORITY[currentLogLevel] <= LOG_LEVEL_PRIORITY.debug;
}

export function debugLog(...args: unknown[]): void {
  if (isDebugLoggingEnabled()) {
    console.debug(...args);
  }
}
