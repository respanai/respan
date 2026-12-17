export const REDACTED_VALUE = "[REDACTED]";
export const DEFAULT_MAX_DEPTH = 16;
export const DEFAULT_MAX_NODES = 25_000;
export const DEFAULT_MAX_PROPERTIES = 1_000;
export const DEFAULT_MAX_ARRAY_LENGTH = 10_000;
export const DEFAULT_MAX_JSON_LENGTH = 1_000_000;

export interface SafeSerializeOptions {
  /** Maximum container nesting depth before emitting "<Object>" / "<Array>". Default: 16. */
  maxDepth?: number;
  /** Maximum total visited values across the graph (prevents DAG blowup / OOM). Default: 10000. */
  maxNodes?: number;
  /** Maximum own enumerable keys copied per plain object / Map / Set. Default: 1000. */
  maxProperties?: number;
  /** Maximum elements copied per array. Default: 2000. */
  maxArrayLength?: number;
  /** Optional cap on individual string values (disabled unless set). */
  maxStringLength?: number;
  /** Redact values for sensitive credential keys. Default: true. */
  redact?: boolean;
  /** Optional custom predicate for sensitive keys (combined with built-in detector). */
  isSensitiveKey?: (key: string) => boolean;
}

export interface SafeJsonStringifyOptions extends SafeSerializeOptions {
  /** Maximum output JSON string length. Default: 1_000_000. */
  maxLength?: number;
  /** Fallback string when input serializes to undefined or fails. Default: "null". */
  fallback?: string;
}

type IsProxyFn = (value: unknown) => boolean;

const detectProxy: IsProxyFn = (() => {
  try {
    const getBuiltinModule = (
      globalThis as { process?: { getBuiltinModule?: (id: string) => unknown } }
    ).process?.getBuiltinModule;
    const nodeUtil = getBuiltinModule?.("node:util") as
      | { types?: { isProxy?: IsProxyFn } }
      | undefined;
    if (typeof nodeUtil?.types?.isProxy === "function") {
      return nodeUtil.types.isProxy;
    }
  } catch {
    // Non-Node runtimes fall back to false.
  }
  return () => false;
})();

const EXACT_SENSITIVE_KEYS = new Set([
  "authorization",
  "proxy_authorization",
  "cookie",
  "set_cookie",
  "password",
  "passphrase",
  "secret",
  "token",
  "jwt",
  "apikey",
  "api_key",
  "bearer",
  "private_key",
  "secret_key",
  "client_secret",
  "access_token",
  "refresh_token",
  "id_token",
  "auth_token",
  "oauth_token",
  "github_token",
  "csrf_token",
  "xsrf_token",
  "session_token",
  "vault_token",
  "security_token",
  "private_token",
  "bearer_token",
  "subscription_key",
  "signing_key",
  "secret_access_key",
]);

const SENSITIVE_KEY_SUFFIX_RE =
  /(?:^|_)(api_key|apikey|secret|secret_key|private_key|secret_access_key|signing_key|subscription_key|password|passphrase|access_token|refresh_token|id_token|auth_token|oauth_token|csrf_token|xsrf_token|session_token|vault_token|security_token|private_token|bearer_token|github_token)$/;

export function isSensitiveKey(key: string): boolean {
  if (!key) {
    return false;
  }
  const normalized = key
    .replace(/([a-z0-9])([A-Z])/g, "$1_$2")
    .replace(/[-\s.]+/g, "_")
    .toLowerCase();
  return (
    EXACT_SENSITIVE_KEYS.has(normalized) ||
    SENSITIVE_KEY_SUFFIX_RE.test(normalized)
  );
}

export function isProxyValue(value: unknown): boolean {
  return detectProxy(value);
}

export function readDataProperty(value: unknown, key: PropertyKey): unknown {
  if (
    value === null ||
    value === undefined ||
    (typeof value !== "object" && typeof value !== "function") ||
    detectProxy(value)
  ) {
    return undefined;
  }
  try {
    const descriptor = Object.getOwnPropertyDescriptor(value, key);
    return descriptor && "value" in descriptor ? descriptor.value : undefined;
  } catch {
    return undefined;
  }
}

export function isPlainObject(
  value: unknown,
): value is Record<string, unknown> {
  if (!value || typeof value !== "object" || detectProxy(value)) {
    return false;
  }
  try {
    const proto = Object.getPrototypeOf(value);
    return proto === Object.prototype || proto === null;
  } catch {
    return false;
  }
}

function safeTypeName(proto: object | null): string {
  if (!proto) {
    return "Object";
  }
  const ctor = readDataProperty(proto, "constructor");
  if (typeof ctor === "function") {
    const name = readDataProperty(ctor, "name");
    if (typeof name === "string" && name) {
      return name;
    }
  }
  return "Object";
}

function truncateString(value: string, maxStringLength?: number): string {
  if (
    maxStringLength === undefined ||
    !Number.isFinite(maxStringLength) ||
    value.length <= maxStringLength
  ) {
    return value;
  }
  return `${value.slice(0, maxStringLength)}... [truncated]`;
}

function safeFormatUrl(value: URL): string {
  try {
    const hrefGetter = Object.getOwnPropertyDescriptor(
      URL.prototype,
      "href",
    )?.get;
    const rawHref = hrefGetter
      ? hrefGetter.call(value)
      : URL.prototype.toString.call(value);
    if (typeof rawHref !== "string") {
      return "<URL>";
    }
    const parsed = new URL(rawHref);
    if (parsed.username) {
      parsed.username = REDACTED_VALUE;
    }
    if (parsed.password) {
      parsed.password = REDACTED_VALUE;
    }
    for (const paramKey of Array.from(parsed.searchParams.keys())) {
      if (isSensitiveKey(paramKey)) {
        parsed.searchParams.set(paramKey, REDACTED_VALUE);
      }
    }
    return parsed.toString();
  } catch {
    return "<URL>";
  }
}

function safeFormatError(
  value: object,
  proto: object | null,
  maxStringLength?: number,
): Record<string, unknown> {
  const nameRaw =
    readDataProperty(value, "name") ?? readDataProperty(proto, "name");
  const name =
    typeof nameRaw === "string" && nameRaw ? nameRaw : safeTypeName(proto);
  const messageRaw = readDataProperty(value, "message");
  const out: Record<string, unknown> = { name };
  if (typeof messageRaw === "string") {
    out.message = truncateString(messageRaw, maxStringLength);
  }
  return out;
}

function isErrorPrototype(proto: object | null): boolean {
  let current = proto;
  let steps = 0;
  while (current && steps < 16) {
    if (current === Error.prototype) {
      return true;
    }
    current = Object.getPrototypeOf(current);
    steps += 1;
  }
  return false;
}

interface TraversalConfig {
  maxDepth: number;
  maxNodes: number;
  maxProperties: number;
  maxArrayLength: number;
  maxStringLength?: number;
  redact: boolean;
  customSensitiveKey?: (key: string) => boolean;
  seen: WeakSet<object>;
  nodes: number;
}

function keyIsSensitive(key: string, config: TraversalConfig): boolean {
  if (!config.redact) {
    return false;
  }
  return (
    isSensitiveKey(key) ||
    (config.customSensitiveKey !== undefined && config.customSensitiveKey(key))
  );
}

function serializeInner(
  value: unknown,
  depth: number,
  config: TraversalConfig,
): unknown {
  if (value === null) {
    return null;
  }
  if (value === undefined) {
    return undefined;
  }
  if (typeof value === "boolean") {
    return value;
  }
  if (typeof value === "string") {
    return truncateString(value, config.maxStringLength);
  }
  if (typeof value === "number") {
    return Number.isFinite(value) ? value : String(value);
  }
  if (typeof value === "bigint") {
    return value.toString();
  }
  if (typeof value === "symbol" || typeof value === "function") {
    return undefined;
  }
  if (typeof value !== "object") {
    return String(value);
  }
  if (detectProxy(value)) {
    return "<Proxy>";
  }

  let proto: object | null;
  try {
    proto = Object.getPrototypeOf(value);
  } catch {
    return "<Object>";
  }

  if (proto === Date.prototype) {
    try {
      const ms = Date.prototype.getTime.call(value);
      return Number.isNaN(ms)
        ? "<Invalid Date>"
        : Date.prototype.toISOString.call(value);
    } catch {
      return "<Date>";
    }
  }
  if (proto === RegExp.prototype) {
    try {
      return RegExp.prototype.toString.call(value);
    } catch {
      return "<RegExp>";
    }
  }
  if (typeof URL !== "undefined" && proto === URL.prototype) {
    return safeFormatUrl(value as URL);
  }
  if (
    typeof URLSearchParams !== "undefined" &&
    proto === URLSearchParams.prototype
  ) {
    try {
      const entries: string[] = [];
      for (const [k, v] of URLSearchParams.prototype.entries.call(value)) {
        const pair = new URLSearchParams();
        pair.append(k, keyIsSensitive(k, config) ? REDACTED_VALUE : v);
        entries.push(pair.toString());
      }
      return entries.join("&");
    } catch {
      return "<URLSearchParams>";
    }
  }
  if (ArrayBuffer.isView(value)) {
    return `<${safeTypeName(proto)}: ${value.byteLength} bytes>`;
  }
  if (proto === ArrayBuffer.prototype) {
    try {
      const byteLength = Object.getOwnPropertyDescriptor(
        ArrayBuffer.prototype,
        "byteLength",
      )?.get?.call(value);
      return typeof byteLength === "number"
        ? `<ArrayBuffer: ${byteLength} bytes>`
        : "<ArrayBuffer>";
    } catch {
      return "<ArrayBuffer>";
    }
  }
  if (isErrorPrototype(proto)) {
    if (config.nodes >= config.maxNodes) {
      return "<Truncated>";
    }
    config.nodes += 1;
    return safeFormatError(value, proto, config.maxStringLength);
  }

  const isArr = Array.isArray(value);
  const isSet = proto === Set.prototype;
  const isMap = proto === Map.prototype;
  const isPlain = proto === Object.prototype || proto === null;

  if (!isArr && !isSet && !isMap && !isPlain) {
    return `<${safeTypeName(proto)}>`;
  }

  const kindLabel = isArr ? "Array" : isSet ? "Set" : isMap ? "Map" : "Object";
  if (config.seen.has(value)) {
    return `<Circular ${kindLabel}>`;
  }
  if (depth >= config.maxDepth) {
    return `<${kindLabel}>`;
  }
  if (config.nodes >= config.maxNodes) {
    return "<Truncated>";
  }
  config.nodes += 1;

  config.seen.add(value);
  try {
    if (isArr) {
      const len = value.length;
      const limit = Math.min(len, config.maxArrayLength);
      const out: unknown[] = [];
      for (let i = 0; i < limit; i++) {
        if (config.nodes >= config.maxNodes) {
          out.push("<Truncated>");
          break;
        }
        const raw = readDataProperty(value, String(i));
        const item = serializeInner(raw, depth + 1, config);
        out.push(item === undefined ? null : item);
      }
      if (len > limit && out[out.length - 1] !== "<Truncated>") {
        out.push("<Truncated>");
      }
      return out;
    }

    if (isSet) {
      const out: unknown[] = [];
      let count = 0;
      try {
        for (const entry of Set.prototype.values.call(value)) {
          if (count >= config.maxArrayLength || config.nodes >= config.maxNodes) {
            out.push("<Truncated>");
            break;
          }
          const item = serializeInner(entry, depth + 1, config);
          if (item !== undefined) {
            out.push(item);
          }
          count += 1;
        }
      } catch {
        return "<Set>";
      }
      return out;
    }

    if (isMap) {
      const out: Record<string, unknown> = {};
      let count = 0;
      try {
        for (const [k, v] of Map.prototype.entries.call(value)) {
          if (count >= config.maxProperties || config.nodes >= config.maxNodes) {
            Object.defineProperty(out, "...", {
              value: "<Truncated>",
              enumerable: true,
              configurable: true,
              writable: true,
            });
            break;
          }
          const keyStr = String(k);
          let serialized: unknown;
          if (keyIsSensitive(keyStr, config)) {
            serialized = v === null ? null : REDACTED_VALUE;
          } else {
            serialized = serializeInner(v, depth + 1, config);
          }
          if (serialized !== undefined) {
            Object.defineProperty(out, keyStr, {
              value: serialized,
              enumerable: true,
              configurable: true,
              writable: true,
            });
          }
          count += 1;
        }
      } catch {
        return "<Map>";
      }
      return out;
    }

    const out: Record<string, unknown> = {};
    const keys = Object.keys(value);
    const limit = Math.min(keys.length, config.maxProperties);
    for (let i = 0; i < limit; i++) {
      if (config.nodes >= config.maxNodes) {
        Object.defineProperty(out, "...", {
          value: "<Truncated>",
          enumerable: true,
          configurable: true,
          writable: true,
        });
        break;
      }
      const key = keys[i];
      const descriptor = Object.getOwnPropertyDescriptor(value, key);
      if (!descriptor || !("value" in descriptor)) {
        continue;
      }
      const raw = descriptor.value;
      if (
        raw === undefined ||
        typeof raw === "function" ||
        typeof raw === "symbol"
      ) {
        continue;
      }
      let serialized: unknown;
      if (keyIsSensitive(key, config)) {
        serialized = raw === null ? null : REDACTED_VALUE;
      } else {
        serialized = serializeInner(raw, depth + 1, config);
      }
      if (serialized !== undefined) {
        Object.defineProperty(out, key, {
          value: serialized,
          enumerable: true,
          configurable: true,
          writable: true,
        });
      }
    }
    if (
      keys.length > limit &&
      readDataProperty(out, "...") !== "<Truncated>"
    ) {
      Object.defineProperty(out, "...", {
        value: "<Truncated>",
        enumerable: true,
        configurable: true,
        writable: true,
      });
    }
    return out;
  } finally {
    config.seen.delete(value);
  }
}

/**
 * Convert an arbitrary value into a bounded, redacted, JSON-safe structure
 * without invoking customer getters, `toJSON`, custom iterators, or Proxy traps.
 */
export function toJsonable(
  value: unknown,
  options: SafeSerializeOptions = {},
): unknown {
  const config: TraversalConfig = {
    maxDepth: options.maxDepth ?? DEFAULT_MAX_DEPTH,
    maxNodes: options.maxNodes ?? DEFAULT_MAX_NODES,
    maxProperties: options.maxProperties ?? DEFAULT_MAX_PROPERTIES,
    maxArrayLength: options.maxArrayLength ?? DEFAULT_MAX_ARRAY_LENGTH,
    maxStringLength: options.maxStringLength,
    redact: options.redact ?? true,
    customSensitiveKey: options.isSensitiveKey,
    seen: new WeakSet<object>(),
    nodes: 0,
  };
  return serializeInner(value, 0, config);
}

/** Canonical alias for `toJsonable`. */
export const safeSerialize = toJsonable;

/**
 * Safely serialize an arbitrary value to a bounded, redacted JSON string.
 * Never throws and never invokes customer getters, `toJSON`, or Proxy traps.
 */
export function safeJsonStringify(
  value: unknown,
  options: SafeJsonStringifyOptions = {},
): string {
  const fallback = options.fallback ?? "null";
  const maxLength = options.maxLength ?? DEFAULT_MAX_JSON_LENGTH;
  try {
    const jsonable = toJsonable(value, options);
    if (jsonable === undefined) {
      return fallback;
    }
    const serialized = JSON.stringify(jsonable);
    if (serialized === undefined) {
      return fallback;
    }
    if (Number.isFinite(maxLength) && serialized.length > maxLength) {
      return '"<Truncated>"';
    }
    return serialized;
  } catch {
    return fallback;
  }
}

/**
 * Serialize a value to JSON or return `undefined` if empty or over `maxLength`.
 */
export function safeJsonStringifyOrUndefined(
  value: unknown,
  options: SafeJsonStringifyOptions = {},
): string | undefined {
  const maxLength = options.maxLength ?? DEFAULT_MAX_JSON_LENGTH;
  try {
    const jsonable = toJsonable(value, options);
    if (jsonable === undefined) {
      return undefined;
    }
    const serialized = JSON.stringify(jsonable);
    if (
      serialized === undefined ||
      (Number.isFinite(maxLength) && serialized.length >= maxLength)
    ) {
      return undefined;
    }
    return serialized;
  } catch {
    return undefined;
  }
}

/** Format an Error or unknown failure value safely for log output. */
export function formatSafeError(
  error: unknown,
  maxStringLength = 1000,
): string {
  if (error === null || error === undefined) {
    return String(error);
  }
  if (typeof error === "string") {
    return truncateString(error, maxStringLength);
  }
  if (typeof error !== "object") {
    return String(error);
  }
  if (detectProxy(error)) {
    return "<Proxy>";
  }
  try {
    const proto = Object.getPrototypeOf(error);
    if (isErrorPrototype(proto)) {
      const formatted = safeFormatError(error, proto, maxStringLength);
      return formatted.message !== undefined
        ? `${formatted.name}: ${formatted.message}`
        : String(formatted.name);
    }
  } catch {
    return "<Error>";
  }
  return safeJsonStringify(error, { maxLength: maxStringLength, maxDepth: 4 });
}
