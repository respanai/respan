/** Turn Playwright call parameters and results into the JSON Respan renders. */

import {
  COOKIE_CREDENTIAL_KEY,
  COOKIE_METHODS,
  CREDENTIAL_KEY,
  HEADER_METHODS,
  NAME_VALUE_CREDENTIAL_CONTAINER_KEYS,
  OUTPUT_TEXT_LIMIT,
  REDACTED_TEXT,
  SENSITIVE_URL_PARAM,
  SENSITIVE_VALUE_CONTAINER_KEYS,
  STORAGE_STATE_METHODS,
  TRUNCATED_SUFFIX,
} from "./_constants.js";
import { imagePart, isImage } from "./_shared.js";

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
type Row = Record<string, any>;
const MAX_DEPTH = 12;
/** Read-only accessors Playwright objects answer locally (no browser round trip). */
const DESCRIBED = ["url", "status", "method", "suggestedFilename"] as const;

export interface JsonableOptions {
  credentials?: RegExp;
  redactValues?: boolean;
  redactNameValueByKey?: boolean;
  seen?: WeakSet<object>;
}

function text(value: string): string {
  return value.length <= OUTPUT_TEXT_LIMIT ? value : value.slice(0, OUTPUT_TEXT_LIMIT) + TRUNCATED_SUFFIX.replace("{size}", String(value.length));
}

const SECRET_PLACEHOLDER_VALUE = /^<secret>[^<]+<\/secret>$/;

function scrubUrlKeyValuePairs(segment: string): string {
  if (!segment.includes("=")) return segment;
  return segment
    .split("&")
    .map((pair) => {
      const eqIndex = pair.indexOf("=");
      if (eqIndex === -1) return pair;
      const rawKey = pair.slice(0, eqIndex);
      const rawValue = pair.slice(eqIndex + 1);
      let decodedKey = rawKey;
      let decodedValue = rawValue;
      try {
        decodedKey = decodeURIComponent(rawKey.replace(/\+/g, " "));
      } catch {
        // Keep raw key when percent-encoding is malformed.
      }
      try {
        decodedValue = decodeURIComponent(rawValue.replace(/\+/g, " "));
      } catch {
        // Keep raw value when percent-encoding is malformed.
      }
      if (!SENSITIVE_URL_PARAM.test(decodedKey)) return pair;
      if (SECRET_PLACEHOLDER_VALUE.test(decodedValue)) return pair;
      return `${rawKey}=${REDACTED_TEXT}`;
    })
    .join("&");
}

function scrubUrlHash(hash: string): string {
  if (!hash || hash === "#") return hash;
  const body = hash.slice(1);
  const qIndex = body.indexOf("?");
  if (qIndex !== -1) {
    return `#${body.slice(0, qIndex + 1)}${scrubUrlKeyValuePairs(body.slice(qIndex + 1))}`;
  }
  return `#${scrubUrlKeyValuePairs(body)}`;
}

/** Strip userinfo and sensitive query/hash parameters from a captured URL. */
export function sanitizeUrl(rawUrl: string): string {
  if (!rawUrl) return rawUrl;
  const hashIndex = rawUrl.indexOf("#");
  const beforeHash = hashIndex === -1 ? rawUrl : rawUrl.slice(0, hashIndex);
  const rawHash = hashIndex === -1 ? "" : rawUrl.slice(hashIndex);
  const queryIndex = beforeHash.indexOf("?");
  const rawBase = queryIndex === -1 ? beforeHash : beforeHash.slice(0, queryIndex);
  const rawQuery = queryIndex === -1 ? "" : beforeHash.slice(queryIndex + 1);

  let cleanBase: string;
  try {
    const parsed = new URL(rawBase);
    parsed.username = "";
    parsed.password = "";
    cleanBase = parsed.toString();
  } catch {
    const schemeMatch = rawBase.match(/^([a-z][a-z0-9+.-]*:\/\/)[^/?#@]+(?::[^@]*)?@(.*)$/i);
    cleanBase = schemeMatch ? `${schemeMatch[1]}${schemeMatch[2]}` : rawBase.replace(/^[^/:?#@]+:[^@]+@/, "");
  }

  const querySuffix = queryIndex === -1 ? "" : `?${scrubUrlKeyValuePairs(rawQuery)}`;
  const hashSuffix = hashIndex === -1 ? "" : scrubUrlHash(rawHash);
  return `${cleanBase}${querySuffix}${hashSuffix}`;
}

/** A Playwright object (Page, Response, ElementHandle, ...), from what it keeps locally. */
function describe(value: Row): Json {
  const described: Row = { type: value._type };
  for (const name of DESCRIBED) {
    const accessor = value[name];
    if (typeof accessor !== "function" || accessor.length || accessor.constructor?.name === "AsyncFunction") continue;
    try {
      const result = accessor.call(value);
      if (typeof result === "string" || typeof result === "number") {
        described[name] = name === "url" && typeof result === "string" ? sanitizeUrl(result) : result;
      }
    } catch {
      // A closed page or a disposed object: leave the field out.
    }
  }
  return described;
}

function isPlaywrightObject(value: Row): boolean {
  return typeof value._guid === "string" && typeof value._type === "string";
}

function isPlainObject(value: object): boolean {
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

function optionsForMethod(method: string | undefined): JsonableOptions {
  if (!method) return {};
  if (COOKIE_METHODS.has(method) || STORAGE_STATE_METHODS.has(method)) {
    return { credentials: COOKIE_CREDENTIAL_KEY, redactValues: true };
  }
  if (HEADER_METHODS.has(method)) {
    return { redactNameValueByKey: true };
  }
  return {};
}

/** A JSON-safe copy: binary becomes its length, Playwright objects a description. */
export function jsonable(value: unknown, depth = 0, options: JsonableOptions = {}): Json {
  if (value === null || value === undefined) return null;
  if (typeof value === "string") return text(value);
  if (typeof value === "boolean") return value;
  if (typeof value === "number") return Number.isFinite(value) ? value : String(value);
  if (typeof value === "bigint") return value.toString();
  if (typeof value === "function") return { type: "function", name: value.name || "anonymous" };
  if (value instanceof Uint8Array) return { type: "bytes", length: value.byteLength };
  if (typeof value !== "object") return { type: typeof value };
  if (value instanceof RegExp) return String(value);
  if (value instanceof Date) return Number.isNaN(value.getTime()) ? "<Invalid Date>" : value.toISOString();
  if (value instanceof Error) return { type: value.name, message: text(value.message) };
  if (isPlaywrightObject(value as Row)) return describe(value as Row);
  // Results carry channels; each points at its Playwright object.
  const owner = (value as Row)._object;
  if (owner && typeof owner === "object" && isPlaywrightObject(owner)) return describe(owner);

  const seen = options.seen ?? new WeakSet<object>();
  const typeName = (value as Row).constructor?.name || "Object";
  if (seen.has(value)) return `<Circular ${typeName}>`;
  if (depth >= MAX_DEPTH) return { type: "object", truncated: true };

  if (Array.isArray(value)) {
    seen.add(value);
    try {
      return value.map((item) => jsonable(item, depth + 1, { ...options, seen }));
    } finally {
      seen.delete(value);
    }
  }

  if (!isPlainObject(value)) {
    const prototype = Object.getPrototypeOf(value);
    return `<${prototype?.constructor?.name || typeName}>`;
  }

  const credentials = options.redactValues
    ? COOKIE_CREDENTIAL_KEY
    : options.credentials ?? CREDENTIAL_KEY;
  const row = value as Row;
  const isSensitiveNamedValue =
    options.redactNameValueByKey &&
    typeof row.name === "string" &&
    "value" in row &&
    CREDENTIAL_KEY.test(row.name);

  seen.add(value);
  try {
    const out: Record<string, Json> = {};
    for (const [key, item] of Object.entries(row)) {
      if (item === undefined || typeof item === "function") continue;
      if (isSensitiveNamedValue && key === "value" && item !== null) {
        out[key] = REDACTED_TEXT;
        continue;
      }
      if (credentials.test(key) && item !== null) {
        out[key] = REDACTED_TEXT;
        continue;
      }
      const nextOptions: JsonableOptions = {
        ...options,
        seen,
        redactValues: options.redactValues || SENSITIVE_VALUE_CONTAINER_KEYS.test(key),
        redactNameValueByKey:
          options.redactNameValueByKey || NAME_VALUE_CREDENTIAL_CONTAINER_KEYS.test(key),
      };
      out[key] = jsonable(item, depth + 1, nextOptions);
    }
    return out;
  } finally {
    seen.delete(value);
  }
}

/**
 * A value in Playwright's wire format for JS values (what `evaluate` returns):
 * `{n: 1}`, `{s: "x"}`, `{a: [...]}`, `{o: [{k, v}]}`, ...
 */
export function deserialize(value: any, depth = 0): unknown {
  if (!value || typeof value !== "object" || depth > MAX_DEPTH * 4) return value;
  if ("n" in value) return value.n;
  if ("s" in value) return value.s;
  if ("b" in value) return value.b;
  if ("v" in value) return value.v === "undefined" || value.v === "null" ? null : value.v;
  if ("d" in value) return value.d;
  if ("u" in value) return value.u;
  if ("bi" in value) return value.bi;
  if ("r" in value) return `/${value.r.p}/${value.r.f}`;
  if ("e" in value) return { type: value.e.n, message: value.e.m };
  if ("a" in value) return value.a.map((item: unknown) => deserialize(item, depth + 1));
  if ("o" in value) return Object.fromEntries(value.o.map(({ k, v }: Row) => [k, deserialize(v, depth + 1)]));
  if ("h" in value) return { type: "JSHandle" };
  if ("ref" in value) return { type: "ref" };
  return value;
}

/** The call's parameters as sent to the browser, made readable. */
export function callInput(params: Row | undefined, method?: string): Row {
  const input: Row = {};
  const baseOptions = optionsForMethod(method);
  for (const [key, value] of Object.entries(params ?? {})) {
    if (value === undefined) continue;
    const itemOptions: JsonableOptions = {
      ...baseOptions,
      redactValues: baseOptions.redactValues || SENSITIVE_VALUE_CONTAINER_KEYS.test(key),
      redactNameValueByKey:
        baseOptions.redactNameValueByKey || NAME_VALUE_CREDENTIAL_CONTAINER_KEYS.test(key),
    };
    // `evaluate` arguments travel serialized; show the value the caller passed.
    input[key] =
      key === "arg" && value && typeof value === "object" && "value" in value
        ? jsonable(deserialize(value.value), 0, itemOptions)
        : jsonable(value, 0, itemOptions);
  }
  return input;
}

/** The call's result, made readable; screenshot bytes become an inline JPEG image part. */
export function callOutput(
  result: unknown,
  keepImages: boolean,
  evaluated: boolean,
  method?: string,
): unknown {
  const baseOptions = optionsForMethod(method);
  if (result === null || result === undefined) return undefined;
  if (typeof result !== "object") return jsonable(result, 0, baseOptions);
  const row = result as Row;
  const binary = row.binary;
  if (binary instanceof Uint8Array && isImage(binary)) {
    return keepImages ? { screenshot: imagePart(binary) } : { screenshot: { type: "bytes", length: binary.byteLength } };
  }
  const keys = Object.keys(row);
  // Most results are `{value}` / `{response}` / `{element}`: unwrap the single field.
  const single = keys.length === 1 && !isPlaywrightObject(row) && !row._object ? row[keys[0]] : result;
  if (single === undefined || single === null) return undefined;
  const unwrappedKey = keys.length === 1 ? keys[0] : undefined;
  const outputOptions: JsonableOptions = {
    ...baseOptions,
    redactValues:
      baseOptions.redactValues ||
      Boolean(unwrappedKey && SENSITIVE_VALUE_CONTAINER_KEYS.test(unwrappedKey)),
    redactNameValueByKey:
      baseOptions.redactNameValueByKey ||
      Boolean(unwrappedKey && NAME_VALUE_CREDENTIAL_CONTAINER_KEYS.test(unwrappedKey)),
  };
  return jsonable(evaluated && keys[0] === "value" ? deserialize(single) : single, 0, outputOptions);
}
