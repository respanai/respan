/** Turn Puppeteer call arguments and results into the JSON Respan renders. */

import {
  DEFAULT_MAX_ARRAY_LENGTH,
  DEFAULT_MAX_NODES,
  DEFAULT_MAX_PROPERTIES,
  isPlainObject,
  isProxyValue,
  isSensitiveKey,
  readDataProperty,
} from "@respan/respan-sdk";
import {
  COOKIE_CREDENTIAL_KEY,
  COOKIE_METHODS,
  CREDENTIAL_KEY,
  EVALUATE_PARAM,
  HEADER_METHODS,
  NAME_VALUE_CREDENTIAL_CONTAINER_KEYS,
  OUTPUT_TEXT_LIMIT,
  REDACTED_TEXT,
  SENSITIVE_URL_PARAM,
  SENSITIVE_VALUE_CONTAINER_KEYS,
  TRUNCATED_SUFFIX,
} from "./_constants.js";
import { imagePart, isImage } from "./_shared.js";

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
type Row = Record<string, any>;
type Describe = (value: any) => Row;
const MAX_DEPTH = 12;
/** Parameter names that collect the rest of the arguments (`select(selector, ...values)`). */
const REST_PARAMS = new Set(["args", "values", "cookies", "urls", "paths"]);
const SECRET_PLACEHOLDER_VALUE = /^<secret>[^<]+<\/secret>$/;

export interface JsonableOptions {
  credentials?: RegExp;
  redactValues?: boolean;
  redactNameValueByKey?: boolean;
  seen?: WeakSet<object>;
  state?: { nodes: number };
}

/** Puppeteer classes, most specific first, with what each one answers locally (no browser round trip). */
const known: Array<[Function, Describe]> = [];

function read<T>(fn: () => T): T | undefined {
  try {
    return fn();
  } catch {
    return undefined; // a closed page or a disposed object: leave the field out
  }
}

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
      if (!SENSITIVE_URL_PARAM.test(decodedKey) && !isSensitiveKey(decodedKey)) return pair;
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

function readSafeUrl(fn: () => unknown): string | undefined {
  const raw = read(fn);
  return typeof raw === "string" ? sanitizeUrl(raw) : undefined;
}

/** Register the Puppeteer module's public classes, for describing call results. */
export function registerClasses(module: Row): void {
  known.length = 0;
  const add = (name: string, describe: Describe) => {
    if (typeof module[name] === "function") known.push([module[name], (v) => ({ type: name, ...describe(v) })]);
  };
  add("Page", (v) => ({ url: readSafeUrl(() => v.url()) }));
  add("Frame", (v) => ({ url: readSafeUrl(() => v.url()), name: read(() => v.name()) || undefined }));
  add("HTTPResponse", (v) => ({ url: readSafeUrl(() => v.url()), status: read(() => v.status()) }));
  add("HTTPRequest", (v) => ({ url: readSafeUrl(() => v.url()), method: read(() => v.method()), resourceType: read(() => v.resourceType()) }));
  add("ElementHandle", () => ({}));
  add("JSHandle", () => ({}));
  add("Locator", () => ({}));
  add("BrowserContext", () => ({}));
  add("Browser", (v) => ({ connected: read(() => v.connected) }));
  add("Dialog", (v) => ({ dialogType: read(() => v.type()), message: read(() => v.message()) }));
  add("ScreenRecorder", () => ({}));
  add("ScreenRecording", () => ({}));
}

function text(value: string): string {
  return value.length <= OUTPUT_TEXT_LIMIT ? value : value.slice(0, OUTPUT_TEXT_LIMIT) + TRUNCATED_SUFFIX.replace("{size}", String(value.length));
}

function describe(value: object): Row | undefined {
  if (isProxyValue(value)) return undefined;
  for (const [ctor, describer] of known) {
    if (value instanceof ctor) {
      const described = describer(value);
      for (const key of Object.keys(described)) if (described[key] === undefined) delete described[key];
      return described;
    }
  }
  return undefined;
}

function safeClassName(value: object): string {
  try {
    const prototype = Object.getPrototypeOf(value);
    const ctor = prototype ? readDataProperty(prototype, "constructor") : undefined;
    const name = typeof ctor === "function" ? readDataProperty(ctor, "name") : undefined;
    return typeof name === "string" && name ? name : "Object";
  } catch {
    return "Object";
  }
}

function normalizeOptions(optionsOrCredentials?: RegExp | JsonableOptions): JsonableOptions {
  if (!optionsOrCredentials) return {};
  if (optionsOrCredentials instanceof RegExp) return { credentials: optionsOrCredentials };
  return optionsOrCredentials;
}

function optionsForMethod(method: string | undefined, credentials?: RegExp): JsonableOptions {
  if (!method) return credentials ? { credentials } : {};
  if (COOKIE_METHODS.has(method)) {
    return { credentials: credentials ?? COOKIE_CREDENTIAL_KEY, redactValues: true };
  }
  if (HEADER_METHODS.has(method)) {
    return { ...(credentials ? { credentials } : {}), redactNameValueByKey: true };
  }
  return credentials ? { credentials } : {};
}

/** A JSON-safe copy: binary becomes its length, Puppeteer objects a description. */
export function jsonable(
  value: unknown,
  depth = 0,
  optionsOrCredentials: RegExp | JsonableOptions = CREDENTIAL_KEY,
): Json {
  if (value === null || value === undefined) return null;
  if (typeof value === "string") return text(value);
  if (typeof value === "boolean") return value;
  if (typeof value === "number") return Number.isFinite(value) ? value : String(value);
  if (typeof value === "bigint") return value.toString();
  if (typeof value === "function") return { type: "function", name: value.name || "anonymous" };
  if (typeof value !== "object") return { type: typeof value };
  if (isProxyValue(value)) return "<Proxy>";
  if (value instanceof Uint8Array) return { type: "bytes", length: value.byteLength };
  if (value instanceof RegExp) return RegExp.prototype.toString.call(value);
  if (value instanceof Date) {
    const ms = Date.prototype.getTime.call(value);
    return Number.isNaN(ms) ? "<Invalid Date>" : Date.prototype.toISOString.call(value);
  }
  if (typeof URL !== "undefined" && value instanceof URL) {
    return sanitizeUrl(URL.prototype.toString.call(value));
  }
  if (value instanceof Error) {
    const nameRaw = readDataProperty(value, "name");
    const msgRaw = readDataProperty(value, "message");
    return {
      type: typeof nameRaw === "string" && nameRaw ? nameRaw : safeClassName(value),
      message: text(typeof msgRaw === "string" ? msgRaw : ""),
    };
  }
  const described = describe(value);
  if (described) return described as Json;

  const options = normalizeOptions(optionsOrCredentials);
  const seen = options.seen ?? new WeakSet<object>();
  const state = options.state ?? { nodes: 0 };
  const isArr = Array.isArray(value);

  if (seen.has(value)) return isArr ? "<Circular Array>" : "<Circular Object>";
  if (depth >= MAX_DEPTH) return isArr ? "<Array>" : "<Object>";
  if (state.nodes >= DEFAULT_MAX_NODES) return "<Truncated>";
  state.nodes += 1;

  if (isArr) {
    seen.add(value);
    try {
      const limit = Math.min(value.length, DEFAULT_MAX_ARRAY_LENGTH);
      const out: Json[] = [];
      for (let i = 0; i < limit; i++) {
        if (state.nodes >= DEFAULT_MAX_NODES) {
          out.push("<Truncated>");
          break;
        }
        const raw = readDataProperty(value, String(i));
        out.push(jsonable(raw, depth + 1, { ...options, seen, state }));
      }
      if (value.length > limit && out[out.length - 1] !== "<Truncated>") {
        out.push("<Truncated>");
      }
      return out;
    } finally {
      seen.delete(value);
    }
  }

  if (!isPlainObject(value)) {
    return `<${safeClassName(value)}>`;
  }

  const credentials = options.redactValues
    ? COOKIE_CREDENTIAL_KEY
    : options.credentials ?? CREDENTIAL_KEY;
  const row = value as Row;
  const nameVal = readDataProperty(row, "name");
  const isSensitiveNamedValue =
    options.redactNameValueByKey &&
    typeof nameVal === "string" &&
    "value" in row &&
    (CREDENTIAL_KEY.test(nameVal) || isSensitiveKey(nameVal));

  seen.add(value);
  try {
    const out: Record<string, Json> = {};
    const keys = Object.keys(row);
    const limit = Math.min(keys.length, DEFAULT_MAX_PROPERTIES);
    for (let i = 0; i < limit; i++) {
      if (state.nodes >= DEFAULT_MAX_NODES) {
        out["..."] = "<Truncated>";
        break;
      }
      const key = keys[i];
      const descriptor = Object.getOwnPropertyDescriptor(row, key);
      if (!descriptor || !("value" in descriptor)) continue;
      const item = descriptor.value;
      if (item === undefined || typeof item === "function" || typeof item === "symbol") continue;
      if (isSensitiveNamedValue && key === "value" && item !== null) {
        out[key] = REDACTED_TEXT;
        continue;
      }
      if ((credentials.test(key) || isSensitiveKey(key)) && item !== null) {
        out[key] = REDACTED_TEXT;
        continue;
      }
      const nextOptions: JsonableOptions = {
        ...options,
        seen,
        state,
        redactValues: options.redactValues || SENSITIVE_VALUE_CONTAINER_KEYS.test(key),
        redactNameValueByKey:
          options.redactNameValueByKey || NAME_VALUE_CREDENTIAL_CONTAINER_KEYS.test(key),
      };
      if ((key === "url" || key === "urls") && typeof item === "string") {
        out[key] = text(sanitizeUrl(item));
        continue;
      }
      out[key] = jsonable(item, depth + 1, nextOptions);
    }
    if (keys.length > limit && out["..."] !== "<Truncated>") {
      out["..."] = "<Truncated>";
    }
    return out;
  } finally {
    seen.delete(value);
  }
}

/** The call's positional arguments under their parameter names; page functions as their source. */
export function callInput(
  params: readonly string[],
  args: readonly unknown[],
  extra?: Row,
  credentials: RegExp = CREDENTIAL_KEY,
  method?: string,
): Row {
  const input: Row = { ...extra };
  const baseOptions = optionsForMethod(method, credentials);
  params.forEach((name, index) => {
    const itemOptions: JsonableOptions = {
      ...baseOptions,
      redactValues: baseOptions.redactValues || SENSITIVE_VALUE_CONTAINER_KEYS.test(name),
      redactNameValueByKey:
        baseOptions.redactNameValueByKey || NAME_VALUE_CREDENTIAL_CONTAINER_KEYS.test(name),
    };
    if (REST_PARAMS.has(name) && index === params.length - 1) {
      if (args.length > index) {
        const sliced = args.slice(index);
        input[name] =
          name === "urls"
            ? sliced.map((u) => (typeof u === "string" ? text(sanitizeUrl(u)) : jsonable(u, 0, itemOptions)))
            : jsonable(sliced, 0, itemOptions);
      }
      return;
    }
    const value = args[index];
    if (value === undefined) return;
    if (name === EVALUATE_PARAM && typeof value === "function") {
      input[name] = text(value.toString());
    } else if ((name === "url" || name === "urls") && typeof value === "string") {
      input[name] = text(sanitizeUrl(value));
    } else if (name === "urls" && Array.isArray(value)) {
      input[name] = value.map((u) => (typeof u === "string" ? text(sanitizeUrl(u)) : jsonable(u, 0, itemOptions)));
    } else {
      input[name] = jsonable(value, 0, itemOptions);
    }
  });
  return input;
}

/** Bytes of an image result (`screenshot()` returns bytes, or base64 with `encoding: "base64"`). */
function imageBytes(result: unknown): Uint8Array | undefined {
  if (result instanceof Uint8Array) return isImage(result) ? result : undefined;
  if (typeof result === "string" && result.length > 16 && /^[A-Za-z0-9+/=]+$/.test(result.slice(0, 64))) {
    const bytes = Buffer.from(result, "base64");
    return isImage(bytes) ? bytes : undefined;
  }
  return undefined;
}

/** The call's result, made readable; screenshot bytes become an inline JPEG image part. */
export function callOutput(
  result: unknown,
  keepImages: boolean,
  isScreenshot: boolean,
  credentials: RegExp = CREDENTIAL_KEY,
  method?: string,
): unknown {
  if (result === null || result === undefined) return undefined;
  const image = isScreenshot ? imageBytes(result) : undefined;
  if (image) return keepImages ? { screenshot: imagePart(image) } : { screenshot: { type: "bytes", length: image.byteLength } };
  return jsonable(result, 0, optionsForMethod(method, credentials));
}
