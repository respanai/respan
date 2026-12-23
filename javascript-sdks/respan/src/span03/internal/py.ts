/**
 * Value rules that match the Python SDK exactly.
 *
 * Signals must produce the same events in both SDKs (see `spec/signals`), so
 * truthiness, rounding and number parsing follow Python rather than JavaScript.
 */

/** Python's `bool(value)`. */
export function truthy(value: unknown): boolean {
  if (value === null || value === undefined) return false;
  if (typeof value === "boolean") return value;
  if (typeof value === "number") return value !== 0; // NaN is truthy in Python
  if (typeof value === "string") return value.length > 0;
  if (Array.isArray(value)) return value.length > 0;
  if (value instanceof Map || value instanceof Set) return value.size > 0;
  if (typeof value === "object") return Object.keys(value).length > 0;
  return true;
}

/** Python's `round(x)`: halves round to the nearest even integer. */
export function roundHalfEven(x: number): number {
  if (!Number.isFinite(x)) return x;
  const floor = Math.floor(x);
  const diff = x - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

/** Python's `float(value)`, or `null` where Python raises. */
export function toFloat(value: unknown): number | null {
  if (typeof value === "number") return value;
  if (typeof value === "boolean") return value ? 1 : 0;
  if (typeof value !== "string") return null;
  const text = value.trim().toLowerCase().replaceAll("_", "");
  if (!text) return null;
  const special: Record<string, number> = {
    nan: NaN,
    "+nan": NaN,
    "-nan": NaN,
    inf: Infinity,
    "+inf": Infinity,
    infinity: Infinity,
    "+infinity": Infinity,
    "-inf": -Infinity,
    "-infinity": -Infinity,
  };
  if (text in special) return special[text]!;
  if (!/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/.test(text)) return null;
  return Number(text);
}

/** Python's `statistics.median` for a non-empty list. */
export function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2) return sorted[mid]!;
  const a = sorted[mid - 1]!;
  const b = sorted[mid]!;
  const sum = a + b;
  return Number.isFinite(sum) ? sum / 2 : a / 2 + b / 2;
}

/** Python's `repr` for the values signals carry (used in timeline text). */
export function repr(value: unknown): string {
  if (value === null || value === undefined) return "None";
  if (value === true) return "True";
  if (value === false) return "False";
  if (typeof value === "string")
    return `'${value.replaceAll("\\", "\\\\").replaceAll("'", "\\'")}'`;
  if (typeof value === "number") return formatFloat(value);
  if (Array.isArray(value)) return `[${value.map(repr).join(", ")}]`;
  return JSON.stringify(value);
}

function formatFloat(value: number): string {
  if (Number.isInteger(value)) return `${value}.0`;
  return String(value);
}
