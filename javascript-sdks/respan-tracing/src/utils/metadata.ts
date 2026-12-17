import { RespanSpanAttributes, safeJsonStringify, toJsonable, isPlainObject } from "@respan/respan-sdk";

type MetadataRecord = Record<string, unknown>;

/** Merge canonical metadata JSON without emitting respan.metadata.* aliases. */
export function mergeCanonicalMetadata(
  existing: unknown,
  propagated: unknown,
): string {
  return safeJson({
    ...metadataRecord(propagated),
    ...metadataRecord(existing),
  });
}

/**
 * Merge propagated metadata with metadata already present on a span.
 *
 * Older instrumentations may still emit `respan.metadata.<key>` aliases.
 * Fold those aliases into the canonical JSON attribute so explicit span
 * metadata keeps precedence and the exported span has one metadata shape.
 */
export function mergeCanonicalMetadataAttributes(
  attributes: MetadataRecord,
  propagated: unknown,
): string {
  const metadataKey = RespanSpanAttributes.RESPAN_METADATA;
  const aliasPrefix = `${metadataKey}.`;
  const aliases: MetadataRecord = {};

  for (const key of Object.keys(attributes)) {
    if (!key.startsWith(aliasPrefix)) continue;
    aliases[key.slice(aliasPrefix.length)] = attributes[key];
    delete attributes[key];
  }

  const merged = safeJson({
    ...metadataRecord(propagated),
    ...aliases,
    ...metadataRecord(attributes[metadataKey]),
  });
  attributes[metadataKey] = merged;
  return merged;
}

function metadataRecord(value: unknown): MetadataRecord {
  if (isPlainObject(value)) {
    const normalized = toJsonable(value);
    return isRecord(normalized) ? normalized : {};
  }
  if (typeof value === "object" && value !== null && !Array.isArray(value)) {
    const normalized = toJsonable(value);
    return isRecord(normalized) ? normalized : { value: normalized };
  }
  if (typeof value === "string") {
    try {
      const parsed = JSON.parse(value) as unknown;
      const normalized = toJsonable(parsed);
      return isRecord(normalized) ? normalized : { value: normalized };
    } catch {
      return { value };
    }
  }
  return value === undefined || value === null ? {} : { value: toJsonable(value) };
}

function safeJson(value: unknown): string {
  return safeJsonStringify(value, { fallback: JSON.stringify({ value: "<Unserializable>" }) });
}

function isRecord(value: unknown): value is MetadataRecord {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
