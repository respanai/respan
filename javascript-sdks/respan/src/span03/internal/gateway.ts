export const DEFAULT_BASE_URL = "https://gateway.respan.ai";

export function env(name: string): string | undefined {
  const proc = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process;
  return proc?.env?.[name];
}

/** Only a configured base URL can opt the standard client into keyless proxy use. */
export function resolveBaseUrl(explicit?: string) {
  const configured = explicit?.trim() || env("RESPAN_GATEWAY_URL")?.trim();
  return {
    baseUrl: (configured || DEFAULT_BASE_URL).replace(/\/+$/, ""),
    configured: Boolean(configured),
  };
}
