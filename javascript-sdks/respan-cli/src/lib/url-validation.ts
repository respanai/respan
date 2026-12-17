const LOOPBACK_HOSTS = new Set(['localhost', '127.0.0.1', '[::1]']);
const CONTROL_CHAR_RE = /[\x00-\x1f\x7f]/;

export function isLoopbackHostname(hostname: string): boolean {
  return LOOPBACK_HOSTS.has(hostname.toLowerCase());
}

export function validateSafeUrl(raw: string, label = 'URL'): URL {
  if (CONTROL_CHAR_RE.test(raw)) {
    throw new Error(`${label} must not contain control characters.`);
  }
  if (raw.includes('\\')) {
    throw new Error(`${label} must not contain backslashes.`);
  }
  let url: URL;
  try {
    url = new URL(raw);
  } catch {
    throw new Error(`Invalid ${label}: ${raw}`);
  }
  if (url.username || url.password) {
    throw new Error(`${label} must not contain credentials.`);
  }
  if (url.protocol === 'https:') {
    return url;
  }
  if (url.protocol === 'http:' && isLoopbackHostname(url.hostname)) {
    return url;
  }
  throw new Error(`${label} must use HTTPS (HTTP is allowed for localhost).`);
}

export function validateHttpsUrl(raw: string, label = 'URL'): URL {
  const url = validateSafeUrl(raw, label);
  if (url.protocol !== 'https:') {
    throw new Error(`${label} must use HTTPS.`);
  }
  return url;
}
