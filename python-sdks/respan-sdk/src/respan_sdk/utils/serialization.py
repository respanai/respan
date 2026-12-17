from dataclasses import fields, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
import inspect
from itertools import islice
import math
from pathlib import PurePath
import re
import types
from typing import Any
from urllib.parse import unquote_plus, urlsplit, urlunsplit
from uuid import UUID

_MAX_SERIALIZATION_DEPTH = 32
_MAX_COLLECTION_ITEMS = 16_384
_MAX_STRING_BYTES = 65_536
_BOUNDED_SERIALIZATION = True
_REDACTED = "[REDACTED]"
_TRUNCATED_SUFFIX = "...[truncated]"

_CALLABLE_MEMBER_TYPES = (
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
    classmethod,
    staticmethod,
)

_SENSITIVE_KEY_EXACT = frozenset(
    {
        "apikey",
        "accesskey",
        "secretkey",
        "privatekey",
        "clientsecret",
        "authorization",
        "proxyauthorization",
        "cookie",
        "cookies",
        "setcookie",
        "credential",
        "credentials",
        "password",
        "passwd",
        "passphrase",
        "secret",
        "token",
        "jwt",
        "accesstoken",
        "refreshtoken",
        "idtoken",
        "authtoken",
        "sessiontoken",
        "csrftoken",
        "xsrftoken",
        "bearertoken",
        "privatetoken",
        "oauthtoken",
        "githubtoken",
        "apitoken",
        "xapikey",
        "xauthtoken",
        "xaccesstoken",
        "xcsrftoken",
        "xxsrftoken",
        "xsessiontoken",
        "xgoogapikey",
        "xamzsecuritytoken",
        "xvaulttoken",
        "ocpapimsubscriptionkey",
    }
)
_SENSITIVE_KEY_SUFFIXES = (
    "apikey",
    "accesskey",
    "secretkey",
    "privatekey",
    "clientsecret",
    "authorization",
    "cookie",
    "cookies",
    "credential",
    "credentials",
    "password",
    "passphrase",
    "secret",
    "accesstoken",
    "refreshtoken",
    "idtoken",
    "authtoken",
    "sessiontoken",
    "csrftoken",
    "xsrftoken",
    "bearertoken",
    "privatetoken",
    "oauthtoken",
    "githubtoken",
    "apitoken",
    "securitytoken",
    "vaulttoken",
)
_SENSITIVE_KEY_TOKEN = re.compile(
    r"(?:^|[._-])(api[_-]?key|access[_-]?key|secret[_-]?key|private[_-]?key|"
    r"client[_-]?secret|authorization|proxy[_-]?authorization|cookie|cookies|"
    r"set[_-]?cookie|credential|credentials|password|passwd|passphrase|"
    r"secret|jwt|token)(?:$|[._-])",
    re.IGNORECASE,
)
_SENSITIVE_URL_PARAM = re.compile(
    r"^(?:api[_-]?key|apikey|access[_-]?key|secret[_-]?key|private[_-]?key|"
    r"client[_-]?secret|authorization|proxy[_-]?authorization|cookie|set[_-]?cookie|"
    r"credential|credentials|password|passwd|passphrase|secret|token|jwt|auth|"
    r"key|sig|signature|access[_-]?token|refresh[_-]?token|id[_-]?token|"
    r"auth[_-]?token|session[_-]?token|csrf[_-]?token|xsrf[_-]?token|"
    r"private[_-]?token|oauth[_-]?token|github[_-]?token|x-api-key|x-apikey|"
    r"x-auth-token|x-access-token|x-csrf-token|x-xsrf-token|x-session-token|"
    r"x-goog-api-key|x-amz-security-token|x-amz-signature|x-vault-token|"
    r"ocp-apim-subscription-key)$",
    re.IGNORECASE,
)
_SECRET_PLACEHOLDER_RE = re.compile(r"^<secret>[^<]+</secret>$")
_URL_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"'<>]+")
_USERINFO_FALLBACK_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*://)[^/?#@]+(?::[^@]*)?@(.*)$")
_AUTH_HEADER_RE = re.compile(
    r"""(?i)\b(Bearer|Basic)\s+(?!\[REDACTED\])(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[A-Za-z0-9._~+/=-]+)"""
)
_SECRET_ASSIGNMENT_RE = re.compile(
    r"""(?ix)(["']?(?:api[_-]?key|access[_-]?key|secret[_-]?key|private[_-]?key|"""
    r"""client[_-]?secret|authorization|cookie|credentials?|password|passwd|"""
    r"""passphrase|session[_-]?token|access[_-]?token|refresh[_-]?token|"""
    r"""auth[_-]?token|secret|token)["']?)(\s*[:=]\s*)"""
    r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\[REDACTED\]|[^\s,;}\]]+)"""
)
_SCHEMA_KEYS = frozenset(
    {"type", "$ref", "properties", "items", "anyOf", "allOf", "oneOf"}
)
_SCHEMA_CREDENTIAL_FIELDS = frozenset(
    {"default", "examples", "example", "const", "enum"}
)


def _type_name(value: Any) -> str:
    return type.__dict__["__name__"].__get__(type(value))


def _safe_bound_method(value: Any, name: str) -> Any:
    """Look up a method statically so properties and __getattr__ on clients are never triggered."""
    try:
        static_attr = inspect.getattr_static(value, name, None)
    except Exception:
        return None
    if static_attr is None or not isinstance(static_attr, _CALLABLE_MEMBER_TYPES):
        return None
    try:
        method = getattr(value, name, None)
    except Exception:
        return None
    return method if callable(method) else None


def is_sensitive_key(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    if _SENSITIVE_KEY_TOKEN.search(key):
        return True
    normalized = re.sub(r"[^a-z0-9]", "", key.lower())
    if normalized in _SENSITIVE_KEY_EXACT:
        return True
    return any(normalized.endswith(suffix) for suffix in _SENSITIVE_KEY_SUFFIXES)


def truncate_utf8(value: str, max_bytes: int = _MAX_STRING_BYTES) -> str:
    """Truncate a string to at most ``max_bytes`` UTF-8 bytes without splitting code points."""
    if max_bytes <= 0:
        return ""
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    suffix_bytes = len(_TRUNCATED_SUFFIX.encode("utf-8"))
    if max_bytes <= suffix_bytes:
        return encoded[:max_bytes].decode("utf-8", errors="ignore")
    budget = max_bytes - suffix_bytes
    return encoded[:budget].decode("utf-8", errors="ignore") + _TRUNCATED_SUFFIX


def _scrub_url_pairs(segment: str) -> str:
    if "=" not in segment:
        return segment
    parts: list[str] = []
    for pair in segment.split("&"):
        raw_key, sep, raw_value = pair.partition("=")
        if not sep:
            parts.append(pair)
            continue
        decoded_key = unquote_plus(raw_key)
        decoded_value = unquote_plus(raw_value)
        if _SENSITIVE_URL_PARAM.match(decoded_key) and not _SECRET_PLACEHOLDER_RE.match(
            decoded_value
        ):
            parts.append(f"{raw_key}={_REDACTED}")
        else:
            parts.append(pair)
    return "&".join(parts)


def _scrub_url_fragment(fragment: str) -> str:
    if not fragment:
        return fragment
    if "?" in fragment:
        prefix, _, query = fragment.partition("?")
        return f"{prefix}?{_scrub_url_pairs(query)}"
    return _scrub_url_pairs(fragment)


def sanitize_url(raw_url: str) -> str:
    """Strip userinfo and scrub sensitive query/fragment parameters from a URL."""
    if not raw_url:
        return raw_url
    try:
        parsed = urlsplit(raw_url)
        hostname = parsed.hostname
        if not parsed.scheme or not hostname:
            match = _USERINFO_FALLBACK_RE.match(raw_url)
            if match:
                return f"{match.group(1)}{match.group(2)}"
            return raw_url
        netloc = f"[{hostname}]" if ":" in hostname and not hostname.startswith("[") else hostname
        if parsed.port is not None:
            netloc = f"{netloc}:{parsed.port}"
        clean_query = _scrub_url_pairs(parsed.query)
        clean_fragment = _scrub_url_fragment(parsed.fragment)
        return urlunsplit((parsed.scheme, netloc, parsed.path, clean_query, clean_fragment))
    except ValueError:
        match = _USERINFO_FALLBACK_RE.match(raw_url)
        if match:
            return f"{match.group(1)}{match.group(2)}"
        return _REDACTED


def _redact_assignment(match: re.Match[str]) -> str:
    raw = match.group(3)
    if raw == _REDACTED:
        return match.group(0)
    quote = raw[0] if raw[:1] in {'"', "'"} else ""
    return f"{match.group(1)}{match.group(2)}{quote}{_REDACTED}{quote}"


def redact_text(value: str, *, max_bytes: int = _MAX_STRING_BYTES) -> str:
    """Scrub URLs, bearer/basic tokens, and inline secret assignments, then truncate UTF-8-safely."""
    redacted = _URL_RE.sub(lambda match: sanitize_url(match.group()), value)
    redacted = _AUTH_HEADER_RE.sub(lambda match: f"{match.group(1)} {_REDACTED}", redacted)
    redacted = _SECRET_ASSIGNMENT_RE.sub(_redact_assignment, redacted)
    return truncate_utf8(redacted, max_bytes=max_bytes)


def _safe_key_name(key: Any, *, max_string_bytes: int, redact_secrets: bool) -> str:
    if isinstance(key, Enum):
        return _safe_key_name(
            key.value,
            max_string_bytes=max_string_bytes,
            redact_secrets=redact_secrets,
        )
    if isinstance(key, str):
        return (
            redact_text(key, max_bytes=max_string_bytes)
            if redact_secrets
            else truncate_utf8(key, max_bytes=max_string_bytes)
        )
    if key is None or isinstance(key, (bool, int, UUID, Decimal, PurePath)):
        return str(key)
    if isinstance(key, float):
        return str(key) if math.isfinite(key) else str(key)
    return f"<{_type_name(key)}>"


def json_serial(obj):
    """JSON serializer for objects not serializable by default json code"""

    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    raise TypeError("Type %s not serializable" % type(obj))


def _serialize_value(
    value: Any,
    *,
    seen: set[int],
    depth: int,
    max_depth: int,
    max_items: int,
    max_string_bytes: int,
    redact_secrets: bool,
    schema_properties: bool = False,
    schema_secret: bool = False,
) -> Any:
    if value is None:
        return None

    if isinstance(value, bool):
        return value

    if isinstance(value, Enum):
        return _serialize_value(
            value.value,
            seen=seen,
            depth=depth,
            max_depth=max_depth,
            max_items=max_items,
            max_string_bytes=max_string_bytes,
            redact_secrets=redact_secrets,
            schema_properties=schema_properties,
            schema_secret=schema_secret,
        )

    if isinstance(value, str):
        if redact_secrets:
            return redact_text(value, max_bytes=max_string_bytes)
        return truncate_utf8(value, max_bytes=max_string_bytes)

    if isinstance(value, int):
        return value

    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, (UUID, Decimal, PurePath)):
        return str(value)

    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{_type_name(value)}: {len(value)} bytes>"

    if depth >= max_depth:
        return f"<{_type_name(value)}>"

    obj_id = id(value)
    if obj_id in seen:
        return f"<Circular {_type_name(value)}>"

    seen.add(obj_id)
    try:
        if isinstance(value, dict):
            result: dict[str, Any] = {}
            truncated = False
            for index, (key, nested_value) in enumerate(islice(dict.items(value), max_items + 1)):
                if index >= max_items:
                    truncated = True
                    break
                key_name = _safe_key_name(
                    key,
                    max_string_bytes=max_string_bytes,
                    redact_secrets=redact_secrets,
                )
                sensitive = redact_secrets and is_sensitive_key(key)
                is_schema_def = (
                    schema_properties
                    and isinstance(nested_value, dict)
                    and any(
                        isinstance(schema_k, str) and schema_k in _SCHEMA_KEYS
                        for schema_k in dict.keys(nested_value)
                    )
                )
                if (sensitive and not is_schema_def) or (
                    schema_secret and key_name in _SCHEMA_CREDENTIAL_FIELDS
                ):
                    result[key_name] = _REDACTED
                else:
                    result[key_name] = _serialize_value(
                        nested_value,
                        seen=seen,
                        depth=depth + 1,
                        max_depth=max_depth,
                        max_items=max_items,
                        max_string_bytes=max_string_bytes,
                        redact_secrets=redact_secrets,
                        schema_properties=key_name in {"properties", "$defs", "definitions"},
                        schema_secret=sensitive if is_schema_def else schema_secret,
                    )
            if truncated:
                result["__truncated_items__"] = True
            return result

        if isinstance(value, (list, tuple, set, frozenset)):
            if isinstance(value, list):
                iterator = list.__iter__(value)
            elif isinstance(value, tuple):
                iterator = tuple.__iter__(value)
            elif isinstance(value, set):
                iterator = set.__iter__(value)
            else:
                iterator = frozenset.__iter__(value)
            items: list[Any] = []
            truncated = False
            for index, nested_value in enumerate(islice(iterator, max_items + 1)):
                if index >= max_items:
                    truncated = True
                    break
                items.append(
                    _serialize_value(
                        nested_value,
                        seen=seen,
                        depth=depth + 1,
                        max_depth=max_depth,
                        max_items=max_items,
                        max_string_bytes=max_string_bytes,
                        redact_secrets=redact_secrets,
                    )
                )
            if truncated:
                items.append(f"<... truncated at {max_items} items>")
            return items

        if not isinstance(value, type):
            model_dump = _safe_bound_method(value, "model_dump")
            if model_dump is not None:
                try:
                    dumped = model_dump()
                except Exception:
                    return f"<{_type_name(value)}>"
                return _serialize_value(
                    dumped,
                    seen=seen,
                    depth=depth + 1,
                    max_depth=max_depth,
                    max_items=max_items,
                    max_string_bytes=max_string_bytes,
                    redact_secrets=redact_secrets,
                )

            tolist = _safe_bound_method(value, "tolist")
            if tolist is not None:
                try:
                    converted = tolist()
                except Exception:
                    return f"<{_type_name(value)}>"
                return _serialize_value(
                    converted,
                    seen=seen,
                    depth=depth + 1,
                    max_depth=max_depth,
                    max_items=max_items,
                    max_string_bytes=max_string_bytes,
                    redact_secrets=redact_secrets,
                )

            if is_dataclass(value):
                dc_result: dict[str, Any] = {}
                dc_fields = fields(value)
                for index, field in enumerate(dc_fields):
                    if index >= max_items:
                        dc_result["__truncated_items__"] = True
                        break
                    if redact_secrets and is_sensitive_key(field.name):
                        dc_result[field.name] = _REDACTED
                        continue
                    try:
                        field_val = getattr(value, field.name)
                    except Exception:
                        dc_result[field.name] = f"<{_type_name(value)}>"
                        continue
                    dc_result[field.name] = _serialize_value(
                        field_val,
                        seen=seen,
                        depth=depth + 1,
                        max_depth=max_depth,
                        max_items=max_items,
                        max_string_bytes=max_string_bytes,
                        redact_secrets=redact_secrets,
                    )
                return dc_result
    finally:
        seen.discard(obj_id)

    return f"<{_type_name(value)}>"


def serialize_value(
    value: Any,
    *,
    max_depth: int = _MAX_SERIALIZATION_DEPTH,
    max_items: int = _MAX_COLLECTION_ITEMS,
    max_string_bytes: int = _MAX_STRING_BYTES,
    redact_secrets: bool = True,
) -> Any:
    """Convert payload values into bounded, JSON-serializable structures."""
    return _serialize_value(
        value,
        seen=set(),
        depth=0,
        max_depth=max(0, max_depth),
        max_items=max(0, max_items),
        max_string_bytes=max(0, max_string_bytes),
        redact_secrets=redact_secrets,
    )
