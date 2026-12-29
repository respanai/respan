"""Native Gateway formats and Span-03. No telemetry initialization."""

from contextlib import AsyncExitStack, ExitStack
import json
import os
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import httpx
from ._client_tracing import Tracing
from ._streams import SyncStreams
from .span03 import AsyncSpan, Span

_DEFAULT = "https://gateway.respan.ai"


def _config(api_key, gateway_url):
    key = (api_key or os.getenv("RESPAN_API_KEY", "")).strip()
    if not key or "\n" in key or "\r" in key:
        raise ValueError("Set RESPAN_API_KEY or pass api_key")
    url = (gateway_url or os.getenv("RESPAN_GATEWAY_URL") or _DEFAULT).rstrip("/")
    return key, url


def _request(path, body, stream):
    if path == "gemini":
        model = body.pop("model")
        if not model:
            raise ValueError("model is required")
        suffix = "streamGenerateContent?alt=sse" if stream else "generateContent"
        path = f"/v1beta/models/{quote(model, safe='')}:{suffix}"
    elif stream:
        body["stream"] = True
    return path, body


class _Events:
    def __init__(self):
        self.lines = []

    def feed(self, line):
        if line.startswith("data:"):
            self.lines.append(line[5:].lstrip())
        elif not line and self.lines:
            raw = "\n".join(self.lines)
            self.lines.clear()
            return raw
        return None


class _Endpoint:
    def __init__(self, client, path):
        self._client, self._path = client, path

    def create(self, *, stream=False, **body: Any):
        path, data = _request(self._path, body, stream)
        if stream:
            return self._client._stream(path, data)
        return self._client._post(path, data)


class _Models:
    def __init__(self, client):
        self._endpoint = _Endpoint(client, "gemini")

    def generate_content(self, *, model: str, contents, **options):
        return self._endpoint.create(model=model, contents=contents, **options)

    def generate_content_stream(self, *, model: str, contents, **options):
        return self._endpoint.create(
            model=model, contents=contents, stream=True, **options
        )


class _Resources:
    def _bind(self):
        self.chat = SimpleNamespace(completions=_Endpoint(self, "/v1/chat/completions"))
        self.responses = _Endpoint(self, "/v1/responses")
        self.messages = _Endpoint(self, "/v1/messages")
        self.models = _Models(self)


class Respan(_Resources):
    def __init__(self, api_key: str | None = None, *, gateway_url: str | None = None):
        key, url = _config(api_key, gateway_url)
        self.streams = SyncStreams(key, url)
        self.span03 = Span(api_key=key, base_url=url)
        self._http = httpx.Client(
            base_url=url, headers={"Authorization": f"Bearer {key}"}, timeout=120
        )
        self.tracing = Tracing(key)
        self._bind()

    def watch(self, source, questions, **options):
        return self.span03.watch(source, questions, **options)

    def _post(self, path, body):
        return self._http.post(path, json=body).raise_for_status().json()

    def _stream(self, path, body):
        events = _Events()
        with self._http.stream("POST", path, json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                data = events.feed(line)
                if data == "[DONE]":
                    return
                if data:
                    yield json.loads(data)

    def close(self):
        with ExitStack() as stack:
            stack.callback(self.tracing._close)
            stack.callback(self._http.close)
            stack.callback(self.span03.close)
            stack.callback(self.streams._close)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class AsyncRespan(_Resources):
    def __init__(self, api_key: str | None = None, *, gateway_url: str | None = None):
        key, url = _config(api_key, gateway_url)
        self.span03 = AsyncSpan(api_key=key, base_url=url)
        self.streams = SimpleNamespace(
            create=self.span03.create_stream,
            get=self.span03.get_stream,
            delete=self.span03.delete_stream,
            connect=self.span03.connect,
        )
        self._http = httpx.AsyncClient(
            base_url=url, headers={"Authorization": f"Bearer {key}"}, timeout=120
        )
        self.tracing = Tracing(key)
        self._bind()

    def watch(self, source, questions, **options):
        return self.span03.watch(source, questions, **options)

    async def _post(self, path, body):
        return (await self._http.post(path, json=body)).raise_for_status().json()

    async def _stream(self, path, body):
        events = _Events()
        async with self._http.stream("POST", path, json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                data = events.feed(line)
                if data == "[DONE]":
                    return
                if data:
                    yield json.loads(data)

    async def aclose(self):
        async with AsyncExitStack() as stack:
            stack.push_async_callback(self.tracing._aclose)
            stack.push_async_callback(self._http.aclose)
            stack.push_async_callback(self.span03.aclose)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.aclose()
