"""Original-file uploads. Only numbered parts and reads can be replayed."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlencode

import httpx

from .errors import SpanError
from .protocol import (
    FrameResult,
    classify_http_error,
    frame_result,
    is_finite_number,
    validate_server_message,
)
from .questions import question_kind

SINGLE_LIMIT = 500_000_000


def invalid(message: str) -> SpanError:
    return SpanError(message, code="protocol_error")


class Results:
    def __init__(self, config: dict[str, Any], fps: int):
        self.fps = fps
        self.kinds = {q["id"]: question_kind(q) for q in config["questions"]}
        self.next = 0

    def accept(self, raw: str | bytes) -> tuple[str, dict[str, Any]]:
        kind, msg = validate_server_message(raw, self.kinds)
        if kind == "dropped":
            # A numbered drop takes the place of that frame's result.
            if "seq" in msg:
                if msg["seq"] != self.next:
                    raise invalid("invalid video timestamp or sequence")
                self.next += 1
            return kind, msg
        if kind == "result":
            ms = msg.get("video_ms", msg["seq"] * 1000 / self.fps)
            if not is_finite_number(ms) or ms < 0 or msg["seq"] != self.next:
                raise invalid("invalid video timestamp or sequence")
            self.next += 1
            return kind, frame_result(msg, ms / 1000)
        return kind, msg


async def _chunks(path: Path) -> AsyncGenerator[bytes]:
    with path.open("rb") as file:
        while chunk := await asyncio.to_thread(file.read, 256 * 1024):
            yield chunk


class VideoUpload:
    def __init__(
        self,
        http: httpx.AsyncClient,
        base: str,
        headers: dict[str, str],
        request: Callable[..., Awaitable[httpx.Response]],
    ):
        self.http, self.base, self.headers, self.request = (
            http,
            base + "/v1/streams/videos",
            headers,
            request,
        )

    async def run(
        self, path: Path, config: dict[str, Any], results: Results
    ) -> AsyncGenerator[FrameResult, None]:
        size = (await asyncio.to_thread(path.stat)).st_size
        if not size:
            raise SpanError("empty video", code="invalid_config")
        query = "?" + urlencode(
            dict(
                model=config["model"],
                res=config["res"],
                fps=results.fps,
                questions=json.dumps(
                    config["questions"], ensure_ascii=False, separators=(",", ":")
                ),
            )
        )
        if size <= SINGLE_LIMIT:
            headers = {
                **self.headers,
                "Content-Type": "application/octet-stream",
                "Content-Length": str(size),
            }
            async with (
                aclosing(_chunks(path)) as chunks,
                self.http.stream(
                    "POST",
                    self.base + query,
                    headers=headers,
                    content=chunks,
                    follow_redirects=False,
                ) as response,
            ):
                if response.is_success:
                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        kind, msg = results.accept(line)
                        if kind == "ended":
                            return
                        if isinstance(msg, FrameResult):
                            yield msg
                    raise invalid("video upload ended without an ended message")
                if response.status_code != 413:
                    await response.aread()
                    raise classify_http_error(response.status_code, response.text)
        async with aclosing(self.multipart(path, size, query, results)) as rows:
            async for row in rows:
                yield row

    async def _json(self, method: str, url: str) -> dict[str, Any]:
        resp = await self.request(method, url, allow_retry=method == "GET")
        try:
            data: Any = resp.json()
            if isinstance(data, dict):
                return cast(dict[str, Any], data)
        except ValueError:
            pass
        raise invalid("invalid video job response")

    async def multipart(
        self, path: Path, size: int, query: str, results: Results
    ) -> AsyncGenerator[FrameResult, None]:
        job = await self._json("POST", self.base + "/uploads" + query)
        uid = job.get("id")
        minimum, limit = job.get("min_part_bytes"), job.get("max_parts")
        if (
            not isinstance(uid, str)
            or not re.fullmatch("[a-zA-Z0-9_-]+", uid)
            or type(minimum) is not int
            or minimum <= 0
            or type(limit) is not int
            or limit <= 0
        ):
            raise invalid("invalid multipart parameters")
        part_size = max(minimum, (size + limit - 1) // limit)
        if part_size > 64 * 1024**2:
            raise invalid("video requires parts over 64 MiB")
        upload = self.base + "/uploads/" + uid
        with path.open("rb") as file:
            for i, pos in enumerate(range(0, size, part_size), 1):
                length = min(part_size, size - pos)
                body = await asyncio.to_thread(file.read, length)
                if len(body) != length:
                    raise invalid("video changed during upload")
                await self.request(
                    "PUT",
                    f"{upload}/parts/{i}",
                    content=body,
                    extra_headers={"Content-Type": "application/octet-stream"},
                )
            if file.read(1):
                raise invalid("video changed during upload")
        await self._json("POST", upload + ":complete")
        url = self.base + "/" + uid
        while True:
            status = await self._json("GET", url)
            if status.get("status") not in ("processing", "done"):
                raise invalid("video job failed: " + str(status.get("error")))
            while True:
                page = await self._json("GET", f"{url}/results?after={results.next}&limit=500")
                data = page.get("data")
                if not isinstance(data, list) or (not data and page.get("has_more")):
                    raise invalid("invalid video page")
                for item in cast(list[Any], data):
                    kind, msg = results.accept(json.dumps(item))
                    if kind == "dropped" and "seq" in msg:
                        continue
                    if not isinstance(msg, FrameResult):
                        raise invalid("unexpected video job record")
                    yield msg
                if page.get("next_after") != results.next:
                    raise invalid("invalid video cursor")
                if not page.get("has_more"):
                    break
            if status["status"] == "done":
                if status.get("results") != results.next:
                    raise invalid("incomplete video job")
                return
            await asyncio.sleep(1)
