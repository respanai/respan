import asyncio
import os
import sys

import httpx
from respan.models import AsyncRespan, Respan

assert "respan_tracing" not in sys.modules


def cases(c):
    for endpoint, body in [
        (
            c.chat.completions,
            {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8},
        ),
        (c.responses, {"input": "a"}),
        (
            c.messages,
            {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8},
        ),
    ]:
        yield endpoint.create, dict(model="test", **body)
    yield (
        c.models.generate_content,
        {
            "model": "gemini",
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
        },
    )


def check(rows):
    assert rows == [{"n": 1, "text": "你好"}, {"n": 2}]


async def main():
    async with AsyncRespan() as c:
        for call, params in cases(c):
            assert (await call(**params))["ok"]
            check([x async for x in call(**params, stream=True)])
        try:
            await c.responses.create(model="reject")
        except httpx.HTTPStatusError as e:
            assert e.response.status_code == 429
        else:
            raise AssertionError()
        assert len([x async for x in c.watch(os.environ["VIDEO"], "Here?")]) == 82


if "async" in sys.argv:
    asyncio.run(main())
else:
    with Respan() as c:
        for call, params in cases(c):
            assert call(**params)["ok"]
            check(list(call(**params, stream=True)))
        try:
            c.responses.create(model="reject")
        except httpx.HTTPStatusError as e:
            assert e.response.status_code == 429
        else:
            raise AssertionError()
        assert len(list(c.watch(os.environ["VIDEO"], "Here?"))) == 82
