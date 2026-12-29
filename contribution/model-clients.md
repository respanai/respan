# Respan model clients

The clients send the provider's JSON format to the
hosted Respan Gateway. Each SDK contains its own Span-03 client, including the
WebSocket protocol, acknowledgement window, reconnect and replay logic, image
and video input, and response types. The model clients do not start tracing. The existing Python and JavaScript distributions still install their
observability dependencies on supported runtimes. Python 3.14 supports only model clients. Use Python 3.11–3.13 for tracing.

Set `RESPAN_API_KEY` in the server process. The gateway defaults to
`https://gateway.respan.ai`. To use a test deployment, set
`RESPAN_GATEWAY_URL` to its root without a trailing API version. The same
credentials and URL are passed to Span-03. Do not put a key in a browser bundle.

## Python

Install `python -m pip install 'respan-ai[models]'` in a Python 3.11–3.14
environment. Replace the model IDs with IDs available in your account.

```python
from respan.models import Respan

with Respan() as client:
    messages = [{"role": "user", "content": "Describe a red fox."}]
    chat = client.chat.completions.create(model="OPENAI_MODEL", messages=messages)
    response = client.responses.create(model="OPENAI_MODEL", input="Hello")
    message = client.messages.create(
        model="ANTHROPIC_MODEL", max_tokens=128, messages=messages
    )
    content = client.models.generate_content(
        model="GEMINI_MODEL",
        contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
    )
    for frame in client.watch("wildlife.mp4", questions="Is a fox visible?"):
        print(frame.t, frame.answers)
```

`watch()` keeps sending frames while it waits for results. A stream can produce fewer results than input frames, including none. Keep reading through the end of the stream to receive any remaining results. If you manage the WebSocket yourself, send frames and read results in separate tasks.

For async applications use `async with AsyncRespan() as client`. Await ordinary
requests. Use `async for` directly on a streaming call or on `client.watch(...)`.
Low-level WebSocket connections are available via `await client.streams.connect(...)`
on the async client. Close streams on early exit.

## TypeScript

Install with `npm install @respan/respan` and use Node.js 22.12 or later. The package includes Span-03 types
and the stream client under `@respan/respan/span03`. Node loads its capture
adapter on demand. Browser builds select the browser adapter instead.

```ts
import { Respan } from "@respan/respan/models";

const client = new Respan();
const events = await client.messages.create({
  model: "ANTHROPIC_MODEL",
  max_tokens: 128,
  messages: [{ role: "user", content: "Hello" }],
  stream: true,
});
for await (const event of events) console.log(event);
for await (const frame of client.watch("wildlife.mp4", "Is a fox visible?")) {
  console.log(frame);
}
```

## Watch a live HLS stream

Pass a public `.m3u8` URL directly to `watch`. The SDK reads the playlist
and forwards compressed segments to Span-03. This example uses the
[Unified Streaming demo channel](https://demo.unified-streaming.com/k8s/live/stable/live.isml/.m3u8)
and needs no local encoder or media package. With your Respan API key set,
running it sends video to the gateway and incurs inference usage.

### Python

```python
from respan.models import Respan

url = "https://demo.unified-streaming.com/k8s/live/stable/live.isml/.m3u8"

with Respan() as client:
    for i, frame in enumerate(client.watch(url, questions="Is a person visible?"), start=1):
        print(frame.t, frame.answers)
        if i == 5:
            break
```

### TypeScript (Node.js)

```ts
import { Respan } from "@respan/respan/models";

const url = "https://demo.unified-streaming.com/k8s/live/stable/live.isml/.m3u8";
const client = new Respan();

let count = 0;
for await (const frame of client.watch(url, "Is a person visible?")) {
  console.log(frame.t, frame.answers);
  if (++count === 5) break;
}
```

Both examples stop after five results. For continuous monitoring, remove
the break condition. To use your own feed, replace the URL with an
unencrypted HLS playlist accessible from the machine running the SDK.

## Other public test sources

Replace `url` in the examples above with a sample below. For RTSP, install
the [media worker](#span-03-ownership-and-capture) first. The
[public RTSP test server](https://github.com/Leone25/rtsp-test-stream)
loops a video. The three HLS samples below are on-demand playlists.
The two MDN clips show the same scene in different formats.

| Input | Source URL | Resolution |
|---|---|---|
| RTSP · H.264 | `rtsp://rtsp.enrico.wtf/big-buck-bunny` | 854 × 480 |
| HLS · MPEG-TS · H.264 | [Mux playback sample](https://test-streams.mux.dev/x36xhzz/x36xhzz.m3u8) | 1280 × 720 |
| HLS · MPEG-TS · H.264 | [Apple Bip Bop](https://devstreaming-cdn.apple.com/videos/streaming/examples/img_bipbop_adv_example_ts/master.m3u8) | 960 × 540 |
| HLS · fragmented MP4 · H.264 | [Shaka Angel One](https://storage.googleapis.com/shaka-demo-assets/angel-one-hls/hls.m3u8) | 768 × 576 |
| MP4 · H.264 | [MDN flower](https://interactive-examples.mdn.mozilla.net/media/cc0-videos/flower.mp4) | 960 × 540 |
| WebM · VP8 | [MDN flower](https://interactive-examples.mdn.mozilla.net/media/cc0-videos/flower.webm) | 960 × 540 |
| MP4 · H.264 | [W3C Sintel trailer](https://media.w3.org/2010/05/sintel/trailer.mp4) | 854 × 480 |
| MP4 · H.265 (HEVC) | [Chromium bear](https://raw.githubusercontent.com/chromium/chromium/main/media/test/data/bear-1280x720-hevc.mp4) | 1280 × 720 |
| MP4 · AV1 | [Chromium bear](https://raw.githubusercontent.com/chromium/chromium/main/media/test/data/bear-av1.mp4) | 320 × 240 |
| WebM · VP9 | [Chromium bear](https://raw.githubusercontent.com/chromium/chromium/main/media/test/data/bear-vp9.webm) | 320 × 240 |
| AVI · MPEG-4 Part 2 | [Chromium bear](https://raw.githubusercontent.com/chromium/chromium/main/media/test/data/bear.avi) | 320 × 192 |
| MPEG-TS file · H.264 | [Chromium bear](https://raw.githubusercontent.com/chromium/chromium/main/media/test/data/bear-1280x720.ts) | 1280 × 720 |
| JPEG | [W3C logo](https://www.w3.org/People/mimasa/test/imgformat/img/w3c_home.jpg) | 72 × 48 |

These samples were read with the Python SDK and checked by decoding a
frame locally. Gateway decoding and inference need separate verification.
Third-party endpoints can change. For HLS, use unencrypted playlists
with individual segment URLs. Byte-range playlists are unsupported.

## Native formats

The method selects the wire format. Responses are JSON values in that format,
not instances of provider SDK classes. Pass native request fields, including
Gemini's `contents` array and `generationConfig`. Use a bare model ID for Gemini.
The SDK puts it in the URL and leaves it out of the body. Streaming yields the
JSON data from each SSE event. The Gateway controls provider routing and retries.

| Language | OpenAI Chat / Responses | Anthropic | Gemini | Span-03 |
|---|---|---|---|---|
| [Python](../tests/models/probe.py) | `chat.completions.create` / `responses.create` | `messages.create` | `models.generate_content` | `watch` |
| [TypeScript](../tests/models/probe.mjs) | `chat.completions.create` / `responses.create` | `messages.create` | `models.generateContent` | `watch` |
| [Go](../tests/models/probe.go) | `Chat.Completions.Create` / `Responses.Create` | `Messages.Create` | `Models.GenerateContent` | `Watch` |
| [Java](../tests/models/Probe.java) | `chat().completions().create` / `responses().create` | `messages().create` | `models().generateContent` | `watch` |
| [Rust](../rust-sdks/respan/examples/probe.rs) | `chat().completions().create` / `responses().create` | `messages().create` | `models().generate_content` | `watch` |
| [C++](../tests/models/probe.cpp) | `chat.completions.create` / `responses.create` | `messages.create` | `models.generate_content` | `watch` |

For OpenAI and Anthropic pass `stream=True` in Python or `stream: true` in
TypeScript. The other clients provide a streaming method in place of create.
For Gemini use the corresponding generate-content-stream method. Go callbacks
return an error to stop. Java, Rust and C++ callbacks return false.

## Span-03 ownership and capture

The initial protocol implementation and regression fixtures were ported from
the Apache-2.0 OpenWatch SDK at commit `bbb2380`. The six Respan clients build
from the sources here. None imports the OpenWatch SDK. The standalone
`openwatch-media` runtime is optional. Use `0.1.0-alpha.11`
(`0.1.0a11` on PyPI). Python and Node also accept the alpha.10 and alpha.12 workers.

| Input | Default path | Local media worker |
|---|---|---|
| Video file | Upload original bytes to `/v1/streams/videos` for server conversion | No |
| Encoded stills or image sequence | Send images to the stream for server conversion | No |
| HTTP(S) HLS, MPEG-TS or MJPEG | Read locally and forward supported media packets or images | No |
| RTSP camera | Connect locally and forward supported compressed packets | Yes |
| Pre-encoded VP9 | Send frames on a connected stream | No |
| Local VP9 encoding | Opt in for a file or camera, or use WebCodecs in a supported browser | GStreamer or supported fallback |

The gateway determines which uploaded formats it can decode. Forwarding bytes
does not guarantee decoder support. RTSP credentials stay on the client.
For an offline deployment set `RESPAN_MEDIA_BIN` to the full path of
`openwatch-gst-vp9` and keep its plugins alongside it.

* Python can install `python -m pip install 'respan-ai[models,media]'`.
  Import `Vp9Source` and `Vp9FrameEncoder` from `respan.span03`.
* Node can install `npm install openwatch-media@0.1.0-alpha.11`.
  Import `Vp9Source` from `@respan/respan/node`. Browser apps can use
  `WebCodecsVp9Encoder` from `@respan/respan/span03` and a server-side
  `createSpanProxy` from `@respan/respan/next`.
* Go, Java and Rust look for the worker on PATH and in their cache, then
  download and verify the matching release archive only when needed.
  Set `RESPAN_MEDIA_OFFLINE=1` to disable downloads.
* C++ can bundle the worker with `-DRESPAN_INSTALL_MEDIA=ON`. For offline
  builds also set `-DRESPAN_MEDIA_DIR=/path/to/bin`.

The full protocol client is available through Python `client.span03`,
TypeScript `await client.span03()`, Go `client.Span03()`, Java and Rust
`client.span03()`, and C++ `client.streams()`. Use these for advanced
options, filters, events, timeline and stream lifecycle management.

Use `client.streams.create`, `get`, `delete` and `connect` on the async Python
and TypeScript clients. Go, Java and Rust expose equivalent methods on their
Streams resources. C++ exposes the native `client.streams().create_stream(...)`,
`get_stream`, `delete_stream` and `connect` methods. The transport owns ACKs
and replay. Applications can continue using `watch` without managing sockets.

## Local verification

Run `tests/models/run.sh` from a POSIX shell with Python and JS dependencies
installed, Node.js 22+, Go 1.22+, JDK 17+, Maven, Rust, CMake, a C++17 compiler,
libcurl and OpenSSL. Dependency installation may need network access. All
inference requests go to a local server with a dummy key.

Each probe checks the four HTTP paths, SSE, a 429 without retries and an upload
returning 82 synthetic results. Set `RESPAN_TEST_FORMATS=1` to generate MOV,
Matroska, AVI and WebM fixtures with FFmpeg in addition to MP4. The server
checks every byte of the uploaded file. These tests do not validate live models, media
decoding, camera capture or WebSocket reconnects.


Run `tests/models/streams.sh` for protocol, replay and mock-server tests.
Install pytest, pytest-asyncio, Pillow and NumPy in addition to the Python
models extra. The script uses Vitest through npm, Go's race detector, JUnit,
Cargo and CTest. Set `RESPAN_MEDIA_BIN` to the local executable to include VP9
and RTSP loopback tests. These tests also require FFmpeg on PATH. They exercise the worker with a test clip and
simulated cameras without sending data to a hosted model.
