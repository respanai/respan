"""Run one SDK probe against a fresh, loopback-only Gateway."""

import collections
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

routes = {
    "/v1/chat/completions": "messages",
    "/v1/responses": "input",
    "/v1/messages": "messages",
    "/v1beta/models/gemini:generateContent": "contents",
    "/v1beta/models/gemini:streamGenerateContent": "contents",
}



class Gateway(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            self.check()
        except (AssertionError, ValueError, KeyError, TypeError, IndexError) as error:
            self.server.errors.append(repr(error))
            self.send_error(400)

    def check(self):
        url = urlsplit(self.path)
        assert self.headers["Authorization"] == "Bearer test-only"
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if url.path == "/v1/streams/videos":
            assert body == self.server.video
            params = parse_qs(url.query)
            assert params["model"] == ["span-03"]
            q = json.loads(params["questions"][0])[0]
            rows = [
                {
                    "type": "result",
                    "seq": i,
                    "video_ms": i * 200,
                    "answers": [
                        {
                            "question": q["id"],
                            "value": {"yes_no": True},
                            "confidence": 0.99,
                            "heatmap": None,
                        }
                    ],
                }
                for i in range(82)
            ]
            rows.append({"type": "ended", "reason": "client_end", "duration_s": 16.4})
            self.server.calls["watch"] += 1
            return self.reply(
                200, "application/x-ndjson", "".join(json.dumps(r) + "\n" for r in rows)
            )
        data = json.loads(body)
        if data.get("model") == "reject":
            self.server.calls["error"] += 1
            return self.reply(429, "application/json", '{"error":"rate_limit"}')
        field = routes[url.path]
        assert (
            data[field]
            == {
                "messages": [{"role": "user", "content": "hello"}],
                "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
                "input": "a",
            }[field]
        )
        if url.path == "/v1/messages":
            assert data["max_tokens"] == 8
        if field == "contents":
            assert "model" not in data and "stream" not in data
            stream = "streamGenerateContent" in url.path
            assert url.query == ("alt=sse" if stream else "")
        else:
            assert data["model"] == "test"
            stream = data.get("stream", False)
        self.server.calls[url.path, stream] += 1
        if stream:
            return self.reply(
                200,
                "text/event-stream",
                ': heartbeat\r\nevent: delta\r\ndata: {"n":1,\r\ndata: "text":"你好"}\r\n\r\ndata: {"n":2}\n\ndata: [DONE]\n\n',
            )
        self.reply(200, "application/json", '{"ok":true}')

    def reply(self, status, kind, payload):
        payload = payload.encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        for i in range(0, len(payload), 7 if kind == "text/event-stream" else 4096):
            self.wfile.write(
                payload[i : i + 7]
                if kind == "text/event-stream"
                else payload[i : i + 4096]
            )


def probe(path):
    with ThreadingHTTPServer(("127.0.0.1", 0), Gateway) as server:
        server.calls = collections.Counter()
        server.errors = []
        server.video = path.read_bytes()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        env = dict(
            os.environ,
            RESPAN_API_KEY="test-only",
            RESPAN_GATEWAY_URL=f"http://127.0.0.1:{server.server_port}",
            VIDEO=str(path),
        )
        result = subprocess.run(sys.argv[1:], env=env, timeout=90, check=False)
        server.shutdown()
        assert not server.errors, server.errors
        result.check_returncode()
        expected = collections.Counter({"watch": 1, "error": 1})
        for route in routes:
            for stream in (False, True):
                if "models/" in route and stream != ("streamGenerateContent" in route):
                    continue
                expected[route, stream] += 1
        assert expected == server.calls, (
            expected - server.calls,
            server.calls - expected,
        )
        print(sys.argv[1], path.name, "PASS: 4 JSON, 4 SSE, 429, 82 Span-03 results")


if __name__ == "__main__":
    probe(Path(__file__).parent / "spec/mock-server/test.mp4")
    if extra := os.getenv("RESPAN_TEST_FORMATS"):
        for path in sorted(Path(extra).glob("test.*")):
            probe(path)
