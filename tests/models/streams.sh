#!/usr/bin/env bash
# Run protocol and reconnection suites. Set RESPAN_MEDIA_BIN for camera tests.
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 tests/models/check_boundaries.py
if [[ -n "${RESPAN_MEDIA_BIN:-}" ]]; then
  test -x "$RESPAN_MEDIA_BIN"
  export RESPAN_MEDIA_BIN="$(cd "$(dirname "$RESPAN_MEDIA_BIN")" && pwd)/$(basename "$RESPAN_MEDIA_BIN")"
  export RESPAN_WATCH_VIDEO="$PWD/tests/models/spec/mock-server/test.mp4" RESPAN_RTSP_TEST=1
  # The upload fixture lasts 1s. Encoder tests require 2s at 5 fps.
  export RESPAN_TEST_VIDEO="$tmp/two-seconds.mp4"
  ffmpeg -v error -stream_loop 1 -i "$RESPAN_WATCH_VIDEO" -c copy "$RESPAN_TEST_VIDEO"
fi
(cd python-sdks/respan && PYTHONPATH=src python3 -m pytest -q tests/unit tests/integration/test_mock_server.py)
(cd javascript-sdks/respan && npm exec --yes --package=vitest@4.1.12 -- vitest run tests/integration/)
(cd go-sdks/respan && go test -count=1 -race ./...)
mvn -f java-sdks/respan/pom.xml test
cargo test --locked --manifest-path rust-sdks/respan/Cargo.toml
if [[ -n "${RESPAN_MEDIA_BIN:-}" ]]; then
  cargo test --locked --manifest-path rust-sdks/respan/Cargo.toml --test media -- --ignored
fi
build="${RESPAN_CPP_BUILD:-$tmp/build}"
cmake -S cpp-sdks/respan -B "$build" -DRESPAN_TESTS=ON
cmake --build "$build" --parallel 4
ctest --test-dir "$build" --output-on-failure
