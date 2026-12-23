#!/usr/bin/env bash
# Each executable is given a loopback URL and a dummy key. No live inference.
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if [[ "${RESPAN_TEST_FORMATS:-}" == 1 ]]; then
  export RESPAN_TEST_FORMATS="$tmp/formats"
  mkdir -p "$RESPAN_TEST_FORMATS"
  for ext in mov mkv avi webm; do
    codec=copy
    if [[ "$ext" == webm ]]; then codec=libvpx-vp9; fi
    ffmpeg -v error -i tests/models/spec/mock-server/test.mp4 -an -c:v "$codec" "$RESPAN_TEST_FORMATS/test.$ext"
  done
fi
probe() { python3 tests/models/gateway.py "$@"; }
python3 tests/models/check_boundaries.py

export PYTHONPATH="$PWD/python-sdks/respan/src${PYTHONPATH:+:$PYTHONPATH}"
probe python3 tests/models/probe.py
probe python3 tests/models/probe.py async
(cd javascript-sdks/respan && npm run build)
probe node tests/models/probe.mjs

(cd go-sdks/respan && go build -o "$tmp/go" ../../tests/models/probe.go)
probe "$tmp/go"

mvn -q -f java-sdks/respan/pom.xml compile dependency:build-classpath -Dmdep.outputFile="$tmp/classpath"
cp="java-sdks/respan/target/classes:$(cat "$tmp/classpath")"
javac --release 17 -encoding UTF-8 -cp "$cp" -d "$tmp" tests/models/Probe.java
probe java -cp "$tmp:$cp" Probe

cargo build --locked --manifest-path rust-sdks/respan/Cargo.toml --example probe
probe "${CARGO_TARGET_DIR:-rust-sdks/respan/target}/debug/examples/probe"

build="${RESPAN_CPP_BUILD:-$tmp/build}"
cmake -S cpp-sdks/respan -B "$build" -DRESPAN_PROBE=ON
cmake --build "$build" --parallel 4
probe "$build/respan_probe"
