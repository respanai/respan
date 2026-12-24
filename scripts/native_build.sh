#!/usr/bin/env bash
# Run from a clean, disposable checkout. No registry credentials are required.
set -euo pipefail
sdk=$1
version=$2
python3 scripts/native_release.py stamp "$sdk" "$version"
root="$PWD"
cd "$sdk-sdks/respan"
case "$sdk" in
  go)
    go test -race ./...
    go mod verify
    git diff --exit-code -- go.mod go.sum
    ;;
  rust)
    cargo test --locked
    cargo publish --locked --dry-run --allow-dirty
    ;;
  java)
    mvn -B -ntp clean package
    for suffix in '' -sources -javadoc; do
      jar tf "target/respan-$version$suffix.jar" >/dev/null
    done
    ;;
  cpp)
    package="respan-cpp-$version"
    out=$(mktemp -d)
    mkdir "$out/$package"
    git ls-files -z -- . ':!tests' | tar -cf - --null -T - | tar -xf - -C "$out/$package"
    tar -czf "$root/$package.tar.gz" -C "$out" "$package"
    # Build the exact packaged sources, with the repository tests alongside.
    cp -R tests "$out/$package/"
    mkdir "$out/sdk"
    mv "$out/$package" "$out/sdk/respan"
    ln -s "$root/tests" "$out/tests"
    cmake -S "$out/sdk/respan" -B "$out/build" -DRESPAN_TESTS=ON
    cmake --build "$out/build" --parallel 3
    ctest --test-dir "$out/build" --output-on-failure
    ;;
esac
