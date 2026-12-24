#!/usr/bin/env bash
# Called only after successful CI on the exact main commit.
set -euo pipefail
sdk=$1
version=$2
tag="$sdk-sdks/respan/v$version"
sha=$(git rev-parse HEAD)
test "$GITHUB_REF" = refs/heads/main
test "$GITHUB_REPOSITORY" = respanai/respan
test "$sha" = "$RELEASE_SHA"
repo="repos/$GITHUB_REPOSITORY"
tag_source() {
  gh api "$repo/git/refs" -f ref="refs/tags/$tag" -f sha="$sha" --silent
}
download() {
  curl -fsSL --retry 35 --retry-delay 10 --retry-all-errors --max-time 60 "$1" -o "$2"
}
out=$(mktemp -d)
case "$sdk" in
  go)
    tag_source
    cd "$out"
    go mod init verify
    GOPROXY=https://proxy.golang.org,direct go get "github.com/respanai/respan/go-sdks/respan@v$version"
    go build github.com/respanai/respan/go-sdks/respan
    ;;
  cpp)
    file="respan-cpp-$version.tar.gz"
    sha256sum "$file" > SHA256SUMS
    gh release create "$tag" "$file" SHA256SUMS --target "$sha" --prerelease \
      --title "Respan C++ $version" --notes "Extract $file, add the folder with CMake add_subdirectory, and link respan::respan."
    gh release download "$tag" --dir "$out"
    (cd "$out" && sha256sum -c SHA256SUMS)
    cmp "$out/$file" "$file"
    ;;
  rust)
    cd rust-sdks/respan
    cargo publish --locked --allow-dirty
    download "https://static.crates.io/crates/respanai/respanai-$version.crate" "$out/sdk.crate"
    tar -xzf "$out/sdk.crate" -C "$out"
    cmp Cargo.toml "$out/respanai-$version/Cargo.toml.orig"
    diff -r src "$out/respanai-$version/src"
    tag_source
    ;;
  java)
    base="https://repo.maven.apache.org/maven2/ai/respan/respan/$version/respan-$version"
    download "$base.jar" "$out/sdk.jar"
    cmp "$out/sdk.jar" "java-sdks/respan/target/respan-$version.jar"
    download "$base.pom" "$out/sdk.pom"
    cmp "$out/sdk.pom" java-sdks/respan/pom.xml
    tag_source
    ;;
  *) exit 1 ;;
esac
