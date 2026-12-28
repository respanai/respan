"""Reject SDK dependencies on the framework, allowing only the standalone media runtime."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    "python-sdks/respan/pyproject.toml",
    "python-sdks/respan/src",
    "javascript-sdks/respan/package.json",
    "javascript-sdks/respan/src",
    "go-sdks/respan",
    "java-sdks/respan/pom.xml",
    "java-sdks/respan/src/main",
    "rust-sdks/respan/Cargo.toml",
    "rust-sdks/respan/Cargo.lock",
    "rust-sdks/respan/src",
    "cpp-sdks/respan/CMakeLists.txt",
    "cpp-sdks/respan/include",
    "cpp-sdks/respan/src",
    "cpp-sdks/respan/respan.cpp",
    "cpp-sdks/respan/respan.hpp",
    "cpp-sdks/respan/cmake",
)


def main():
    for name in SOURCES:
        root = ROOT / name
        for path in root.rglob("*") if root.is_dir() else [root]:
            if "build" in path.parts or not path.is_file() or path.suffix in {".pyc", ".md"}:
                continue
            source = path.read_bytes().lower()
            source = source.replace(b"https://github.com/respanai/openwatch/releases/download/v", b"")
            source = re.sub(rb"openwatch(?:[-_]media(?:_bin|_offline)?|-gst-vp9)\b", b"", source)
            if b"openwatch" in source:
                raise SystemExit(f"Unexpected framework reference in {path.relative_to(ROOT)}")
    print("PASS: no OpenWatch dependency in the six SDKs")


if __name__ == "__main__":
    main()
