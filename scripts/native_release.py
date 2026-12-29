"""Plan independent native alpha releases and stamp an isolated build checkout."""
import argparse
import json
import re
import subprocess
from pathlib import Path

SDKS = ("go", "cpp", "rust", "java")
FIRST = "model-sdks/v0.1.0-alpha.1"
ALPHA = "0.1.0-alpha."


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def changed(sdk, paths):
    prefix = f"{sdk}-sdks/respan/"
    for path in paths:
        if not path.startswith(prefix):
            continue
        rel = path[len(prefix):]
        if rel.startswith(("tests/", "src/test/", "examples/")) or rel.endswith(("_test.go", ".md")):
            continue
        return True
    return False


def published(prefix):
    tags = git("tag", "--list", prefix + "*").splitlines()
    versions = {}
    for tag in tags:
        suffix = tag.removeprefix(prefix + ALPHA)
        if not suffix.isdecimal():
            raise ValueError(f"Review new native release series before publishing: {tag}")
        versions[int(suffix)] = tag
    return versions


def only_version_sync(sdk, paths, base, head, published_version):
    """A version-only repair after partial publication must not publish another build."""
    root = f"{sdk}-sdks/respan/"
    files = {"cpp": ["CMakeLists.txt"], "java": ["pom.xml"], "rust": ["Cargo.toml", "Cargo.lock"]}
    if sdk not in files or {p for p in paths if p.startswith(root)} != {root + f for f in files[sdk]}:
        return False
    for name in files[sdk]:
        path = root + name
        before = git("show", f"{base}:{path}")
        after = git("show", f"{head}:{path}")
        # Use the same uniquely identified package field as the publish job.
        expected, count = replace_version(sdk, name, before, published_version)
        if count != 1 or expected != after or before == after:
            return False
    return True


def plan(base, head, preview=False):
    paths = git("diff", "--name-only", "--no-renames", base, head).splitlines()
    infra = any(p.startswith(("scripts/native_", "tests/models/spec/",
                             ".github/workflows/publish.yml", ".github/workflows/ci.yml"))
                for p in paths)
    rows = []
    for sdk in SDKS:
        prefix = f"{sdk}-sdks/respan/v"
        if not changed(sdk, paths) and not (preview and (infra or any(
                p.startswith(prefix[:-1]) for p in paths))):
            continue
        versions = published(prefix)
        last = max(versions, default=1)
        previous = versions.get(last, FIRST)
        if not preview:
            # A retry or late CI completion must never republish an older commit.
            if git("merge-base", previous, head) == git("rev-parse", head + "^{commit}"):
                continue
            if git("merge-base", previous, head) != git("rev-parse", previous + "^{commit}"):
                raise ValueError(f"Unexpected history for {previous}")
            if versions and only_version_sync(sdk, paths, base, head, ALPHA + str(last)):
                continue
        version = ALPHA + str(last + 1)
        rows.append(dict(sdk=sdk, version=version, tag=prefix + version))
    return rows


def stamp(sdk, version):
    if not re.fullmatch(re.escape(ALPHA) + r"[1-9]\d*", version):
        raise ValueError(version)
    root = Path(f"{sdk}-sdks/respan")

    for name in VERSION_FIELDS[sdk]:
        path = root / name
        updated, count = replace_version(sdk, name, path.read_text(), version)
        if count != 1:
            raise ValueError(f"Expected exactly one SDK version in {path}")
        path.write_text(updated)


VERSION_FIELDS = {
    "go": {},
    "java": {"pom.xml": ("<artifactId>respan</artifactId>\n  <version>", "</version>")},
    "cpp": {"CMakeLists.txt": ('set(RESPAN_SDK_VERSION "', '")')},
    "rust": {
        "Cargo.toml": ('name = "respanai"\nversion = "', '"'),
        "Cargo.lock": ('name = "respanai"\nversion = "', '"'),
        "README.md": ("cargo add respanai@", "`"),
    },
}


def replace_version(sdk, name, text, version):
    before, after = VERSION_FIELDS[sdk][name]
    return re.subn(
        re.escape(before + ALPHA) + r"\d+" + re.escape(after),
        before + version + after, text,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("sync")
    p = commands.add_parser("plan")
    p.add_argument("base")
    p.add_argument("head")
    p.add_argument("--preview", action="store_true")
    p = commands.add_parser("stamp")
    p.add_argument("sdk", choices=SDKS)
    p.add_argument("version")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(args.base, args.head, args.preview)))
    elif args.command == "sync":
        for sdk in ("rust", "java", "cpp"):
            versions = published(f"{sdk}-sdks/respan/v")
            if versions:
                stamp(sdk, ALPHA + str(max(versions)))
    else:
        stamp(args.sdk, args.version)
