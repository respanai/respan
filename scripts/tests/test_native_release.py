import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import native_release as release


class NativeReleaseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        override = patch.object(release, "git", self.git)
        override.start()
        self.addCleanup(override.stop)
        self.git("init", "-q")
        self.git("config", "tag.gpgSign", "false")
        self.git("config", "commit.gpgSign", "false")
        self.git("config", "user.name", "test")
        self.git("config", "user.email", "test@example.com")
        self.git("commit", "--allow-empty", "-qm", "initial")
        self.git("tag", release.FIRST)

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def change(self, filename):
        path = self.root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("change")
        self.git("add", filename)
        self.git("commit", "-qm", "edit")

    def test_independent_tag_and_retry(self):
        self.git("tag", "rust-sdks/respan/v0.1.0-alpha.10")
        self.git("tag", "rust-sdks/respan/v0.1.0-alpha.9")
        self.change("rust-sdks/respan/src/lib.rs")
        entries = release.plan("HEAD^", "HEAD")
        self.assertEqual([r["tag"] for r in entries], ["rust-sdks/respan/v0.1.0-alpha.11"])
        self.git("tag", entries[0]["tag"])
        self.assertEqual(release.plan("HEAD^", "HEAD"), [])

    def test_tests_only(self):
        self.change("go-sdks/respan/client_test.go")
        self.assertFalse(release.plan("HEAD^", "HEAD"))
        self.assertEqual(release.plan("HEAD^", "HEAD", preview=True)[0]["sdk"], "go")

    def test_shared_fixture_only_runs_ci(self):
        self.change("tests/models/spec/mock-server/server.mjs")
        self.assertFalse(release.plan("HEAD^", "HEAD"))
        self.assertEqual(len(release.plan("HEAD^", "HEAD", preview=True)), 4)

    def test_first_java_release_after_bootstrap(self):
        self.change("java-sdks/respan/pom.xml")
        self.assertEqual(release.plan("HEAD^", "HEAD")[0]["version"], "0.1.0-alpha.2")

    def test_repair_only_when_published_version_is_the_only_change(self):
        path = self.root / "cpp-sdks/respan/CMakeLists.txt"
        path.parent.mkdir(parents=True)
        path.write_text('set(RESPAN_SDK_VERSION "0.1.0-alpha.4")\n')
        self.git("add", ".")
        self.git("commit", "-qm", "before")
        self.git("tag", "cpp-sdks/respan/v0.1.0-alpha.5")
        path.write_text('set(RESPAN_SDK_VERSION "0.1.0-alpha.5")\n')
        self.git("commit", "-qam", "sync")
        self.assertEqual(release.plan("HEAD^", "HEAD"), [])
        self.assertEqual(len(release.plan("HEAD^", "HEAD", preview=True)), 1)
        path.write_text(path.read_text() + "add_library(respan client.cpp)\n")
        self.git("commit", "-qam", "build change")
        self.assertEqual(release.plan("HEAD~2", "HEAD")[0]["version"], "0.1.0-alpha.6")
