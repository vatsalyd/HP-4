"""Read-only checks for frozen evidence, references and Git byte preservation.

No model dependencies, downloads, baseline writes or generated review labels.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[2]
BASELINES = ROOT / "baselines"


def active_documents():
    return [ROOT / "AGENTS.md", ROOT / "README.md", ROOT / "archived/README.md",
            BASELINES / "week1/README.md", *sorted((ROOT / "docs").rglob("*.md"))]


def markdown_links(document):
    return re.findall(r"\[[^\]]+\]\(([^)]+)\)", document.read_text(encoding="utf-8"))


class RepositoryContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = json.loads((BASELINES / "week1/Local_Snapshot_SHA256.json")
                                  .read_text(encoding="utf-8"))["files"]

    def test_snapshot_has_unique_contained_paths(self):
        paths = [item["path"] for item in self.snapshot]
        self.assertTrue(paths, "The frozen snapshot must not become empty")
        self.assertEqual(len(paths), len(set(paths)))
        for relative in paths:
            with self.subTest(path=relative):
                self.assertTrue((ROOT / relative).resolve().is_relative_to(BASELINES.resolve()))

    def test_frozen_files_retain_original_bytes(self):
        for item in self.snapshot:
            with self.subTest(path=item["path"]):
                path = ROOT / item["path"]
                self.assertTrue(path.is_file(), "Recover missing evidence; do not change the snapshot")
                self.assertEqual(path.stat().st_size, item["bytes"])
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                self.assertEqual(digest.hexdigest(), item["sha256"],
                                 "Frozen bytes changed; never update expected hashes to hide it")

    @unittest.skipUnless(shutil.which("git"), "Git is required for attribute validation")
    def test_git_will_not_normalize_frozen_files(self):
        paths = [item["path"] for item in self.snapshot]
        result = subprocess.run(["git", "check-attr", "-z", "--stdin", "text"],
                                input=("\0".join(paths) + "\0").encode("utf-8"),
                                cwd=ROOT, capture_output=True, check=True)
        fields = result.stdout.decode("utf-8").rstrip("\0").split("\0")
        self.assertEqual(len(fields), 3 * len(paths))
        for index in range(0, len(fields), 3):
            path, attribute, value = fields[index:index + 3]
            with self.subTest(path=path):
                self.assertEqual(attribute, "text")
                self.assertEqual(value, "unset", "Keep baselines/** -text in .gitattributes")

    @unittest.skipUnless(shutil.which("git"), "Git is required for ignore validation")
    def test_frozen_evidence_can_be_included_in_a_clone(self):
        paths = [item["path"] for item in self.snapshot]
        result = subprocess.run(["git", "check-ignore", "--no-index", "-z", "--stdin"],
                                input=("\0".join(paths) + "\0").encode("utf-8"),
                                cwd=ROOT, capture_output=True)
        self.assertIn(result.returncode, (0, 1), result.stderr.decode(errors="replace"))
        self.assertFalse(result.stdout,
                         "Frozen evidence is ignored, so a clean clone cannot verify the snapshot")

    def test_active_local_reference_links_resolve(self):
        for document in active_documents():
            self.assertTrue(document.is_file(), str(document))
            for href in markdown_links(document):
                parsed = urlsplit(href)
                if parsed.scheme or parsed.netloc or not parsed.path:
                    continue
                target = document.parent / unquote(parsed.path)
                with self.subTest(document=str(document.relative_to(ROOT)), href=href):
                    self.assertTrue(target.exists(), "Active docs must follow the current layout")

    def test_discord_index_points_to_existing_unique_entries(self):
        document = ROOT / "docs/references/discord_clarifications.md"
        text = document.read_text(encoding="utf-8")
        anchors = re.findall(r'<a id="([^"]+)"></a>', text)
        self.assertTrue(anchors)
        self.assertEqual(len(anchors), len(set(anchors)))
        for href in markdown_links(document):
            if href.startswith("#"):
                with self.subTest(href=href):
                    self.assertIn(href[1:], anchors)

    def test_available_ssh_metadata_recoveries_remain_byte_identical(self):
        recoveries = sorted((BASELINES / "week1/recovered_from_ssh").glob("week1_small_*"))
        if not recoveries:
            self.skipTest("No local SSH metadata transfer is available on this machine")
        for recovery in recoveries:
            with self.subTest(recovery=recovery.name):
                inventory = json.loads((recovery / "inventory.json").read_text(encoding="utf-8"))
                self.assertEqual(inventory["format"], "rime-small-metadata-v1")
                expected = {item["path"] for item in inventory["files"]} | {"inventory.json"}
                actual = {p.relative_to(recovery).as_posix() for p in recovery.rglob("*") if p.is_file()}
                self.assertEqual(actual, expected, "Recovery folders must contain transferred originals only")
                for item in inventory["files"]:
                    target = (recovery / item["path"]).resolve()
                    self.assertTrue(target.is_relative_to(recovery.resolve()))
                    self.assertEqual(target.stat().st_size, item["bytes"])
                    self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), item["sha256"],
                                     "Never edit recovered originals or their recorded hashes")


if __name__ == "__main__":
    unittest.main()
