"""Transfer tests use synthetic files, never real human labels or baseline writes."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zipfile


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "metadata_transfer", ROOT / "scripts/release/transfer_week1_metadata.py")
transfer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transfer)


class MetadataTransfer(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.archive = self.root / "evidence.zip"
        self.manifest = b"pair_id,transcript\r\nfixture_1,test-only\r\n"
        self.write("artifacts/part1_maithili_full/baseline_pipeline_manifest.csv", self.manifest)
        self.write("artifacts/baseline_tts_3060_minimal_v4/training_completed.json", b'{"fixture":true}\n')
        self.write("notebooks/example.py", b"# synthetic source fixture\n")

    def write(self, path, data):
        path = self.repo / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def collect(self):
        with contextlib.redirect_stdout(io.StringIO()):
            transfer.collect(self.repo, self.archive)

    def test_collection_excludes_audio_weights_caches_and_environments(self):
        for path in ("artifacts/part4_week1/audio.wav", "artifacts/part4_week1/weights.pt",
                     "artifacts/baseline_tts_3060_minimal_v4/model/model.safetensors",
                     "notebooks/.venv/secret.json", "notebooks/vendor/unused.py",
                     "notebooks/__pycache__/cache.txt", "notebooks/.env.json"):
            self.write(path, b"must not transfer")
        self.collect()
        with zipfile.ZipFile(self.archive) as z:
            data = transfer.checked_members(z)
            names = z.namelist()
            self.assertEqual(z.read("Part_1/data/baseline_pipeline_manifest.csv"), self.manifest)
            self.assertIn("Source/notebooks/example.py", names)
            self.assertFalse(any(n.endswith((".wav", ".pt", ".safetensors")) for n in names))
            self.assertFalse(any(".venv" in n or "vendor/" in n or ".env" in n for n in names))
            self.assertTrue(data["missing"], "Absent evidence must be inventoried")

    def test_import_arranges_original_bytes_and_reports_hash_difference(self):
        self.collect()
        output = self.repo / "evaluation/dev/received"
        with contextlib.redirect_stdout(io.StringIO()):
            transfer.import_archive(self.archive, output, self.repo)
        self.assertEqual((output / "Part_1/data/baseline_pipeline_manifest.csv").read_bytes(), self.manifest)
        report = json.loads((self.repo / "evaluation/dev/ssh_import_reports/received.json").read_text())
        self.assertEqual(report["known_baseline_hash_checks"]["Part_1/data/baseline_pipeline_manifest.csv"], "DIFFERS")
        self.assertEqual(report["archive_sha256"], hashlib.sha256(self.archive.read_bytes()).hexdigest())
        self.assertFalse((output / "README.md").exists())
        with self.assertRaises(FileExistsError):
            transfer.import_archive(self.archive, output, self.repo)

    def test_import_never_writes_to_baselines(self):
        with self.assertRaises(ValueError):
            transfer.import_archive(self.archive, self.repo / "baselines/recovered", self.repo)
        self.assertFalse((self.repo / "baselines").exists())

    def test_authorised_baseline_recovery_is_transfer_only(self):
        self.collect()
        original = self.write("baselines/week1/submission/unchanged.txt", b"frozen fixture")
        output = self.repo / "baselines/week1/recovered_from_ssh/unique_transfer"
        with contextlib.redirect_stdout(io.StringIO()):
            transfer.import_archive(self.archive, output, self.repo)
        with zipfile.ZipFile(self.archive) as z:
            relative = {p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()}
            self.assertEqual(relative, set(z.namelist()), "Only transferred archive members belong here")
            for name in relative:
                self.assertEqual((output / name).read_bytes(), z.read(name))
        self.assertEqual(original.read_bytes(), b"frozen fixture")
        self.assertTrue((self.repo / "evaluation/dev/ssh_import_reports/unique_transfer.json").is_file())
        with self.assertRaises(FileExistsError):
            transfer.import_archive(self.archive, output, self.repo)

    def test_collect_never_writes_to_baselines_or_overwrites_archive(self):
        with self.assertRaises(ValueError):
            transfer.collect(self.repo, self.repo / "baselines/export.zip")
        self.collect()
        original = self.archive.read_bytes()
        with self.assertRaises(FileExistsError):
            transfer.collect(self.repo, self.archive)
        self.assertEqual(self.archive.read_bytes(), original)

    def test_bad_hash_rejected_before_any_import_is_written(self):
        self.collect()
        broken = self.root / "broken.zip"
        with zipfile.ZipFile(self.archive) as src, zipfile.ZipFile(broken, "w") as dst:
            for name in src.namelist():
                dst.writestr(name, b"changed" if name.endswith("example.py") else src.read(name))
        output = self.repo / "evaluation/dev/rejected"
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            transfer.import_archive(broken, output, self.repo)
        self.assertFalse(output.exists())

    def test_traversal_and_windows_case_collision_are_rejected(self):
        for index, names in enumerate((("../escape.txt",), ("Source/A.txt", "Source/a.txt"))):
            archive = self.root / f"unsafe{index}.zip"
            with zipfile.ZipFile(archive, "w") as z:
                for name in names:
                    z.writestr(name, b"fixture")
            with zipfile.ZipFile(archive) as z, self.assertRaises(ValueError):
                transfer.checked_members(z)

    def test_budget_limit_fails_without_writing_archive(self):
        with mock.patch.object(transfer, "MAX_TOTAL", 1), self.assertRaises(ValueError):
            self.collect()
        self.assertFalse(self.archive.exists())

    def test_restructured_source_layout_is_supported(self):
        # This is a synthetic fixture directory, never the repository baseline.
        original = self.repo / "notebooks/example.py"
        data = original.read_bytes()
        original.unlink()
        original.parent.rmdir()
        self.write("baselines/week1/reproduction/notebooks/example.py", data)
        self.collect()
        with zipfile.ZipFile(self.archive) as z:
            self.assertEqual(z.read("Source/notebooks/example.py"), data)

    def test_old_venv_directory_does_not_hide_migrated_source(self):
        original = self.repo / "notebooks/example.py"
        data = original.read_bytes()
        original.unlink()
        self.write("notebooks/.venv/ignored.txt", b"environment fixture")
        self.write("baselines/week1/reproduction/notebooks/example.py", data)
        self.collect()
        with zipfile.ZipFile(self.archive) as z:
            self.assertEqual(z.read("Source/notebooks/example.py"), data)

    def test_real_collect_cli_works_with_shallow_tmp_script_path(self):
        # Reproduce /tmp/<helper>.py ancestry even when this test runs on Windows.
        source = ROOT / "scripts/release/transfer_week1_metadata.py"
        launcher = (
            "import sys; from pathlib import Path; "
            "source=Path(sys.argv[1]).read_text(encoding='utf-8'); "
            "fake=str(Path(Path.cwd().anchor)/'tmp'/'remote_helper.py'); "
            "sys.argv=[fake,'collect','--repo',sys.argv[2],'--archive',sys.argv[3]]; "
            "exec(compile(source,fake,'exec'),{'__name__':'__main__','__file__':fake})"
        )
        result = subprocess.run([sys.executable, "-B", "-c", launcher,
                                 str(source), str(self.repo), str(self.archive)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.archive.is_file())
        with zipfile.ZipFile(self.archive) as z:
            transfer.checked_members(z)

    @unittest.skipUnless(shutil.which("powershell") or shutil.which("pwsh"),
                         "PowerShell is needed to test the Windows transfer wrapper")
    def test_powershell_wrapper_stops_before_download_on_failure(self):
        # Mock all transport commands; this test never contacts SSH.
        destination = self.repo / "scripts/release/fetch_week1_metadata.ps1"
        destination.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "scripts/release/fetch_week1_metadata.ps1", destination)
        log = self.root / "transport_calls.txt"
        quote = lambda p: str(p).replace("'", "''")
        shell = shutil.which("powershell") or shutil.which("pwsh")
        for failed_step in ("upload", "collect"):
            with self.subTest(failed_step=failed_step):
                if log.exists():
                    log.unlink()
                code = (
                    "function global:scp { Add-Content -LiteralPath '" + quote(log) + "' -Value 'scp'; "
                    "$global:LASTEXITCODE = " + ("1" if failed_step == "upload" else "0") + " }; "
                    "function global:ssh { Add-Content -LiteralPath '" + quote(log) + "' -Value 'ssh'; $global:LASTEXITCODE = 42 }; "
                    "function global:python { Add-Content -LiteralPath '" + quote(log) + "' -Value 'python' }; "
                    "& '" + quote(destination) + "'"
                )
                result = subprocess.run([shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", code],
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("Evidence ready:", result.stdout)
                expected = ["scp"] if failed_step == "upload" else ["scp", "ssh"]
                self.assertEqual(log.read_text(encoding="utf-8-sig").splitlines(), expected)


if __name__ == "__main__":
    unittest.main()
