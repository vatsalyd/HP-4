"""Real subprocess handoff with 600 generated test clips and a 200-item pack."""
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/fixtures"))
from part1_fixture import make_pool


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "Requires real Parquet I/O; run on SSH")
class PreparationCLI(unittest.TestCase):
    def test_preflight_extract_resume_dev200_and_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            config, source, _ = make_pool(repo, shards=3, per_shard=200)
            config.update(dev_count=200, calibration_count=100,
                          dev_targets={"empty_original": 150, "nonempty_original": 40, "restricted_marker": 10})
            config_path = repo / "fixture_config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            base = [sys.executable, "-B", str(ROOT / "scripts/data/prepare_part1.py")]
            common = ["--repo", str(repo), "--config", str(config_path), "--run-dir", "runs/part1_data/cli_test"]
            environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            def run(command, *extra, expected=0):
                result = subprocess.run(base + [command] + common + list(extra), cwd=repo,
                                        capture_output=True, text=True, encoding="utf-8", env=environment)
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                return result
            run("preflight", "--shards-dir", str(source))
            run("extract", "--shards-dir", str(source), "--max-shards", "1")
            self.assertFalse((repo / config["manifest_dir"] / "source_inventory.csv").exists())
            run("extract", "--shards-dir", str(source))
            bad_baseline = repo / "wrong_baseline.csv"
            bad_baseline.write_text("incorrect", encoding="utf-8")
            run("select-dev", "--baseline-manifest", str(bad_baseline), expected=1)
            self.assertFalse((repo / config["dev_dir"]).exists())
            run("select-dev")
            root = repo / config["dev_dir"]
            report = json.loads((root / "selection.json").read_text())
            self.assertEqual(report["items"], 200)
            self.assertEqual(report["actual_counts_by_split"]["calibration"],
                             {"empty_original": 75, "nonempty_original": 20, "restricted_marker": 5})
            self.assertEqual(report["actual_counts_by_split"]["audit"],
                             {"empty_original": 75, "nonempty_original": 20, "restricted_marker": 5})
            self.assertEqual(report["frozen_baseline_overlap"]["status"], "not_checked")
            all_ids = set()
            for split in ("calibration", "audit"):
                with (root / split / "clips.csv").open(encoding="utf-8", newline="") as stream:
                    clips = list(csv.DictReader(stream))
                self.assertEqual(len(clips), 100)
                self.assertFalse(all_ids & {r["source_id"] for r in clips})
                all_ids.update(r["source_id"] for r in clips)
                self.assertEqual(len(list((root / split / "audio").glob("*.wav"))), 100)
            sheet = root / "audit/reviewer_A.csv"
            sheet.write_bytes(sheet.read_bytes() + b"human work must survive")
            before = sheet.read_bytes()
            run("select-dev", expected=1)
            self.assertEqual(sheet.read_bytes(), before)
            self.assertFalse((repo / "baselines").exists())

    def test_help_and_missing_input_have_no_download_side_effects(self):
        with tempfile.TemporaryDirectory() as directory:
            base = [sys.executable, "-B", str(ROOT / "scripts/data/prepare_part1.py")]
            help_result = subprocess.run(base + ["--help"], cwd=directory, capture_output=True)
            self.assertEqual(help_result.returncode, 0)
            bad_result = subprocess.run(base + ["extract"], cwd=directory, capture_output=True)
            self.assertEqual(bad_result.returncode, 2)
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
