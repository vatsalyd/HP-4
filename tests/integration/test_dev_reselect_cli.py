"""Actual CLI handoff: a majority-NA pool, v1 preservation and a new 200 pack."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests/fixtures"))
from rime.common.artifacts import sha256_file
from rime.part1_data.dev_reselect import read_csv
from part1_fixture import make_pool


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "Requires real Parquet I/O; run on SSH")
class ReselectionCLI(unittest.TestCase):
    def test_majority_na_pool_extraction_v1_and_v2_handoff(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            config, source, _ = make_pool(repo, shards=3, per_shard=400)
            config.update(dev_count=200, calibration_count=100,
                          dev_targets={"empty_original": 150, "nonempty_original": 40, "restricted_marker": 10})
            for shard in sorted(source.glob("*.parquet")):
                rows = pq.read_table(shard).to_pylist()
                for i, row in enumerate(rows):
                    if i % 100 < 62:
                        row["speakerID"] = "NA"
                        if i % 2:
                            row["audio"] = dict(rows[i - 1]["audio"])
                pq.write_table(pa.Table.from_pylist(rows), shard)
            config_path = repo / "fixture_config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            common = ["--repo", str(repo), "--config", str(config_path), "--run-dir", "runs/part1_data/cli"]
            environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            def run(script, args, expected=0):
                result = subprocess.run([sys.executable, "-B", str(ROOT / script)] + args + common,
                                        cwd=repo, capture_output=True, text=True, encoding="utf-8", env=environment)
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                return result
            script = "scripts/data/prepare_part1.py"
            run(script, ["preflight", "--shards-dir", str(source)])
            run(script, ["extract", "--shards-dir", str(source)])
            run(script, ["select-dev"])
            v1 = repo / config["dev_dir"]
            old_report = json.loads((v1 / "selection.json").read_text())
            self.assertEqual(old_report["unknown_speaker_items"], 0)  # Reproduces the original bug.
            inventory = repo / config["manifest_dir"] / "source_inventory.csv"
            protected = [p for p in v1.rglob("*") if p.is_file()] + [inventory,
                         repo / config["manifest_dir"] / "dev_reserved.csv", config_path,
                         repo / "runs/part1_data/cli/run.json"]
            before = {p: sha256_file(p) for p in protected}
            report = json.loads(run("scripts/data/reselect_dev.py", []).stdout)
            self.assertEqual((report["items"], report["calibration"], report["audit"]), (200, 100, 100))
            self.assertEqual(report["pool_speaker_metadata"]["unknown_items"], 744)
            self.assertEqual(report["pool_speaker_metadata"]["unknown_raw_values"], {"NA": 744})
            for split in ("calibration", "audit"):
                self.assertGreater(report["coverage_by_split"][split]["unknown_speaker_items"], 0)
            v2 = repo / "evaluation/dev/part1_maithili_200_v2"
            selected = read_csv(v2 / "selection_private.csv", ["source_id", "audio_sha256", "split"])
            old = read_csv(v1 / "selection_private.csv", ["source_id", "audio_sha256"])
            self.assertFalse({r["audio_sha256"] for r in old} &
                             {r["audio_sha256"] for r in selected if r["split"] == "audit"})
            self.assertEqual(before, {p: sha256_file(p) for p in protected})
            run("scripts/data/reselect_dev.py", [], expected=1)
            self.assertEqual(report["reservation_sha256"], sha256_file(repo / report["reservation_manifest"]))
            reserved = read_csv(repo / report["reservation_manifest"], ["source_id", "audio_sha256"])
            self.assertGreater(len(reserved), len({r["audio_sha256"] for r in reserved}),
                               "All original rows sharing reserved audio must be excluded")
            self.assertFalse((repo / "baselines").exists())

    def test_help_and_incomplete_input_do_not_publish_a_pack(self):
        with tempfile.TemporaryDirectory() as directory:
            base = [sys.executable, "-B", str(ROOT / "scripts/data/reselect_dev.py")]
            result = subprocess.run(base + ["--help"], cwd=directory, capture_output=True)
            self.assertEqual(result.returncode, 0)
            result = subprocess.run(base + ["--repo", directory], cwd=directory, capture_output=True)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
