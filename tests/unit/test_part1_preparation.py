"""Real local PCM/Parquet I/O tests; no network, model, GPU or human scores."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests/fixtures"))
from rime.common.artifacts import active_path, atomic_stream, sha256_file, single_writer
from rime.part1_data import preparation as prep
from part1_fixture import make_pool, pcm_bytes


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class PreparationHelpers(unittest.TestCase):
    def test_default_source_and_dev_contract(self):
        config = prep.load_config(ROOT / "configs/part1_data/source_and_dev.json")
        self.assertEqual((config["expected_shards"], config["expected_source_rows"]), (146, 259081))
        self.assertEqual((config["dev_count"], config["calibration_count"]), (200, 100))
        self.assertEqual(sum(config["dev_targets"].values()), 200)

    def test_reject_bad_configuration(self):
        config = prep.load_config(ROOT / "configs/part1_data/source_and_dev.json")
        for update in ({"source_revision": "main"}, {"dev_count": 300},
                       {"calibration_count": 200}, {"raw_dir": "data/raw/x", "unexpected": True}):
            with self.subTest(update=update), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "config.json"
                path.write_text(json.dumps({**config, **update}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    prep.load_config(path)

    def test_protected_and_traversing_paths_fail(self):
        for value in ("baselines/week1/new", "data/raw/../../baselines/new", str(ROOT / "data/raw/x"), "data/raw"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                active_path(ROOT, value, "data/raw")
        # A caller cannot make the protected tree writable by redefining --repo.
        with self.assertRaises(ValueError):
            active_path(ROOT / "baselines/week1", "data/raw/new", "data/raw")

    def test_atomic_failure_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "result.json"
            target.write_bytes(b"original")
            with self.assertRaises(RuntimeError):
                with atomic_stream(target) as stream:
                    stream.write("partial")
                    raise RuntimeError("interrupted")
            self.assertEqual(target.read_bytes(), b"original")
            self.assertEqual(list(Path(directory).glob("*.partial")), [])

    def test_os_lock_prevents_second_writer_and_releases(self):
        with tempfile.TemporaryDirectory() as directory:
            with single_writer(directory):
                with self.assertRaises(RuntimeError):
                    with single_writer(directory):
                        self.fail("Second writer acquired the lock")
            with single_writer(directory):
                pass

    def test_wav_validation_and_transcript_classification(self):
        info = prep.inspect_wav(pcm_bytes())
        self.assertEqual(info["sample_rate"], 16000)
        self.assertEqual(info["channels"], 1)
        self.assertAlmostEqual(float(info["duration_seconds"]), 0.01)
        with self.assertRaises(ValueError):
            prep.inspect_wav(pcm_bytes()[:-2])
        self.assertEqual(prep.transcript_group(None), "empty_original")
        self.assertEqual(prep.transcript_group("  "), "empty_original")
        self.assertEqual(prep.transcript_group("x [INAUDIBLE] y"), "restricted_marker")
        self.assertEqual(prep.transcript_group("हम मैथिली बजैत छी"), "nonempty_original")

    def test_dev200_deterministic_unique_and_speaker_isolated(self):
        config = prep.load_config(ROOT / "configs/part1_data/source_and_dev.json")
        rows = [dict(source_id=f"item_{i:04d}", audio_status="validated_pcm_wav", speaker_id=f"speaker_{i // 2}",
                     audio_sha256=hashlib.sha256(str(i).encode()).hexdigest(),
                     transcript_group=list(config["dev_targets"])[i % 3]) for i in range(1000)]
        selected, _ = prep.choose_dev(rows, config)
        self.assertEqual(selected, prep.choose_dev(list(reversed(rows)), config)[0])
        self.assertEqual(len(selected), 200)
        self.assertEqual(len({r["audio_sha256"] for r in selected}), 200)
        speakers = {split: {r["speaker_id"] for r in selected if r["split"] == split}
                    for split in ("calibration", "audit")}
        self.assertFalse(speakers["calibration"] & speakers["audit"])
        self.assertEqual(sum(r["split"] == "audit" for r in selected), 100)
        self.assertNotEqual(selected, prep.choose_dev(rows, {**config, "dev_seed": config["dev_seed"] + 1})[0])

    def test_dev_shortfall_is_error_not_silent_smaller_set(self):
        config = prep.load_config(ROOT / "configs/part1_data/source_and_dev.json")
        with self.assertRaises(ValueError):
            prep.choose_dev([], config)

    def test_runbook_uses_real_cli_and_explicit_partial_scope(self):
        text = (ROOT / "docs/Part_1_Data_Preparation_SSH.md").read_text(encoding="utf-8")
        for command in ("prepare_part1.py preflight", "prepare_part1.py extract", "prepare_part1.py select-dev"):
            self.assertIn(command, text)
        self.assertIn("--max-shards 1", text)
        self.assertIn("--baseline-manifest", text)
        self.assertIn("not a PS quota", text)
        self.assertIn("does not run ASR", text)
        self.assertIn("dev_reserved.csv", text)

    def test_duplicate_and_unknown_speakers_do_not_leak_audio(self):
        config = prep.load_config(ROOT / "configs/part1_data/source_and_dev.json")
        rows = [dict(source_id=f"item_{i}", audio_status="validated_pcm_wav", speaker_id="",
                     audio_sha256=f"hash_{i}", transcript_group="empty_original") for i in range(1000)]
        rows += [dict(rows[0], source_id="conflicting_duplicate", speaker_id="known")]
        chosen, _ = prep.choose_dev(rows, config)
        self.assertNotIn("hash_0", {r["audio_sha256"] for r in chosen})
        self.assertEqual(len({r["audio_sha256"] for r in chosen}), 200)


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "PyArrow unavailable; real Parquet tests must run on SSH")
class LocalParquetPreparation(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.repo = Path(self.temporary.name)
        self.config, self.source, self.records = make_pool(self.repo)
        self.run = "runs/part1_data/test_source"
        self.paths = prep.locations(self.repo, self.config, self.run)

    def preflight(self):
        return prep.preflight(self.repo, self.config, self.source, self.run)

    def extract(self, **kwargs):
        return prep.extract(self.repo, self.config, self.source, self.run, **kwargs)

    def test_full_extraction_keeps_empty_marker_and_native_text(self):
        report = self.preflight()
        self.assertEqual(report["source_rows"], 30)
        self.assertGreater(report["audio_column_uncompressed_bytes_estimate"], 0)
        result = self.extract()
        self.assertEqual(result["source_rows"], 30)
        self.assertEqual(result["extracted_originals"], 30)
        rows = read_csv(self.paths["manifests"] / "source_inventory.csv")
        self.assertEqual({r["transcript_group"] for r in rows}, set(self.config["dev_targets"]))
        for index, row in enumerate(rows):
            self.assertEqual(row["original_transcript"], self.records[index]["transcript"])
            self.assertEqual((self.repo / row["audio_path"]).read_bytes(), self.records[index]["audio"]["bytes"])
        job = read_csv(self.paths["manifests"] / "asr_job_manifest.csv")
        self.assertEqual(len(job), 30)
        self.assertTrue(all(r["processing_status"] == "not_processed" for r in job))

    def test_missing_shard_wrong_snapshot_and_wrong_count_fail(self):
        with self.assertRaises(ValueError):
            prep.preflight(self.repo, self.config, self.repo / "unverified", self.run)
        with self.assertRaises(ValueError):
            prep.preflight(self.repo, {**self.config, "expected_source_rows": 31}, self.source, self.run)
        next(self.source.glob("*.parquet")).unlink()
        with self.assertRaises(ValueError):
            self.preflight()

    def test_diagnostic_limit_then_resume_is_byte_identical(self):
        self.preflight()
        result = self.extract(max_shards=1)
        self.assertFalse(result["complete_pool_inventory"])
        self.assertFalse((self.paths["manifests"] / "source_inventory.csv").exists())
        self.assertEqual(self.extract()["status"], "complete")
        before = sha256_file(self.paths["manifests"] / "source_inventory.csv")
        self.assertEqual(self.extract()["status"], "complete")
        self.assertEqual(before, sha256_file(self.paths["manifests"] / "source_inventory.csv"))

    def test_actual_mid_shard_interruption_resumes_without_id_loss(self):
        self.preflight()
        original = prep._iter_records
        def interrupted(path):
            for index, record in enumerate(original(path)):
                if index == 3:
                    raise KeyboardInterrupt()
                yield record
        with patch.object(prep, "_iter_records", interrupted), self.assertRaises(KeyboardInterrupt):
            self.extract()
        db = sqlite3.connect(self.paths["run"] / "progress.sqlite3")
        self.assertEqual(db.execute("SELECT COUNT(*) FROM clips").fetchone()[0], 3)
        db.close()
        self.assertEqual(self.extract()["extracted_originals"], 30)
        rows = read_csv(self.paths["manifests"] / "source_inventory.csv")
        self.assertEqual(len({r["source_id"] for r in rows}), 30)
        attempts = json.loads((self.paths["run"] / "attempts.json").read_text())
        self.assertEqual([a["status"] for a in attempts], ["failed", "complete"])

    def test_missing_extracted_file_is_recovered_but_corruption_is_not_overwritten(self):
        self.preflight()
        self.extract()
        row = read_csv(self.paths["manifests"] / "source_inventory.csv")[0]
        path = self.repo / row["audio_path"]
        expected = path.read_bytes()
        path.unlink()
        self.extract()
        self.assertEqual(path.read_bytes(), expected)
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.extract()
        self.assertEqual(path.read_bytes(), b"changed")
        status = json.loads((self.paths["run"] / "extraction_status.json").read_text())
        self.assertEqual(status["status"], "failed")
        with self.assertRaises(ValueError):
            prep.select_dev(self.repo, self.config, self.run)

    def test_changed_source_code_or_receipt_cannot_be_reused(self):
        self.preflight()
        with patch.object(prep, "code_identity", return_value={"changed": "123"}), self.assertRaises(ValueError):
            self.extract()
        first = next(self.source.glob("*.parquet"))
        original = first.read_bytes()
        first.write_bytes(original + b"changed")
        with self.assertRaises(ValueError):
            self.extract()
        first.write_bytes(original)
        receipt_file = self.paths["run"] / "run.json"
        receipt = json.loads(receipt_file.read_text())
        receipt["identity"]["shards"][0]["sha256"] = "0" * 64
        receipt_file.write_text(json.dumps(receipt))
        with self.assertRaises(ValueError):
            self.extract()

    def test_another_run_cannot_claim_output_directories(self):
        self.preflight()
        with self.assertRaises(FileExistsError):
            prep.preflight(self.repo, self.config, self.source, "runs/part1_data/another")

    def test_bad_audio_is_preserved_and_accounted_for(self):
        other = self.repo / "bad_pool"
        config, source, _ = make_pool(other, broken=True)
        prep.preflight(other, config, source, self.run)
        report = prep.extract(other, config, source, self.run)
        self.assertEqual(report["status"], "complete_with_source_failures")
        self.assertEqual(report["extracted_originals"], 30)
        self.assertEqual(report["failed_or_unsupported"], 1)
        paths = prep.locations(other, config, self.run)
        failure = read_csv(paths["manifests"] / "source_failures.csv")[0]
        self.assertEqual((other / failure["audio_path"]).read_bytes(), b"RIFFbroken")
        self.assertEqual(len(read_csv(paths["manifests"] / "asr_job_manifest.csv")), 29)

    def test_review_export_has_blank_labels_and_reservations_and_refuses_overwrite(self):
        self.preflight()
        self.extract()
        result = prep.select_dev(self.repo, self.config, self.run)
        self.assertEqual(result["items"], 10)
        self.assertEqual(result["known_speakers_overlap"], 0)
        self.assertEqual(result["coverage_by_split"]["audit"]["known_speakers"], 5)
        self.assertEqual(result["coverage_by_split"]["audit"]["districts"], {"unknown": 5})
        private = read_csv(self.paths["dev"] / "selection_private.csv")
        for split in ("calibration", "audit"):
            root = self.paths["dev"] / split
            labels = read_csv(root / "reviewer_A.csv")
            self.assertEqual(len(labels), 5)
            for row in labels:
                self.assertTrue((root / row["audio_path"]).is_file())
                self.assertEqual(set(row) - {"source_id", "audio_path"},
                                 set(prep.REVIEW_COLUMNS) - {"source_id", "audio_path"})
                self.assertTrue(all(row[c] == "" for c in prep.REVIEW_COLUMNS if c not in {"source_id", "audio_path"}))
                match = next(r for r in private if r["source_id"] == row["source_id"])
                self.assertEqual(sha256_file(root / row["audio_path"]), match["audio_sha256"])
        reserved = read_csv(self.paths["manifests"] / "dev_reserved.csv")
        self.assertEqual({r["audio_sha256"] for r in reserved}, {r["audio_sha256"] for r in private})
        sheet = self.paths["dev"] / "calibration/reviewer_A.csv"
        sheet.write_bytes(sheet.read_bytes() + b"human work")
        before = sheet.read_bytes()
        with self.assertRaises(FileExistsError):
            prep.select_dev(self.repo, self.config, self.run)
        self.assertEqual(sheet.read_bytes(), before)

    def test_review_export_interruption_does_not_publish_partial_pack(self):
        self.preflight()
        self.extract()
        original = prep.write_csv
        def fail_second_sheet(path, rows, columns):
            if Path(path).name == "reviewer_B.csv":
                raise RuntimeError("simulated export interruption")
            return original(path, rows, columns)
        with patch.object(prep, "write_csv", fail_second_sheet), self.assertRaises(RuntimeError):
            prep.select_dev(self.repo, self.config, self.run)
        self.assertFalse(self.paths["dev"].exists())
        self.assertEqual(prep.select_dev(self.repo, self.config, self.run)["items"], 10)

    def test_baseline_overlap_reports_hash_membership_without_editing_baseline(self):
        self.preflight()
        self.extract()
        rows = read_csv(self.paths["manifests"] / "source_inventory.csv")
        selected, _ = prep.choose_dev(rows, self.config)
        fake_baseline = self.repo / "fixture_baseline.csv"
        fake_baseline.write_text("audio_sha256\n" + selected[0]["audio_sha256"] + "\n", encoding="utf-8")
        original = fake_baseline.read_bytes()
        # Fixture-only pin: it is never presented as a real baseline or score.
        with patch.object(prep, "BASELINE_MANIFEST_SHA256", sha256_file(fake_baseline)):
            report = prep.select_dev(self.repo, self.config, self.run, baseline_manifest=fake_baseline)
        self.assertEqual(report["frozen_baseline_overlap"]["selected_clips_in_frozen_baseline"], 1)
        self.assertEqual(fake_baseline.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
