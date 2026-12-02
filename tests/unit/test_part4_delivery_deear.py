"""Offline contract tests for the evaluation-only DeEAR delivery report."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "evaluation"))
sys.path.insert(0, str(ROOT / "src"))

import score_delivery_deear as delivery
from rime.part4_evaluator.contracts import CRITERIA, SCORE_FIELDS, ClipInput


def clip(clip_id: str) -> ClipInput:
    return ClipInput(clip_id, Path(f"{clip_id}.wav"), "ta", "text", None, "", "")


def good(_: Path) -> dict:
    return {
        "deear_arousal": 0.1, "deear_prosody": 0.2, "deear_nature": 0.3, "deear_expressive": 0.4,
        "duration_s": 2.0, "truncated": False,
    }


class DeliveryReportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.manifest = self.dir / "manifest.csv"

    def test_score_file_contract_has_no_delivery(self):
        self.assertEqual(SCORE_FIELDS, ("clip_id", "criterion", "score", "predicted_word"))
        self.assertEqual(CRITERIA, ("naturalness", "pronunciation", "speaker_similarity"))

    def test_report_keeps_ids_and_validation_status(self):
        out = self.dir / "delivery.csv"
        delivery.write_report(out, delivery.score_clips([clip("b"), clip("a")], good, "failed_check"))
        with out.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["clip_id"] for r in rows], ["b", "a"])
        self.assertEqual({r["validation_status"] for r in rows}, {"failed_check"})
        self.assertEqual(float(rows[0]["deear_nature"]), 0.3)
        delivery.check_output_path(out, self.manifest)  # a previous report may be replaced

    def test_failed_and_non_finite_clips_stay_blank(self):
        def scorer(path: Path) -> dict:
            if path.stem == "broken":
                raise RuntimeError("cannot decode")
            return {**good(path), "deear_nature": float("nan")}

        rows = delivery.score_clips([clip("broken"), clip("nan")], scorer, "x")
        for row in rows:
            self.assertEqual(row["status"], "failed")
            self.assertTrue(all(row[key] == "" for key in delivery.SCORE_KEYS))
        self.assertIn("cannot decode", rows[0]["detail"])

    def test_refuses_score_file_names_and_foreign_files(self):
        for name in ("score.csv", "Scores.CSV"):
            with self.assertRaises(ValueError):
                delivery.check_output_path(self.dir / name, self.manifest)
        other = self.dir / "results.csv"
        other.write_text(",".join(SCORE_FIELDS) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            delivery.check_output_path(other, self.manifest)
        with self.assertRaises(ValueError):
            delivery.check_output_path(self.manifest, self.manifest)

    def test_asset_hashes_are_enforced(self):
        (self.dir / "inference.py").write_bytes(b"pinned")
        expected = {"inference.py": hashlib.sha256(b"pinned").hexdigest()}
        delivery.verify_assets(self.dir, expected)
        (self.dir / "inference.py").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            delivery.verify_assets(self.dir, expected)
        with self.assertRaises(FileNotFoundError):
            delivery.verify_assets(self.dir, {"absent": "0"})

    def test_config_declares_evaluation_only(self):
        config = json.loads(delivery.DEFAULT_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(config["use"], "evaluation_only")
        self.assertTrue(config["validation_status"].startswith("failed_listener_validation"))


if __name__ == "__main__":
    unittest.main()
