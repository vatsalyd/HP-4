"""Speaker-placeholder regression and real byte-preserving review-pack tests.

Generated PCM fixtures are software inputs, not research speech or human labels.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests/fixtures"))
from rime.common.artifacts import sha256_file
from rime.part1_data import dev_reselect as dev
from rime.part1_data import preparation as prep
from part1_fixture import make_pool


def candidates(count=2000):
    return [dict(source_id=f"item_{i:05d}", audio_status="validated_pcm_wav",
                 speaker_id=("NA" if i % 100 < 62 else f"speaker_{i // 2}"),
                 audio_sha256=hashlib.sha256(str(i).encode()).hexdigest(),
                 transcript_group=("empty_original" if i % 10 < 7 else
                                   "nonempty_original" if i % 10 < 9 else "restricted_marker"))
            for i in range(count)]


class SpeakerGrouping(unittest.TestCase):
    def setUp(self):
        self.config = prep.load_config(ROOT / "configs/part1_data/source_and_dev.json")

    def test_explicit_placeholders_numeric_ids_and_raw_values(self):
        for value in (None, "", "  ", "NA", " na ", "N/A", "NaN", "null", "None", "UNKNOWN", "<NA>"):
            with self.subTest(value=value):
                self.assertEqual(dev.normalize_speaker(value), "")
        self.assertEqual(dev.normalize_speaker("0"), "0")
        self.assertEqual(dev.normalize_speaker(0), "0")
        self.assertEqual(dev.normalize_speaker(" Naresh "), "Naresh")
        self.assertNotEqual(dev.normalize_speaker("Speaker_A"), dev.normalize_speaker("speaker_a"))

    def test_na_majority_spreads_without_known_speaker_or_audio_leakage(self):
        rows = candidates()
        selected, targets, _ = dev.choose_reselection(rows, self.config, [], "unknown")
        self.assertEqual(selected, dev.choose_reselection(list(reversed(rows)), self.config, [], "unknown")[0])
        self.assertEqual(len(selected), 200)
        self.assertEqual(len({r["audio_sha256"] for r in selected}), 200)
        known = {}
        for split in ("calibration", "audit"):
            subset = [r for r in selected if r["split"] == split]
            self.assertEqual(len(subset), 100)
            self.assertGreater(sum(r["speaker_id_status"] == "unknown" for r in subset), 0)
            known[split] = {r["normalized_speaker_id"] for r in subset if r["normalized_speaker_id"]}
            self.assertEqual(sum(targets[split].values()), 100)
        self.assertFalse(known["calibration"] & known["audit"])
        self.assertTrue(all(r["speaker_id"] == "NA" for r in selected if r["speaker_id_status"] == "unknown"))

    def test_duplicate_audio_and_conflicting_speaker_metadata(self):
        rows = candidates()
        rows += [dict(rows[0], source_id="same_audio_placeholder_variant", speaker_id="n/a"),
                 dict(rows[1], source_id="conflicting_known_metadata", speaker_id="known")]
        selected, _, _ = dev.choose_reselection(rows, self.config, [], "unused")
        self.assertEqual(len({r["audio_sha256"] for r in selected}), 200)
        self.assertNotIn(rows[1]["audio_sha256"], {r["audio_sha256"] for r in selected})
        with self.assertRaisesRegex(ValueError, "Duplicate source IDs"):
            dev.choose_reselection(rows + [dict(rows[0])], self.config, [], "unused")

    def test_unknown_prior_use_protects_audio_and_known_speakers_from_audit(self):
        rows = candidates()
        old, _, _ = dev.choose_reselection(rows, self.config, [], "unused")
        for policy in ("unknown", "used"):
            new, _, exposure = dev.choose_reselection(rows, self.config, old, policy)
            audit = [r for r in new if r["split"] == "audit"]
            self.assertFalse({r["audio_sha256"] for r in old} & {r["audio_sha256"] for r in audit})
            old_speakers = {dev.normalize_speaker(r["speaker_id"]) for r in old} - {""}
            self.assertFalse(old_speakers & {r["normalized_speaker_id"] for r in audit})
            self.assertGreater(exposure["audit_candidates_withheld"], 0)
        self.assertEqual(old, dev.choose_reselection(rows, self.config, old, "unused")[0])
        with self.assertRaises(ValueError):
            dev.choose_reselection(rows, self.config, old, "not_recorded")

    def test_shortfall_and_changed_previous_audio_stop(self):
        with self.assertRaises(ValueError):
            dev.choose_reselection(candidates(10), self.config, [], "unknown")
        old = dict(candidates(1)[0], audio_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "Previous selection"):
            dev.choose_reselection(candidates(), self.config, [old], "unknown")

    def test_runbook_and_reference_handoff_explain_versioned_exclusions(self):
        for filename in ("docs/Part_1_Dev_Reselection_SSH.md", "docs/Part_1_Improved_Dataset_Implementation_Plan.md"):
            text = (ROOT / filename).read_text(encoding="utf-8")
            for phrase in ("reselect_dev.py", "part1_maithili_200_v2", "dev_reserved_part1_maithili_200_v2.csv",
                           "NA", "unknown", "baseline control"):
                with self.subTest(filename=filename, phrase=phrase):
                    self.assertIn(phrase, text)
        self.assertEqual(set(prep.code_identity()), {"src/rime/part1_data/preparation.py",
                         "src/rime/common/artifacts.py", "scripts/data/prepare_part1.py"})
        self.assertNotIn("src/rime/part1_data/dev_reselect.py", prep.code_identity())


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "Requires Parquet I/O; run on SSH")
class ReselectionArtifacts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        self.config, self.source, _ = make_pool(self.repo, shards=3, per_shard=100)
        self.run = "runs/part1_data/test_source"
        prep.preflight(self.repo, self.config, self.source, self.run)
        prep.extract(self.repo, self.config, self.source, self.run)
        prep.select_dev(self.repo, self.config, self.run)
        self.paths = prep.locations(self.repo, self.config, self.run)

    def reselect(self, **kwargs):
        return dev.reselect_dev(self.repo, self.config, self.run, **kwargs)

    def test_preserves_v1_receipts_raw_bytes_and_union_training_exclusions(self):
        originals = [*self.paths["raw"].rglob("*.wav"), *self.paths["dev"].rglob("*"),
                     self.paths["manifests"] / "dev_reserved.csv", self.paths["run"] / "run.json",
                     self.paths["manifests"] / "source_inventory.csv"]
        before = {p: sha256_file(p) for p in originals if p.is_file()}
        report = self.reselect()
        root = self.repo / dev.DEFAULT_DEV
        self.assertEqual(report["items"], 10)
        self.assertEqual(report["prior_exposure"]["prior_use"], "unknown")
        self.assertIn("cannot be guaranteed", report["speaker_policy"]["warning"])
        self.assertEqual(before, {p: sha256_file(p) for p in before})
        old = dev.read_csv(self.paths["dev"] / "selection_private.csv", prep.INVENTORY_COLUMNS)
        new = dev.read_csv(root / "selection_private.csv", prep.INVENTORY_COLUMNS + dev.EXTRA_COLUMNS)
        expected = {r["audio_sha256"] for r in old + new}
        ledger = self.repo / report["reservation_manifest"]
        self.assertEqual({r["audio_sha256"] for r in dev.read_csv(ledger, ["audio_sha256"])}, expected)
        self.assertEqual(sha256_file(ledger), report["reservation_sha256"])
        self.assertEqual(ledger.read_bytes(), (root / ledger.name).read_bytes())
        for split in ("calibration", "audit"):
            for row in dev.read_csv(root / split / "clips.csv", ["source_id", "audio_path", "audio_sha256"]):
                self.assertEqual(sha256_file(root / split / row["audio_path"]), row["audio_sha256"])
            for row in dev.read_csv(root / split / "reviewer_A.csv", prep.REVIEW_COLUMNS):
                self.assertTrue(all(row[c] == "" for c in prep.REVIEW_COLUMNS if c not in {"source_id", "audio_path"}))
        sheet = root / "calibration/reviewer_A.csv"
        sheet.write_bytes(sheet.read_bytes() + b"preserve reviewer work")
        reviewed = sheet.read_bytes()
        with self.assertRaises(FileExistsError):
            self.reselect()
        self.assertEqual(sheet.read_bytes(), reviewed)

    def test_changed_source_receipt_inventory_history_and_audio_block_publication(self):
        targets = [self.paths["run"] / "run.json", self.paths["manifests"] / "source_inventory.csv",
                   self.paths["dev"] / "selection_private.csv"]
        for path in targets:
            before = path.read_bytes()
            try:
                path.write_bytes(before + b"changed")
                with self.subTest(path=path), self.assertRaises((ValueError, json.JSONDecodeError)):
                    self.reselect()
                self.assertFalse((self.repo / dev.DEFAULT_DEV).exists())
            finally:
                path.write_bytes(before)
        with patch.object(prep, "code_identity", return_value={"changed": "identity"}), self.assertRaises(ValueError):
            self.reselect()
        for path in self.paths["raw"].rglob("*.wav"):
            path.write_bytes(b"changed audio")
        with self.assertRaises(ValueError):
            self.reselect()
        self.assertFalse((self.repo / dev.DEFAULT_DEV).exists())

    def test_interruption_after_ledger_publication_can_resume_without_overwrite(self):
        with patch.object(dev.os, "rename", side_effect=OSError("simulated interruption")), self.assertRaises(OSError):
            self.reselect()
        self.assertFalse((self.repo / dev.DEFAULT_DEV).exists())
        ledger = self.paths["manifests"] / "dev_reserved_part1_maithili_200_v2.csv"
        original = ledger.read_bytes()
        report = self.reselect()
        self.assertEqual(ledger.read_bytes(), original)
        self.assertEqual(sha256_file(ledger), report["reservation_sha256"])

    def test_foreign_ledger_and_protected_output_are_never_overwritten(self):
        ledger = self.paths["manifests"] / "dev_reserved_part1_maithili_200_v2.csv"
        ledger.write_bytes(b"foreign ledger")
        with self.assertRaises(ValueError):
            self.reselect()
        self.assertEqual(ledger.read_bytes(), b"foreign ledger")
        self.assertFalse((self.repo / dev.DEFAULT_DEV).exists())
        for output in ("baselines/week1/new", self.config["dev_dir"] + "/child", "evaluation/dev/../escape"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                self.reselect(dev_dir=output)

    def test_frozen_baseline_is_read_only_and_hash_checked(self):
        baseline = self.repo / "fixture_baseline.csv"
        baseline.write_text("audio_sha256\n" + "0" * 64 + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Baseline manifest differs"):
            self.reselect(baseline_manifest=baseline)
        before = baseline.read_bytes()
        # Fixture-only pin, never claimed to be actual baseline evidence.
        with patch.object(prep, "BASELINE_MANIFEST_SHA256", sha256_file(baseline)):
            report = self.reselect(baseline_manifest=baseline)
        self.assertEqual(report["frozen_baseline_overlap"]["status"], "checked")
        self.assertEqual(baseline.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
