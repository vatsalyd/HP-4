"""Families A-D quality scorers: signal measures, post-processing rules,
calibration-sheet adapter, feature-table join and the score CLI."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests/unit"))
from rime.part1_data import quality_calibration as qc
from rime.part1_data import quality_injection as qi
from rime.part1_data import quality_models as qm
from rime.part1_data import quality_postprocess as qp
from rime.part1_data import quality_signal as qs
from test_part1_audio_quality import voice

RATE = 16000


class SignalMeasures(unittest.TestCase):
    def test_noise_lowers_min_statistics_snr(self):
        x = voice()
        noisy = qi.add_at_snr(x, np.random.default_rng(0).standard_normal(len(x)), 0, RATE)
        self.assertGreater(qs.min_statistics(x, RATE)["ms_segsnr_db"] - qs.min_statistics(noisy, RATE)["ms_segsnr_db"], 5)

    def test_reverb_lowers_srmr(self):
        # Syllable-rate (4 Hz) modulated noise: the speech-envelope model SRMR assumes.
        t = np.arange(RATE * 4) / RATE
        x = np.random.default_rng(3).standard_normal(len(t)) * (0.5 - 0.5 * np.cos(2 * np.pi * 4 * t)) ** 2
        wet = qi.reverb(x, RATE, 1.0, np.random.default_rng(1))
        self.assertLess(qs.srmr(wet, RATE), qs.srmr(x, RATE))
        self.assertTrue(np.isnan(qs.srmr(x[:8000], RATE)))

    def test_dropout_and_click_detection(self):
        x = voice()
        base = qs.dropouts_and_clicks(x, RATE)
        y = x.copy()
        y[20000:20400] = 0.0
        for k in range(5):
            y[8000 + 6000 * k] += 0.6
        found = qs.dropouts_and_clicks(y, RATE)
        self.assertEqual(found["dropout_count"], base["dropout_count"] + 1)
        self.assertGreater(found["click_rate_per_s"], base["click_rate_per_s"])

    def test_lowpass_creates_shelf_and_holes(self):
        x = voice() + 0.01 * np.random.default_rng(2).standard_normal(48000)
        full, narrow = qs.codec_traces(x, RATE), qs.codec_traces(qi.lowpass(x, RATE, 3400.0), RATE)
        self.assertGreater(narrow["hf_shelf_drop_db"], full["hf_shelf_drop_db"] + 10)
        self.assertGreater(narrow["spectral_hole_ratio"], full["spectral_hole_ratio"])

    def test_loudness_reference_and_level_change(self):
        t = np.arange(RATE * 4) / RATE
        sine = np.sin(2 * np.pi * 997 * t)
        self.assertAlmostEqual(qs.loudness(sine, RATE)["loudness_lufs"], -3.01, delta=0.5)
        self.assertAlmostEqual(qs.loudness(0.1 * sine, RATE)["loudness_lufs"] - qs.loudness(sine, RATE)["loudness_lufs"],
                               -20.0, delta=0.05)

    def test_compute_columns_and_failures(self):
        out = qs.compute(voice(), RATE)
        self.assertEqual(set(out), set(qs.COLUMNS))
        with self.assertRaises(ValueError):
            qs.compute(np.array([]), RATE)
        with self.assertRaises(ValueError):
            qs.compute(np.array([np.nan] * 100), RATE)


class PostProcessing(unittest.TestCase):
    def test_tag_groups(self):
        out = qp.group_tag_scores({"Speech": 0.9, "Music": 0.2, "Car alarm": 0.7, "Speech synthesizer": 0.95,
                                   "Dog": 0.1})
        self.assertEqual(out["tag_vehicle"], 0.7)
        self.assertEqual(out["tag_speech"], 0.9)  # synthesizer is not human speech
        self.assertEqual(out["tag_nonspeech_max"], 0.7)
        self.assertEqual(out["tag_tv"], 0.0)

    def test_overlap_and_diarization(self):
        self.assertEqual(qp.overlap_summary(10.0, 2.5)["overlap_ratio"], 0.25)
        self.assertTrue(np.isnan(qp.overlap_summary(0.0, 0.0)["overlap_ratio"]))
        with self.assertRaises(ValueError):
            qp.overlap_summary(-1, 0)
        self.assertEqual(qp.diarization_summary({"A": 6.0, "B": 2.0}), {"n_speakers": 2, "dominant_share": 0.75})
        self.assertEqual(qp.diarization_summary({})["n_speakers"], 0)

    def test_embedding_consistency(self):
        same = qp.embedding_consistency([[1, 0], [1, 0.01], [1, -0.01]])
        mixed = qp.embedding_consistency([[1, 0], [0, 1], [1, 0]])
        self.assertGreater(same["spk_consistency_min"], mixed["spk_consistency_min"])
        self.assertTrue(np.isnan(qp.embedding_consistency([[1, 0]])["spk_consistency_mean"]))

    def test_brouhaha_uses_speech_frames(self):
        frames = [[0.9, 20, 10], [0.9, 10, 0], [0.1, -5, -20]]
        out = qp.brouhaha_summary(frames)
        self.assertEqual((out["brouhaha_snr_db"], out["brouhaha_c50_db"]), (15.0, 5.0))
        with self.assertRaises(ValueError):
            qp.brouhaha_summary([[1, 2]])

    def test_ctc_confidence(self):
        confident = np.log(np.array([[0.98, 0.01, 0.01], [0.01, 0.98, 0.01]]))
        unsure = np.log(np.full((2, 3), 1 / 3))
        a, b = qp.ctc_confidence(confident, blank_id=0), qp.ctc_confidence(unsure, blank_id=0)
        self.assertGreater(a["ctc_conf_mean"], 0.9)
        self.assertEqual(a["ctc_blank_ratio"], 0.5)
        self.assertGreater(b["ctc_entropy_mean"], a["ctc_entropy_mean"])

    def test_alignment_summary_flags_cut_off_end(self):
        cut = qp.alignment_summary([2, 10, 49], [-0.1, -0.2, -3.0], 50, 0.02, 1, 4)
        self.assertEqual(cut["align_end_gap_s"], 0.0)
        self.assertEqual(cut["align_oov_ratio"], 0.25)
        self.assertAlmostEqual(cut["align_low_conf_ratio"], 1 / 3, places=3)
        empty = qp.alignment_summary([], [], 50, 0.02, 0, 0)
        self.assertTrue(np.isnan(empty["align_logprob_mean"]))

    def test_cer_normalises_nfc_and_punctuation(self):
        decomposed, precomposed = "ड़", "ड़"
        self.assertEqual(qp.cer("ब" + precomposed + "ा।", "ब" + decomposed + "ा"), 0.0)
        self.assertEqual(qp.cer("abcd", "abxd"), 0.25)
        self.assertEqual(qp.cer("", "x"), 1.0)


class CalibrationAdapters(unittest.TestCase):
    def sheet(self, **values):
        row = {"source_id": "s1", "audio_path": "audio/s1.wav", "language": "maithili",
               "audio_usable": "yes", "overlapping_speakers": "no"}
        row.update(values)
        return row

    def test_calibration_sheet_mapping(self):
        out = qc.from_calibration_sheet([self.sheet(audio_usable="no", overlapping_speakers="yes", language="hindi")])[0]
        self.assertEqual((out["pair_id"], out["audio_clean"], out["no_overlap"], out["language_maithili"]),
                         ("s1", "0", "0", "0"))
        unsure = [self.sheet(audio_usable="uncertain")]
        self.assertEqual(qc.from_calibration_sheet(unsure)[0]["audio_clean"], "")
        self.assertEqual(qc.from_calibration_sheet(unsure, uncertain="bad")[0]["audio_clean"], "0")
        for bad in ({"audio_usable": "maybe"}, {"language": "nepali"}, {"overlapping_speakers": "some"}, {"source_id": ""}):
            with self.assertRaises(ValueError):
                qc.from_calibration_sheet([self.sheet(**bad)])

    def test_pass_all_uses_only_columns_present(self):
        merged = qc.merge_reviews([qc.from_calibration_sheet([self.sheet()])])
        self.assertIsNone(merged["s1"]["words_match"])
        self.assertEqual(merged["s1"]["pass_all"], 1)
        merged = qc.merge_reviews([qc.from_calibration_sheet([self.sheet(overlapping_speakers="yes")])])
        self.assertEqual(merged["s1"]["pass_all"], 0)

    def test_join_feature_tables(self):
        base = {"a": {"pair_id": "a", "audio_sha256": "h", "status": "ok", "x": "1"}}
        extra = {"a": {"pair_id": "a", "audio_sha256": "h", "status": "failed", "failure_reason": "boom", "y": ""}}
        joined = qc.join_feature_tables([base, extra])
        self.assertEqual(joined["a"]["status"], "ok")
        self.assertIn("failed", joined["a"]["scorer_status"])
        self.assertTrue(np.isnan(qc.to_float(joined["a"]["y"])))
        with self.assertRaises(ValueError):
            qc.join_feature_tables([base, {}])
        with self.assertRaises(ValueError):
            qc.join_feature_tables([base, {"a": dict(extra["a"], audio_sha256="other")}])
        with self.assertRaises(ValueError):
            qc.join_feature_tables([base, {"a": {"pair_id": "a", "x": "2"}}])

    def test_every_registered_direction_is_known_to_calibration(self):
        for scorer in qm.REGISTRY.values():
            self.assertTrue(set(scorer.DIRECTIONS) <= set(scorer.COLUMNS), scorer.NAME)
            for column, direction in scorer.DIRECTIONS.items():
                self.assertEqual(qc.DIRECTIONS[column], direction)

    def test_cohen_kappa(self):
        a = [{"pair_id": str(i), "audio_clean": v} for i, v in enumerate("1100")]
        self.assertEqual(qc.cohen_kappa(a, a)["kappa"], 1.0)
        flipped = [{"pair_id": str(i), "audio_clean": v} for i, v in enumerate("0011")]
        self.assertEqual(qc.cohen_kappa(a, flipped)["kappa"], -1.0)
        self.assertEqual(qc.cohen_kappa(a, [])["n"], 0)

    def test_unpinned_model_refused(self):
        with self.assertRaises(ValueError):
            qm._check_pin({"repo": "x/y", "revision": None})
        qm._check_pin({"repo": "x/y", "revision": None, "allow_unpinned": True})


class ScoreCommand(unittest.TestCase):
    def test_signal_scorer_end_to_end_with_failure_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "in/audio").mkdir(parents=True)
            rows = []
            for i in range(3):
                name = f"audio/c{i}.wav"
                if i < 2:
                    wavfile.write(repo / "in" / name, RATE, (voice(seed=i) * 32767).astype(np.int16))
                rows.append({"source_id": f"s{i}", "audio_path": name})
            with (repo / "in/clips.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["source_id", "audio_path"])
                writer.writeheader()
                writer.writerows(rows)
            done = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/data/audio_quality.py"), "--repo", str(repo),
                                   "score", "--scorer", "signal_extended", "--list", str(repo / "in/clips.csv"),
                                   "--id-column", "source_id", "--output", "evaluation/dev/s.csv"],
                                  capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(done.returncode, 0, done.stderr)
            with (repo / "evaluation/dev/s.csv").open(encoding="utf-8") as stream:
                out = {r["pair_id"]: r for r in csv.DictReader(stream)}
            self.assertEqual(out["s0"]["status"], "ok")
            self.assertNotEqual(out["s0"]["srmr"], "")
            self.assertEqual(out["s2"]["failure_reason"], "missing_file")
            receipt = json.loads((repo / "evaluation/dev/s.receipt.json").read_text(encoding="utf-8"))
            self.assertEqual((receipt["rows"], receipt["failed"]), (3, 1))
            bad = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/data/audio_quality.py"), "--repo", str(repo),
                                  "score", "--scorer", "nope", "--list", str(repo / "in/clips.csv"),
                                  "--id-column", "source_id", "--output", "evaluation/dev/n.csv"],
                                 capture_output=True, text=True, encoding="utf-8")
            self.assertNotEqual(bad.returncode, 0)


    def test_calibrate_with_two_calibration_sheets(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "cal/audio").mkdir(parents=True)
            clips, sheet_a, sheet_b = [], [], []
            for i in range(10):
                x = voice(seed=i)
                if i >= 6:
                    x = qi.normalize_peak(qi.add_at_snr(x, np.random.default_rng(i).standard_normal(len(x)), 0, RATE))
                name = f"audio/s{i}.wav"
                wavfile.write(repo / "cal" / name, RATE, (x * 32767).astype(np.int16))
                clips.append({"source_id": f"s{i}", "audio_path": name})
                base = {"source_id": f"s{i}", "audio_path": name, "language": "maithili", "overlapping_speakers": "no"}
                sheet_a.append(dict(base, audio_usable="no" if i >= 6 else "yes"))
                sheet_b.append(dict(base, audio_usable="uncertain" if i == 9 else ("no" if i >= 6 else "yes")))
            for name, rows in (("clips.csv", clips), ("reviewer_A.csv", sheet_a), ("reviewer_B.csv", sheet_b)):
                with (repo / "cal" / name).open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(reversed(rows))
            cli = [sys.executable, "-B", str(ROOT / "scripts/data/audio_quality.py"), "--repo", str(repo)]
            run = lambda *a: subprocess.run(cli + list(a), capture_output=True, text=True, encoding="utf-8")
            done = run("features", "--list", str(repo / "cal/clips.csv"), "--id-column", "source_id",
                       "--output", "evaluation/dev/q/base.csv")
            self.assertEqual(done.returncode, 0, done.stderr)
            done = run("score", "--scorer", "signal_extended", "--list", str(repo / "cal/clips.csv"),
                       "--id-column", "source_id", "--output", "evaluation/dev/q/sig.csv")
            self.assertEqual(done.returncode, 0, done.stderr)
            done = run("calibrate", "--features", str(repo / "evaluation/dev/q/base.csv"),
                       "--features", str(repo / "evaluation/dev/q/sig.csv"), "--sheet-format", "calibration",
                       "--review", str(repo / "cal/reviewer_A.csv"), "--review", str(repo / "cal/reviewer_B.csv"),
                       "--bootstrap", "30", "--output", "evaluation/dev/q/cal")
            self.assertEqual(done.returncode, 0, done.stderr)
            summary = json.loads((repo / "evaluation/dev/q/cal/calibration_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["scored_pairs"], 10)
            self.assertEqual(summary["rater_agreement"]["audio_clean"]["n"], 9)
            self.assertEqual(summary["rater_agreement"]["audio_clean"]["kappa"], 1.0)
            with (repo / "evaluation/dev/q/cal/feature_report.csv").open(encoding="utf-8") as stream:
                report = {r["feature"]: r for r in csv.DictReader(stream)}
            self.assertIn("srmr", report)
            self.assertEqual(float(report["wada_snr_db"]["auroc"]), 1.0)


class MergeAndFilter(unittest.TestCase):
    def cli(self, repo, *args):
        return subprocess.run([sys.executable, "-B", str(ROOT / "scripts/data/audio_quality.py"), "--repo", str(repo), *args],
                              capture_output=True, text=True, encoding="utf-8")

    def write(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_shards_gate_and_filter_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            row = lambda i, stoi, status="ok": {"pair_id": f"p{i}", "audio_path": f"a{i}.wav", "status": status,
                                               "duration_s": "3600", "squim_stoi": stoi}
            self.write(repo / "s1.csv", [row(0, "0.99"), row(1, "0.50")])
            self.write(repo / "s2.csv", [row(2, "0.98"), row(3, "", "failed")])
            done = self.cli(repo, "merge", "--shard", str(repo / "s1.csv"), "--shard", str(repo / "s2.csv"),
                            "--output", "runs/q/all.csv")
            self.assertEqual(done.returncode, 0, done.stderr)
            (repo / "policy.json").write_text(json.dumps({"version": "t", "rules": [
                {"feature": "squim_stoi", "op": "<", "value": 0.93}]}), encoding="utf-8")
            done = self.cli(repo, "gate", "--features", str(repo / "runs/q/all.csv"), "--policy",
                            str(repo / "policy.json"), "--output", "runs/q/gate.csv")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.write(repo / "manifest.csv", [{"pair_id": f"p{i}", "text": "t", "duration": "3600"} for i in (3, 1, 0, 2)])
            done = self.cli(repo, "filter", "--manifest", str(repo / "manifest.csv"), "--gate", str(repo / "runs/q/gate.csv"),
                            "--duration-column", "duration", "--min-hours", "3", "--output-dir", "runs/q/final")
            self.assertEqual(done.returncode, 0, done.stderr)
            summary = json.loads((repo / "runs/q/final/quality_filter_summary.json").read_text(encoding="utf-8"))
            self.assertEqual((summary["keep"]["n"], summary["reject"]["n"], summary["feature_failed"]["n"]), (2, 1, 1))
            self.assertEqual(summary["keep"]["hours"], 2.0)
            self.assertIn("warning", summary)
            with (repo / "runs/q/final/manifest_quality_gated.csv").open(encoding="utf-8") as stream:
                kept = list(csv.DictReader(stream))
            self.assertEqual([r["pair_id"] for r in kept], ["p0", "p2"])
            self.assertEqual(set(kept[0]), {"pair_id", "text", "duration"})
            with (repo / "runs/q/final/quality_ledger.csv").open(encoding="utf-8") as stream:
                ledger = {r["id"]: r["decision"] for r in csv.DictReader(stream)}
            self.assertEqual(ledger, {"p1": "reject", "p3": "feature_failed"})

    def test_merge_and_filter_refuse_inconsistent_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            self.write(repo / "a.csv", [{"pair_id": "p0", "x": "1"}])
            self.write(repo / "b.csv", [{"pair_id": "p0", "x": "2"}])
            self.write(repo / "c.csv", [{"pair_id": "p1", "y": "2"}])
            self.assertNotEqual(self.cli(repo, "merge", "--shard", str(repo / "a.csv"), "--shard", str(repo / "b.csv"),
                                         "--output", "runs/m.csv").returncode, 0)
            self.assertNotEqual(self.cli(repo, "merge", "--shard", str(repo / "a.csv"), "--shard", str(repo / "c.csv"),
                                         "--output", "runs/m.csv").returncode, 0)
            self.write(repo / "gate.csv", [{"pair_id": "p0", "decision": "keep", "reasons": "", "duration_s": "1"}])
            self.write(repo / "m1.csv", [{"pair_id": "p0"}, {"pair_id": "p9"}])
            missing = self.cli(repo, "filter", "--manifest", str(repo / "m1.csv"), "--gate", str(repo / "gate.csv"),
                               "--output-dir", "runs/f")
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("no gate decision", missing.stderr)
            self.write(repo / "m2.csv", [{"other": "p0"}])
            self.assertNotEqual(self.cli(repo, "filter", "--manifest", str(repo / "m2.csv"), "--gate",
                                         str(repo / "gate.csv"), "--output-dir", "runs/f").returncode, 0)


if __name__ == "__main__":
    unittest.main()
