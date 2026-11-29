"""P1-05 audio-quality features, calibration and injection helpers."""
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
from rime.part1_data import audio_quality as aq
from rime.part1_data import quality_calibration as qc
from rime.part1_data import quality_injection as qi

RATE = 16000


def voice(seconds=3.0, f0=120.0, seed=0):
    """Speech-like signal: harmonic bursts with pitch drift separated by pauses."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    pitch = f0 * (1 + 0.05 * np.sin(2 * np.pi * 0.7 * t))
    phase = 2 * np.pi * np.cumsum(pitch) / RATE
    x = sum(np.sin(k * phase) / k for k in range(1, 15))
    envelope = (np.sin(2 * np.pi * 1.5 * t) > -0.2).astype(float)
    envelope = np.convolve(envelope, np.ones(160) / 160, mode="same")
    x = 0.3 * x * envelope / np.max(np.abs(x))
    return x + 1e-4 * rng.standard_normal(len(x))


class Features(unittest.TestCase):
    def test_noise_lowers_snr_estimates(self):
        clean = aq.compute_features(voice(), RATE)
        noisy = aq.compute_features(qi.add_at_snr(voice(), np.random.default_rng(1).standard_normal(48000), 0, RATE), RATE)
        self.assertEqual(clean["status"], "ok")
        self.assertGreater(clean["wada_snr_db"] - noisy["wada_snr_db"], 10)
        self.assertGreater(clean["percentile_snr_db"] - noisy["percentile_snr_db"], 10)
        self.assertGreater(noisy["noise_floor_db"], clean["noise_floor_db"])

    def test_wada_recovers_known_snr(self):
        rng = np.random.default_rng(7)
        speech = rng.gamma(0.4, 1.0, 200000) * rng.choice([-1.0, 1.0], 200000)
        speech /= np.sqrt(np.mean(speech ** 2))
        noise = rng.standard_normal(200000)
        self.assertAlmostEqual(aq.wada_snr(speech * 10 ** 0.5 + noise), 10.0, delta=1.5)

    def test_clipping_detected(self):
        x = np.clip(voice() * 6, -1, 1)
        row = aq.compute_features(x, RATE)
        self.assertGreater(row["clip_fraction"], 0.01)
        self.assertGreater(row["clipped_run_fraction"], 0.0)
        self.assertEqual(aq.compute_features(voice(), RATE)["clip_fraction"], 0.0)

    def test_mains_hum_is_specific_to_hum_not_pitch(self):
        low_voice = aq.compute_features(voice(f0=100.0), RATE)
        t = np.arange(48000) / RATE
        hummed = aq.compute_features(voice() + 0.05 * np.sin(2 * np.pi * 50 * t), RATE)
        self.assertGreater(hummed["mains_hum_db"], 15)
        self.assertLess(low_voice["mains_hum_db"], hummed["mains_hum_db"] - 10)

    def test_bandwidth_and_f0(self):
        x = voice() + 0.01 * np.random.default_rng(2).standard_normal(48000)
        full = aq.compute_features(x, RATE)
        narrow = aq.compute_features(qi.lowpass(x, RATE, 3400.0), RATE)
        self.assertLess(narrow["bandwidth_hz"], 3800)
        self.assertGreater(full["bandwidth_hz"], narrow["bandwidth_hz"] + 1000)
        self.assertLess(narrow["hf_ratio_db"], full["hf_ratio_db"])
        self.assertAlmostEqual(full["f0_median_hz"], 120.0, delta=10)

    def test_failures_are_explicit(self):
        self.assertEqual(aq.compute_features(np.array([]), RATE)["failure_reason"], "empty_audio")
        self.assertEqual(aq.compute_features(np.array([0.1, np.nan] * 8000), RATE)["failure_reason"], "nonfinite_samples")
        self.assertEqual(aq.compute_features(np.zeros(16000), RATE)["failure_reason"], "digital_silence")
        self.assertEqual(aq.compute_features(voice()[:1000], RATE)["failure_reason"], "too_short_for_features")
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.wav"
            bad.write_bytes(b"not a wav")
            row = aq.features_for_file(bad)
        self.assertEqual(row["status"], "failed")
        self.assertTrue(row["failure_reason"].startswith("unreadable:"))

    def test_reads_int16_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.wav"
            wavfile.write(path, RATE, (voice() * 32767).astype(np.int16))
            row = aq.features_for_file(path)
        self.assertEqual((row["status"], row["sample_rate"], row["channels"]), ("ok", RATE, 1))
        self.assertAlmostEqual(row["duration_s"], 3.0, places=2)


class Calibration(unittest.TestCase):
    def test_auroc(self):
        self.assertEqual(qc.auroc([3, 4, 1, 2], [1, 1, 0, 0]), 1.0)
        self.assertEqual(qc.auroc([1, 2, 3, 4], [1, 1, 0, 0]), 0.0)
        self.assertEqual(qc.auroc([1, 1], [1, 0]), 0.5)
        lo, hi = qc.bootstrap_auroc([3, 4, 5, 1, 2], [1, 1, 1, 0, 0], n=200)
        self.assertLessEqual(lo, hi)

    def test_threshold_keeps_target_share_of_clean(self):
        scores = np.arange(20.0)
        labels = np.array([0] * 10 + [1] * 10)
        cut = qc.threshold_for_retention(scores, labels, 0.9)
        kept_clean = np.mean(scores[labels == 0] <= cut)
        self.assertGreaterEqual(kept_clean, 0.9)
        loo = qc.leave_one_out(scores, labels, 0.9)
        self.assertEqual(sum(loo[k] for k in ("bad_rejected", "bad_kept", "clean_rejected", "clean_kept")), 20)
        with self.assertRaises(ValueError):
            qc.threshold_for_retention([1.0], [1], 0.9)

    def test_merge_reviews(self):
        a = [{"pair_id": "p1", "audio_path": "x.wav", "audio_clean": "1", "words_match": "1", "language_maithili": "1"}]
        b = [{"pair_id": "p1", "audio_path": "x.wav", "audio_clean": "0", "words_match": "1", "language_maithili": ""}]
        c = [{"pair_id": "p1", "audio_path": "x.wav", "audio_clean": "1", "words_match": "1", "language_maithili": "1"}]
        self.assertEqual(qc.merge_reviews([a, b])["p1"]["audio_clean"], 0)
        self.assertEqual(qc.merge_reviews([a, b, c], combine="majority")["p1"]["audio_clean"], 1)
        self.assertEqual(qc.merge_reviews([a, b])["p1"]["pass_all"], 0)
        with self.assertRaises(ValueError):
            qc.merge_reviews([a + a])
        with self.assertRaises(ValueError):
            qc.merge_reviews([[dict(a[0], audio_clean="maybe-ish")]])
        with self.assertRaises(ValueError):
            qc.merge_reviews([a, [dict(a[0], audio_path="other.wav")]])

    def test_gate_states(self):
        rules = [{"feature": "wada_snr_db", "op": "<", "value": 10}]
        self.assertEqual(qc.apply_gate({"status": "ok", "wada_snr_db": "5"}, rules)[0], "reject")
        self.assertEqual(qc.apply_gate({"status": "ok", "wada_snr_db": "15"}, rules)[0], "keep")
        self.assertEqual(qc.apply_gate({"status": "failed", "failure_reason": "empty_audio"}, rules),
                         ("feature_failed", ["empty_audio"]))
        self.assertEqual(qc.apply_gate({"status": "ok", "wada_snr_db": "nan"}, rules)[0], "feature_failed")
        with self.assertRaises(ValueError):
            qc.apply_gate({"status": "ok", "wada_snr_db": "5"}, [dict(rules[0], op="<=")])

    def test_pitch_audit_counts_groups(self):
        rules = [{"feature": "wada_snr_db", "op": "<", "value": 10}]
        feats = {"a": {"status": "ok", "wada_snr_db": "5", "f0_median_hz": "110"},
                 "b": {"status": "ok", "wada_snr_db": "20", "f0_median_hz": "210"},
                 "c": {"status": "ok", "wada_snr_db": "20", "f0_median_hz": ""}}
        audit = qc.pitch_audit(feats, ["a", "b", "c"], rules)
        self.assertEqual(audit["low_pitch"], {"n": 1, "rejected": 1, "rate": 1.0})
        self.assertEqual(audit["high_pitch"]["rejected"], 0)
        self.assertEqual(audit["pitch_unknown"]["n"], 1)

    def test_pitch_confounded_features_are_not_gates(self):
        self.assertNotIn("low_band_ratio_db", qc.DIRECTIONS)
        self.assertNotIn("f0_median_hz", qc.DIRECTIONS)


class Injection(unittest.TestCase):
    def test_add_at_snr_is_exact(self):
        x = voice()
        noise = np.random.default_rng(3).standard_normal(len(x))
        y = qi.add_at_snr(x, noise, 5.0, RATE)
        ratio = 10 * np.log10(qi.active_power(x, RATE) / np.mean((y - x) ** 2))
        self.assertAlmostEqual(ratio, 5.0, places=6)
        with self.assertRaises(ValueError):
            qi.add_at_snr(x, np.zeros(10), 5.0, RATE)

    def test_clip_and_truncate(self):
        x = voice()
        clipped = qi.clip_fraction(x, 0.05)
        self.assertAlmostEqual(np.mean(np.abs(clipped) >= 1.0), 0.05, delta=0.01)
        self.assertEqual(len(qi.truncate_end(x, 0.7)), int(len(x) * 0.7))


def _write_set(folder, n_clean=8, n_noisy=4):
    folder.mkdir(parents=True)
    rows = []
    for i in range(n_clean + n_noisy):
        x = voice(seed=i)
        if i >= n_clean:
            x = qi.normalize_peak(qi.add_at_snr(x, np.random.default_rng(i).standard_normal(len(x)), 0, RATE))
        name = f"audio/c{i}.wav"
        (folder / "audio").mkdir(exist_ok=True)
        wavfile.write(folder / name, RATE, (x * 32767).astype(np.int16))
        rows.append({"pair_id": f"p{i}", "transcript": "t", "audio_path": name,
                     "audio_clean": "0" if i >= n_clean else "1", "words_match": "1", "language_maithili": "1"})
    with (folder / "review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(reversed(rows))  # order differs from feature table on purpose
    return folder / "review.csv"


class CommandLine(unittest.TestCase):
    def run_cli(self, repo, *args):
        return subprocess.run([sys.executable, "-B", str(ROOT / "scripts/data/audio_quality.py"), "--repo", str(repo), *args],
                              capture_output=True, text=True, encoding="utf-8")

    def test_features_calibrate_gate_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            review = _write_set(repo / "input")
            done = self.run_cli(repo, "features", "--list", str(review), "--output", "evaluation/dev/aq/features.csv")
            self.assertEqual(done.returncode, 0, done.stderr)
            done = self.run_cli(repo, "calibrate", "--features", str(repo / "evaluation/dev/aq/features.csv"),
                                "--review", str(review), "--bootstrap", "50", "--output", "evaluation/dev/aq/cal")
            self.assertEqual(done.returncode, 0, done.stderr)
            with (repo / "evaluation/dev/aq/cal/feature_report.csv").open(encoding="utf-8") as stream:
                report = {r["feature"]: r for r in csv.DictReader(stream)}
            self.assertEqual(float(report["wada_snr_db"]["auroc"]), 1.0)
            summary = json.loads((repo / "evaluation/dev/aq/cal/calibration_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["scored_pairs"], 12)
            self.assertIn("pitch_audit", summary["single_feature_gates_in_sample"]["wada_snr_db"])
            policy = repo / "policy.json"
            policy.write_text(json.dumps({"version": "t1", "rules": [{"feature": "wada_snr_db", "op": "<", "value": 5}]}))
            done = self.run_cli(repo, "gate", "--features", str(repo / "evaluation/dev/aq/features.csv"),
                                "--policy", str(policy), "--output", "evaluation/dev/aq/gate.csv")
            self.assertEqual(done.returncode, 0, done.stderr)
            result = json.loads((repo / "evaluation/dev/aq/gate.summary.json").read_text(encoding="utf-8"))
            self.assertEqual(result["keep"]["n"] + result["reject"]["n"] + result["feature_failed"]["n"], 12)
            self.assertEqual(result["reject"]["n"], 4)

    def test_missing_file_is_failure_and_baselines_output_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            review = _write_set(repo / "input", 2, 0)
            (repo / "input/audio/c0.wav").unlink()
            done = self.run_cli(repo, "features", "--list", str(review), "--output", "evaluation/dev/aq/f.csv")
            self.assertEqual(done.returncode, 0, done.stderr)
            with (repo / "evaluation/dev/aq/f.csv").open(encoding="utf-8") as stream:
                rows = {r["pair_id"]: r for r in csv.DictReader(stream)}
            self.assertEqual(rows["p0"]["failure_reason"], "missing_file")
            refused = self.run_cli(repo, "features", "--list", str(review), "--output", "baselines/x.csv")
            self.assertNotEqual(refused.returncode, 0)

    def test_calibrate_rejects_audio_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            review = _write_set(repo / "input", 3, 1)
            self.assertEqual(self.run_cli(repo, "features", "--list", str(review), "--output", "evaluation/dev/f.csv").returncode, 0)
            text = review.read_text(encoding="utf-8").replace("audio/c1.wav", "audio/other.wav")
            bad = repo / "bad_review.csv"
            bad.write_text(text, encoding="utf-8")
            done = self.run_cli(repo, "calibrate", "--features", str(repo / "evaluation/dev/f.csv"), "--review", str(bad),
                                "--bootstrap", "20", "--output", "evaluation/dev/cal")
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("mismatch", done.stderr)

    def test_features_support_audio_slicing(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "audio").mkdir(parents=True)
            wav_path = repo / "audio/sliced.wav"
            wavfile.write(wav_path, RATE, (voice(seconds=4.0) * 32767).astype(np.int16))
            csv_path = repo / "manifest.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["pair_id", "audio_path", "start_ms", "end_ms"])
                writer.writeheader()
                writer.writerow({"pair_id": "p0", "audio_path": "audio/sliced.wav", "start_ms": "1000", "end_ms": "3000"})
            done = self.run_cli(repo, "features", "--list", str(csv_path), "--output", "evaluation/dev/sliced_f.csv")
            self.assertEqual(done.returncode, 0, done.stderr)
            with (repo / "evaluation/dev/sliced_f.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "ok")
            self.assertAlmostEqual(float(rows[0]["duration_s"]), 2.0, places=2)


if __name__ == "__main__":
    unittest.main()
