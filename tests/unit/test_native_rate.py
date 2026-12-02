"""Native speaking-rate measurement (scripts/evaluation/native_rate.py)."""
import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

try:
    import numpy as np
    import soundfile as sf
except ImportError:  # pragma: no cover
    np = sf = None


def _load():
    spec = importlib.util.spec_from_file_location("native_rate", ROOT / "scripts/evaluation/native_rate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class SummaryTest(unittest.TestCase):
    def test_summary_and_empty(self):
        mod = _load()
        s = mod.summarize([4.0, 5.0, 6.0, 5.0, 5.0])
        self.assertEqual((s["n"], s["mean"], s["median"]), (5, 5.0, 5.0))
        self.assertLessEqual(s["p10"], s["median"])
        with self.assertRaises(ValueError):
            mod.summarize([])


@unittest.skipIf(sf is None, "numpy/soundfile not available")
class EndToEndTest(unittest.TestCase):
    def test_span_and_rate(self):
        mod = _load()
        sr = 16000
        tone = 0.5 * np.sin(2 * np.pi * 200 * np.arange(sr * 2) / sr)  # 2 s of "speech"
        x = np.concatenate([np.zeros(sr), tone, np.zeros(sr)])          # 1 s silence each side
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            sf.write(d / "a.wav", x, sr)
            with open(d / "m.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["uid", "path", "txt", "s", "e", "tier"])
                w.writerow(["c1", "a.wav", "नमस्ते घर", "500", "3500", "B"])  # 3 + 1 syllables over 2 s of speech
                w.writerow(["c2", "missing.wav", "x", "0", "10", "H"])         # filtered out by --keep, never read
            mod.main(["--manifest", str(d / "m.csv"), "--id-col", "uid", "--audio-col", "path", "--text-col", "txt",
                      "--audio-root", str(d), "--start-col", "s", "--end-col", "e", "--keep", "tier=A,B",
                      "--n", "5", "--seed", "7", "--out", str(d / "out.csv")])
            rows = list(csv.DictReader(open(d / "out.csv", encoding="utf-8")))
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(float(rows[0]["rate"]), 2.0, delta=0.1)

    def test_sha_mismatch_stops(self):
        mod = _load()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            sf.write(d / "a.wav", np.zeros(1600), 16000)
            (d / "m.csv").write_text("uid,path,txt,sha\nc1,a.wav,x," + "0" * 64 + "\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                mod.main(["--manifest", str(d / "m.csv"), "--id-col", "uid", "--audio-col", "path", "--text-col",
                          "txt", "--audio-root", str(d), "--sha-col", "sha", "--seed", "1", "--out", str(d / "o.csv")])

    def test_duplicate_ids_and_missing_column_stop(self):
        mod = _load()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "m.csv").write_text("uid,path,txt\nc1,a.wav,x\nc1,b.wav,y\n", encoding="utf-8")
            for extra in ([], ["--start-col", "s"], ["--keep", "tier=A"]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    mod.main(["--manifest", str(d / "m.csv"), "--id-col", "uid", "--audio-col", "path",
                              "--text-col", "txt", "--seed", "1", "--out", str(d / "o.csv"), *extra])


if __name__ == "__main__":
    unittest.main()
