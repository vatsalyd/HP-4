"""Speech-time measure and the rate-copy check (scripts/evaluation/tempo_check.py)."""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

from rime.common import tempo  # noqa: E402

SR = 16000


def _load_script():
    spec = importlib.util.spec_from_file_location("tempo_check", ROOT / "scripts/evaluation/tempo_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipIf(np is None, "numpy not available")
class SpeechSecondsTest(unittest.TestCase):
    def tone(self, sec):
        t = np.arange(int(sec * SR)) / SR
        return 0.5 * np.sin(2 * np.pi * 220 * t)

    def silence(self, sec):
        return np.zeros(int(sec * SR))

    def test_edges_and_long_pause_are_dropped(self):
        x = np.concatenate([self.silence(1), self.tone(1), self.silence(2), self.tone(1), self.silence(1)])
        self.assertAlmostEqual(tempo.speech_seconds(x, SR), 2.0, delta=0.04)

    def test_short_pause_counts_as_speech(self):
        x = np.concatenate([self.tone(0.5), self.silence(0.1), self.tone(0.5)])
        self.assertAlmostEqual(tempo.speech_seconds(x, SR), 1.1, delta=0.04)

    def test_quiet_noise_floor_is_not_speech(self):
        rng = np.random.default_rng(0)
        x = np.concatenate([self.tone(1), 1e-4 * rng.standard_normal(SR * 3)])
        self.assertAlmostEqual(tempo.speech_seconds(x, SR), 1.0, delta=0.04)

    def test_empty_silent_and_bad_input(self):
        self.assertEqual(tempo.speech_seconds(np.zeros(10), SR), 0.0)
        self.assertEqual(tempo.speech_seconds(self.silence(1), SR), 0.0)
        with self.assertRaises(ValueError):
            tempo.speech_seconds(np.zeros((2, 100)), SR)
        with self.assertRaises(ValueError):
            tempo.speech_seconds(self.tone(1), 0)


class CopyIndexTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load_script()
        self.lang_of = {"h1": "hi", "h2": "hi", "t1": "ta", "t2": "ta", "e1": "en", "e2": "en"}
        self.enroll = {"h1": 3.0, "h2": 5.0, "t1": 3.0, "t2": 5.0, "e1": 2.0, "e2": 4.0}  # native 4, 4, 3

    def rows(self, copied: bool):
        out = []
        for spk in self.lang_of:
            for tgt in ("hi", "ta", "en"):
                rate = self.enroll[spk] if copied else {"hi": 4.0, "ta": 4.0, "en": 3.0}[tgt]
                out += [dict(arm="a", speaker_id=spk, target_language=tgt, out_rate=rate + d) for d in (-0.01, 0.01)]
        return out

    def test_copied_rate_gives_r_one(self):
        cells, copy = self.mod.summarize(self.rows(True), self.enroll, self.lang_of)
        self.assertAlmostEqual(copy["a"], 1.0, places=3)
        self.assertEqual(len(cells), 18)
        c = next(c for c in cells if c["speaker_id"] == "e1" and c["target_language"] == "hi")
        self.assertEqual((c["n"], c["native_target_rate"], c["out_rate"]), (2, 4.0, 2.0))
        self.assertGreater(self.mod.rate_error(cells)["a"], 0.2)

    def test_native_rate_output_has_no_copy_and_no_error(self):
        cells, copy = self.mod.summarize(self.rows(False), self.enroll, self.lang_of)
        self.assertLess(abs(copy["a"]), 0.2)  # output follows the target language only
        self.assertAlmostEqual(self.mod.rate_error(cells)["a"], 0.0, places=6)

    def test_missing_language_fails(self):
        with self.assertRaises(ValueError):
            self.mod.native_rates({"h1": 3.0}, {"h1": "hi"})


if __name__ == "__main__":
    unittest.main()
