"""WSOLA slow-down and the stretch-arm helpers (rime.part2_voice.stretch, scripts/inference/stretch_arm.py)."""
import importlib.util
import json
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
from rime.part2_voice import stretch  # noqa: E402

SR = 24000


def _load_script():
    spec = importlib.util.spec_from_file_location("stretch_arm", ROOT / "scripts/inference/stretch_arm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FactorTest(unittest.TestCase):
    def test_only_slows_down_and_is_capped(self):
        self.assertAlmostEqual(stretch.stretch_factor(36, 9.0, 3.6, 1.25), 1.1111, places=4)  # 4.0 -> 3.6 syl/s
        self.assertEqual(stretch.stretch_factor(36, 6.0, 3.6, 1.25), 1.25)   # 6.0 syl/s: capped
        self.assertEqual(stretch.stretch_factor(30, 10.0, 3.6, 1.25), 1.0)   # 3.0 syl/s: already slow, untouched
        for bad in ((10, 0, 3.6, 1.25), (10, 2.0, 0, 1.25), (10, 2.0, 3.6, 0.9)):
            with self.assertRaises(ValueError):
                stretch.stretch_factor(*bad)


@unittest.skipIf(np is None, "numpy not available")
class WsolaTest(unittest.TestCase):
    def tone(self, sec, hz=220.0):
        t = np.arange(int(sec * SR)) / SR
        return 0.5 * np.sin(2 * np.pi * hz * t)

    def peak_hz(self, y):
        spec = np.abs(np.fft.rfft(y * np.hanning(y.size)))
        return np.fft.rfftfreq(y.size, 1 / SR)[int(np.argmax(spec))]

    def test_length_scales_and_pitch_is_kept(self):
        x = self.tone(1.0)
        y = stretch.wsola(x, SR, 1.25)
        self.assertEqual(y.size, round(x.size * 1.25))
        self.assertAlmostEqual(self.peak_hz(y), 220.0, delta=2.0)
        mid = y[SR // 10:-SR // 10]
        self.assertAlmostEqual(float(np.sqrt((mid ** 2).mean())), 0.5 / np.sqrt(2), delta=0.03)  # no dips/cancels

    def test_speech_time_scales_with_factor(self):
        x = np.concatenate([self.tone(0.5), np.zeros(SR // 2), self.tone(0.5)])
        y = stretch.wsola(x, SR, 1.2)
        self.assertAlmostEqual(tempo.speech_seconds(y, SR), 1.2 * tempo.speech_seconds(x, SR), delta=0.05)

    def test_identity_and_bad_input(self):
        x = self.tone(0.3)
        self.assertTrue(np.array_equal(stretch.wsola(x, SR, 1.0), x))
        for args in ((x, SR, 0.8), (x, SR, 2.5), (np.zeros((2, 10)), SR, 1.1), (x, 0, 1.1)):
            with self.assertRaises(ValueError):
                stretch.wsola(*args)

    def test_deterministic(self):
        x = np.random.default_rng(1).standard_normal(SR // 2)
        self.assertTrue(np.array_equal(stretch.wsola(x, SR, 1.17), stretch.wsola(x, SR, 1.17)))


class StretchConfigTest(unittest.TestCase):
    def test_v4_config(self):
        mod = _load_script()
        v3 = json.loads((ROOT / "configs/part2_voice/native_tempo_v3.json").read_text(encoding="utf-8"))
        v4 = json.loads((ROOT / "configs/part2_voice/native_tempo_v4.json").read_text(encoding="utf-8"))
        for k in ("items", "model", "scoring", "native_tempo", "bootstrap_seed"):
            self.assertEqual(v4[k], v3[k], k)
        self.assertEqual(v4["rules"]["tempo"], v3["rules"]["tempo"])
        arm = mod.stretch_arm_of(v4)
        self.assertEqual((arm["name"], arm["stretch"]), ("native_stretch",
                                                        {"from_arm": "native_shrink", "max_factor": 1.25}))
        self.assertEqual(v4["rules"]["tempo_arms"], ["native_stretch"])
        for bad in ({"arms": []}, {"arms": [{"name": "s", "stretch": {"from_arm": "x", "max_factor": 3}}]}):
            with self.assertRaises(ValueError):
                mod.stretch_arm_of(bad)

    def test_generator_refuses_stretch_arms(self):
        spec = importlib.util.spec_from_file_location("probe_gen", ROOT / "scripts/inference/omnivoice_anchor_probe.py")
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        v4 = json.loads((ROOT / "configs/part2_voice/native_tempo_v4.json").read_text(encoding="utf-8"))
        with self.assertRaises(SystemExit):
            gen.check_arms(v4["arms"], False, v4["native_tempo"], ("hi", "ta", "en"))


if __name__ == "__main__":
    unittest.main()
