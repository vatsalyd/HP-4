"""Optional DNSMOS P.835 wrapper: windowing, mapping, pinning and real inference."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.part1_data import dnsmos

MODEL = ROOT / "checkpoints/dnsmos_p835/sig_bak_ovr.onnx"


class _Input:
    name = "input_1"


class FakeSession:
    def __init__(self, raw=(3.0, 4.0, 3.5)):
        self.raw = raw
        self.batches = []

    def get_inputs(self):
        return [_Input()]

    def run(self, _outputs, feed):
        batch = feed["input_1"]
        self.batches.append(batch.shape)
        return [np.tile(np.array(self.raw, dtype=np.float32), (len(batch), 1))]


class Windowing(unittest.TestCase):
    def test_short_clip_is_repeated_by_doubling_like_the_reference(self):
        # 1 s doubles to 16 s, giving floor(16 - 9.01) + 1 = 7 windows.
        w = dnsmos.windows(np.arange(16000, dtype=np.float32))
        self.assertEqual(w.shape, (7, 144160))
        self.assertEqual(w[0, 16000], 0.0)  # repetition restarts the clip

    def test_long_clip_uses_one_second_hops(self):
        self.assertEqual(dnsmos.windows(np.zeros(16000 * 12)).shape, (3, 144160))

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            dnsmos.windows(np.array([]))


class Scoring(unittest.TestCase):
    def test_polynomial_mapping_and_resampling(self):
        session = FakeSession()
        scorer = dnsmos.DNSMOS("unused.onnx", session=session)
        out = scorer.score(np.ones(8000 * 2) * 0.1, 8000)
        self.assertEqual(session.batches, [(7, 144160)])  # 2 s at 8 kHz -> 32000 samples -> doubled to 16 s
        self.assertAlmostEqual(out["dnsmos_sig"], round(float(dnsmos._P_SIG(3.0)), 4))
        self.assertAlmostEqual(out["dnsmos_bak"], round(float(dnsmos._P_BAK(4.0)), 4))
        self.assertAlmostEqual(out["dnsmos_ovr"], round(float(dnsmos._P_OVR(3.5)), 4))

    def test_nonfinite_and_bad_shape_rejected(self):
        scorer = dnsmos.DNSMOS("unused.onnx", session=FakeSession())
        with self.assertRaises(ValueError):
            scorer.score(np.array([0.1, np.nan] * 8000), 16000)
        broken = FakeSession(raw=(1.0, 2.0))
        with self.assertRaises(ValueError):
            dnsmos.DNSMOS("unused.onnx", session=broken).score(np.ones(16000) * 0.1, 16000)

    def test_hash_pin_rejects_other_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "m.onnx"
            fake.write_bytes(b"not the model")
            with self.assertRaises(ValueError):
                dnsmos.DNSMOS(fake)


@unittest.skipUnless(MODEL.exists(), "pinned DNSMOS model not present locally")
class RealModel(unittest.TestCase):
    def test_noise_scores_lower_background_than_clean_tone_speech(self):
        rate = 16000
        t = np.arange(rate * 4) / rate
        phase = 2 * np.pi * np.cumsum(130 * (1 + 0.05 * np.sin(2 * np.pi * 0.7 * t))) / rate
        speech = 0.3 * sum(np.sin(k * phase) / k for k in range(1, 15)) * (np.sin(2 * np.pi * 1.5 * t) > -0.2)
        noisy = speech + 0.3 * np.random.default_rng(0).standard_normal(len(t))
        scorer = dnsmos.DNSMOS(MODEL)
        clean_out, noisy_out = scorer.score(speech, rate), scorer.score(noisy, rate)
        for value in list(clean_out.values())[:3] + list(noisy_out.values())[:3]:
            self.assertTrue(0.5 < value < 5.5)
        self.assertGreater(clean_out["dnsmos_bak"], noisy_out["dnsmos_bak"])


if __name__ == "__main__":
    unittest.main()
