import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rime.common import ps_scoring as s  # noqa: E402


class NormalizeTest(unittest.TestCase):
    def test_nfc_lower_punct_space(self):
        self.assertEqual(s.normalize_for_cer("  Hello,   WORLD!! "), "hello world")

    def test_devanagari_danda_removed_marks_kept(self):
        self.assertEqual(s.normalize_for_cer("हम घर जाइत छी।"), "हम घर जाइत छी")

    def test_nfc_applied(self):
        decomposed = "é"
        self.assertEqual(s.normalize_for_cer(decomposed), "é")


class CerTest(unittest.TestCase):
    def test_perfect_and_errors(self):
        self.assertEqual(s.cer("abc", "ABC."), 0.0)
        self.assertAlmostEqual(s.cer("abcd", "abxd"), 0.25)
        self.assertAlmostEqual(s.cer("ab", ""), 1.0)

    def test_empty_reference_rejected(self):
        with self.assertRaises(ValueError):
            s.cer("!!", "x")


class RatioTest(unittest.TestCase):
    def test_similarity_ratio(self):
        self.assertAlmostEqual(s.similarity_ratio(0.6, 0.8), 0.75)
        self.assertEqual(s.similarity_ratio(0.9, 0.8), 1.0)
        self.assertEqual(s.similarity_ratio(-0.1, 0.8), 0.0)
        self.assertEqual(s.similarity_ratio(0.4, 0.0), 0.4)

    def test_intelligibility_ratio(self):
        self.assertAlmostEqual(s.intelligibility_ratio(0.2, 0.1), 0.8 / 0.9)
        self.assertEqual(s.intelligibility_ratio(0.05, 0.1), 1.0)
        self.assertEqual(s.intelligibility_ratio(1.5, 0.1), 0.0)
        self.assertEqual(s.intelligibility_ratio(0.3, 1.0), 0.7)

    def test_cmos_share(self):
        self.assertEqual(s.cmos_share(-3), 0.0)
        self.assertEqual(s.cmos_share(3), 1.0)
        self.assertEqual(s.cmos_share(0), 0.5)

    def test_part2_points(self):
        self.assertAlmostEqual(s.part2_points("speaker_similarity", {"hi": 1.0, "ta": 0.5, "en": 0.0}), 1.0)
        with self.assertRaises(ValueError):
            s.part2_points("intelligibility", {"hi": 1.0})


if __name__ == "__main__":
    unittest.main()
