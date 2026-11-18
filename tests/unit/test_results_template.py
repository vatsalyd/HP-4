"""Contract checks for the midterm results.csv.

Spec: docs/references/rime-midterm-submission-guidelines.pdf p.2, section 1.2
(columns track, part, language, system, measure, value, n_items; one row per
number). PS measure names follow the Track 1 scoring table of the clarified PS
(archived/extracted_text/clarified_assessment.txt, Scoring section), written
in snake_case like the guideline's examples speaker_similarity and
facts_and_names. DC-04 allows extra metrics alongside the PS measures; those
must come from the explicit EXTRA allow-list below so that a typo in a PS
measure name cannot pass as an "extra" row.
"""

import csv
import itertools
import math
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "submission" / "midterm" / "source" / "results.csv"

HEADER = ["track", "part", "language", "system", "measure", "value", "n_items"]
SYSTEMS = ("baseline", "current")

# part -> (languages, measures) per PS scoring table and per-part language rules.
REQUIRED = {
    "1": (("mai",), ("pipeline_precision", "voice")),
    "2": (("hi", "ta", "en"),
          ("speaker_similarity", "intelligibility", "naturalness", "pronunciation")),
    "3": (("hi-en", "ta-en"), ("facts_and_names", "mixed_language_reading")),
    "4": (("hi", "ta"),
          ("agreement_with_listeners", "word_identification", "pairwise_ranking")),
}
# Extra (non-PS) measures reported alongside, each explained in report.pdf.
EXTRA = {
    "1": {"voice_whisper_cer_proxy", "retained_hours"},
    "2": set(),
    "3": set(),
    "4": set(),
}
ALLOWED_LANGUAGES = {
    "1": {"bho", "hne", "mag", "mai"},
    "2": {"hi", "ta", "en"},
    "3": {"hi-en", "ta-en"},
    "4": {"hi", "ta", "en"},
}
FORBIDDEN = ("iit", "9984", "iitm150", "madras", "bombay", "delhi", "kanpur",
             "kharagpur", "roorkee", "guwahati", "bhilai")


class ResultsCsvTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = RESULTS.read_bytes()
        cls.text = cls.raw.decode("utf-8")
        cls.rows = list(csv.reader(cls.text.splitlines()))

    def test_encoding_and_line_endings(self):
        self.assertFalse(self.raw.startswith(b"\xef\xbb\xbf"), "no UTF-8 BOM")
        self.assertNotIn(b"\r", self.raw, "LF line endings only")
        self.assertTrue(self.raw.endswith(b"\n"))
        self.assertNotIn("", self.text.split("\n")[:-1], "no blank lines")

    def test_header_matches_spec(self):
        self.assertEqual(self.rows[0], HEADER)

    def test_every_row_has_exact_column_count(self):
        for row in self.rows[1:]:
            self.assertEqual(len(row), len(HEADER), row)

    def test_identifier_values_are_allowed(self):
        for track, part, lang, system, measure, _v, _n in self.rows[1:]:
            self.assertEqual(track, "1")
            self.assertIn(part, REQUIRED)
            self.assertIn(lang, ALLOWED_LANGUAGES[part])
            self.assertIn(system, SYSTEMS)
            self.assertIn(measure, set(REQUIRED[part][1]) | EXTRA[part], measure)

    def test_required_rows_present_and_keys_unique(self):
        keys = [tuple(r[:5]) for r in self.rows[1:]]
        self.assertEqual(len(keys), len(set(keys)), "duplicate row keys")
        expected = {
            ("1", part, lang, system, measure)
            for part, (langs, measures) in REQUIRED.items()
            for lang, measure, system in itertools.product(langs, measures, SYSTEMS)
        }
        self.assertEqual(len(expected), 48)
        self.assertLessEqual(expected, set(keys), expected - set(keys))

    def test_extra_measures_have_both_systems(self):
        keys = {tuple(r[:5]) for r in self.rows[1:]}
        for track, part, lang, _s, measure in keys:
            if measure in EXTRA[part]:
                for system in SYSTEMS:
                    self.assertIn((track, part, lang, system, measure), keys)

    def test_value_and_n_items_filled_together_and_valid(self):
        for row in self.rows[1:]:
            value, n_items = row[5], row[6]
            self.assertEqual(value == "", n_items == "", row)
            if value == "":
                continue
            number = float(value)
            self.assertTrue(math.isfinite(number), row)
            self.assertTrue(n_items.isdigit() and int(n_items) > 0, row)

    def test_part1_rows_use_part1_language_only(self):
        for row in self.rows[1:]:
            if row[1] == "1":
                self.assertEqual(row[2], "mai")

    def test_no_row_is_blank(self):
        # Every measure has a number for the mid-term (voice gain arrived on
        # 12 Nov 2026), so an accidental blank cannot slip through.
        blank = {tuple(r[:5]) for r in self.rows[1:] if r[5] == ""}
        self.assertEqual(blank, set())

    def test_share_and_similarity_values_are_in_range(self):
        unit = {"pipeline_precision", "speaker_similarity", "pronunciation",
                "facts_and_names", "mixed_language_reading", "word_identification",
                "pairwise_ranking"}
        for row in self.rows[1:]:
            if row[5] == "":
                continue
            value = float(row[5])
            if row[4] in unit:
                self.assertTrue(0.0 <= value <= 1.0, row)
            if row[4] == "agreement_with_listeners":
                self.assertTrue(-1.0 <= value <= 1.0, row)
            if row[4] == "intelligibility":  # mean Whisper CER, unclamped
                self.assertGreaterEqual(value, 0.0, row)

    def test_no_anonymity_breaking_strings(self):
        lowered = self.text.lower()
        for token in FORBIDDEN:
            self.assertNotIn(token, lowered)


if __name__ == "__main__":
    unittest.main()
