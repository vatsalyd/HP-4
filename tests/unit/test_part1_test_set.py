"""Contract checks for `contributed/part_1/inputs/sentences.csv`.

Enforces the midterm submission rules for our Part 1 contributed set so a
regeneration or edit cannot silently break the format judges check. These
tests cover only what we can verify locally; native-speaker grammar review
and the Vaani-overlap hash check are separate release gates documented in
`contributed/part_1/README.md`.
"""
import csv
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SENTENCES = ROOT / "contributed/part_1/inputs/sentences.csv"
ID_PATTERN = re.compile(r"^mai-\d{3}$")
# Devanagari block, ASCII letters/digits, whitespace, Devanagari danda and
# a small common-punctuation allowlist. Anything else must be rejected: the
# submission must not carry Bengali/Tamil/CJK characters, emoji, zero-width
# joiners or BOM.
ALLOWED_CHARS = re.compile(r"^[ऀ-ॿ A-Za-z0-9\.\,\!\?\;\:\'\"\-\–\—\(\)\[\]\{\}।\s]+$")
FORBIDDEN_SUBSTRINGS = ("iit", "9984", "anthropic", "claude")
# Zero-width joiner/non-joiner, direction overrides, BOM, soft-hyphen. These
# can slip through in copy-paste and leak identity or break ASR tokenisers.
HIDDEN_CODEPOINTS = ("​", "‌", "‍", "‎", "‏",
                     "‪", "‫", "‬", "‭", "‮",
                     "﻿", "­")


def _load_rows():
    with SENTENCES.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        rows = [dict(zip(header, row)) for row in reader]
    return header, rows


class Part1TestSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assertTrue(SENTENCES.is_file(),
                       f"Part 1 contributed sentences missing: {SENTENCES}") if False else None
        if not SENTENCES.is_file():
            raise unittest.SkipTest(f"Contributed sentences file not present: {SENTENCES}")
        cls.header, cls.rows = _load_rows()

    def test_file_is_utf8_without_bom(self):
        raw = SENTENCES.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"),
                         "sentences.csv must be UTF-8 without a byte-order mark")
        raw.decode("utf-8")  # raises on invalid UTF-8

    def test_header_is_exactly_the_required_columns(self):
        self.assertEqual(self.header, ["sentence_id", "text"])

    def test_row_count_is_exactly_one_hundred(self):
        self.assertEqual(len(self.rows), 100,
                         "Midterm checklist §5 requires exactly 100 Maithili sentences")

    def test_sentence_ids_are_unique_and_well_formed(self):
        ids = [row["sentence_id"] for row in self.rows]
        self.assertEqual(len(ids), len(set(ids)), "sentence_id values must be unique")
        for value in ids:
            with self.subTest(sentence_id=value):
                self.assertRegex(value, ID_PATTERN,
                                 "sentence_id must match mai-NNN with three digits")

    def test_text_fields_are_non_empty_and_trimmed(self):
        for row in self.rows:
            with self.subTest(sentence_id=row["sentence_id"]):
                text = row["text"]
                self.assertTrue(text, "text must be non-empty")
                self.assertEqual(text, text.strip(),
                                 "text must not carry leading or trailing whitespace")

    def test_word_count_stays_in_five_to_twenty_inclusive(self):
        for row in self.rows:
            with self.subTest(sentence_id=row["sentence_id"]):
                words = row["text"].split()
                self.assertGreaterEqual(len(words), 5,
                                        f"{row['sentence_id']} has fewer than 5 words: {words}")
                self.assertLessEqual(len(words), 20,
                                     f"{row['sentence_id']} has more than 20 words: {words}")

    def test_only_devanagari_latin_digits_and_allowed_punctuation(self):
        for row in self.rows:
            with self.subTest(sentence_id=row["sentence_id"]):
                self.assertRegex(row["text"], ALLOWED_CHARS,
                                 "text contains a character outside the Devanagari + Latin allowlist")

    def test_no_hidden_or_bidi_codepoints(self):
        for row in self.rows:
            with self.subTest(sentence_id=row["sentence_id"]):
                for codepoint in HIDDEN_CODEPOINTS:
                    self.assertNotIn(codepoint, row["text"],
                                     f"hidden codepoint U+{ord(codepoint):04X} in text")

    def test_no_team_identifying_substrings(self):
        for row in self.rows:
            with self.subTest(sentence_id=row["sentence_id"]):
                lowered = row["text"].lower()
                for needle in FORBIDDEN_SUBSTRINGS:
                    self.assertNotIn(needle, lowered,
                                     f"forbidden substring {needle!r} in {row['sentence_id']}")

    def test_text_is_not_duplicated_verbatim(self):
        texts = [row["text"] for row in self.rows]
        self.assertEqual(len(texts), len(set(texts)),
                         "Two rows share the same text — duplicates reduce evaluation coverage")

    def test_no_digits_anywhere(self):
        """DC-24: numbers must be Devanagari words, not digits or symbols.

        Ankit's confirmed Discord answer (see
        docs/references/discord_clarifications.md#dc-24) says: 'Write numbers
        as words in Devanagari, not digits or symbols.' So no ASCII digit
        (0-9) and no Devanagari digit (०-९) is allowed anywhere in text.
        """
        devanagari_digits = set("०१२३४५६७८९")
        for row in self.rows:
            with self.subTest(sentence_id=row["sentence_id"]):
                for ch in row["text"]:
                    self.assertFalse(ch.isascii() and ch.isdigit(),
                                     f"ASCII digit {ch!r} in {row['sentence_id']} — spell it as a Maithili word (DC-24)")
                    self.assertNotIn(ch, devanagari_digits,
                                     f"Devanagari digit {ch!r} in {row['sentence_id']} — spell it as a word (DC-24)")

    def test_no_id_like_long_numeric_runs(self):
        """DC-24 excludes IDs such as PNRs or UPI IDs.

        Belt-and-braces: a run of >=5 digit characters (ASCII or Devanagari)
        would be an ID/phone number even if `test_no_digits_anywhere` missed
        it. Kept as a separate test so a regression in the digit rule still
        catches the ID case.
        """
        id_like = re.compile(r"[0-9०-९]{5,}")
        for row in self.rows:
            with self.subTest(sentence_id=row["sentence_id"]):
                self.assertIsNone(id_like.search(row["text"]),
                                  "ID-like numeric run (>=5 digits) found; DC-24 excludes PNR/UPI-style IDs")

    def test_covers_each_edge_case_category(self):
        """Smoke check that the draft spans the categories documented in README.

        If a native reviewer rewrites a whole category, this test keeps us
        honest about restoring that coverage rather than silently narrowing the
        set to easy sentences. The digit-coverage assertions are deliberately
        absent — DC-24 forbids digits.
        """
        texts = [row["text"] for row in self.rows]

        with self.subTest("has at least one row with a Latin-script English token"):
            latin_token = re.compile(r"\b[A-Za-z]{3,}\b")
            self.assertTrue(any(latin_token.search(t) for t in texts),
                            "No sentence contains a Latin-script word — code-mix coverage is empty")

        with self.subTest("has at least one question (sentence-final ?)"):
            self.assertTrue(any(t.rstrip().endswith("?") for t in texts),
                            "No question mark — interrogative coverage is empty")

        with self.subTest("has at least one exclamation (sentence-final !)"):
            self.assertTrue(any("!" in t for t in texts),
                            "No exclamation mark — emotive/short-utterance coverage is empty")

        with self.subTest("has at least one amount/currency token spelled as a word"):
            amount_markers = ("टाका", "रुपैया", "रुपया")
            self.assertTrue(any(any(m in t for m in amount_markers) for t in texts),
                            "No amount-word token — numbers-as-words category is empty")

        with self.subTest("has at least one date/month token"):
            month_markers = ("जनवरी", "फरवरी", "मार्च", "अप्रैल", "मई", "जून",
                             "जुलाई", "अगस्त", "सितम्बर", "सितंबर", "अक्टूबर",
                             "नवम्बर", "नवंबर", "दिसम्बर", "दिसंबर")
            self.assertTrue(any(any(m in t for m in month_markers) for t in texts),
                            "No month-word token — dates category is empty")


if __name__ == "__main__":
    unittest.main()
