"""Structural tests for the Part 3 contributed test set.

Rules under test, per midterm checklist §7 + PS p.9-10 Part 3 + Appendix B:

- 50 rows per language in inputs/replies_{lang}.csv (hi, ta).
- Row IDs match (hi|ta)_\\d{3}, are unique and stable.
- language column is 'hi-en' or 'ta-en'.
- Hindi reply text is Latin-script (no Tamil, no Devanagari) with amounts/
  dates/times/IDs allowed.
- Tamil reply text contains Tamil script with English code-mixed in Latin.
- Each reply has at most 40 whitespace-separated tokens.
- Every reply has at least one of amount/date/time/id/name in its entities[]
  array in answers/readings_{lang}.jsonl.
- Every readings row's entities list follows the schema (entity_id,
  type, surface, plus either accepted_readings for non-name or
  name_recording_path for name).
- No team-identifying substrings (iit, 9984, anthropic, claude, team-member
  names) anywhere in inputs or answers.
- The reviewer-applied fixes B1 ('15 days' in ta_048) and B2 ('PNR'
  transliteration in ta_012, ta_032) are preserved.
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2] / "contributed" / "part_3"
INPUTS = ROOT / "inputs"
ANSWERS = ROOT / "answers"
INTERNAL = ROOT / "internal"

ID_RE_HI = re.compile(r"^hi_\d{3}$")
ID_RE_TA = re.compile(r"^ta_\d{3}$")
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
TAMIL = re.compile(r"[஀-௿]")
ANON = re.compile(
    r"iit|9984|anthropic|claude|vatsal|shlok|divyam|lakshya|kushal|ashwin|viveka|vignesh",
    re.IGNORECASE,
)
REQUIRED_ENTITY_TYPES = {"amount", "date", "time", "id", "name"}
# email_upi is an ID sub-type (UPI handle with '.' and '@', Appendix B).
ALLOWED_ENTITY_TYPES = REQUIRED_ENTITY_TYPES | {"email_upi"}
NAME_PATH_RE = re.compile(r"^names/[a-z]+\.wav$")


def _load_csv(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _load_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


class Part3Inputs(unittest.TestCase):
    def test_hindi_inputs_have_exactly_fifty_rows(self) -> None:
        rows = _load_csv(INPUTS / "replies_hi.csv")
        self.assertEqual(len(rows), 50)

    def test_tamil_inputs_have_exactly_fifty_rows(self) -> None:
        rows = _load_csv(INPUTS / "replies_ta.csv")
        self.assertEqual(len(rows), 50)

    def test_hindi_reply_ids_match_pattern_and_are_unique(self) -> None:
        ids = [r["reply_id"] for r in _load_csv(INPUTS / "replies_hi.csv")]
        self.assertEqual(len(ids), len(set(ids)))
        for rid in ids:
            self.assertRegex(rid, ID_RE_HI)

    def test_tamil_reply_ids_match_pattern_and_are_unique(self) -> None:
        ids = [r["reply_id"] for r in _load_csv(INPUTS / "replies_ta.csv")]
        self.assertEqual(len(ids), len(set(ids)))
        for rid in ids:
            self.assertRegex(rid, ID_RE_TA)

    def test_language_column_matches_results_csv_codes(self) -> None:
        for r in _load_csv(INPUTS / "replies_hi.csv"):
            self.assertEqual(r["language"], "hi-en")
        for r in _load_csv(INPUTS / "replies_ta.csv"):
            self.assertEqual(r["language"], "ta-en")

    def test_every_reply_is_forty_words_or_fewer(self) -> None:
        for path in ("replies_hi.csv", "replies_ta.csv"):
            for r in _load_csv(INPUTS / path):
                with self.subTest(path=path, reply=r["reply_id"]):
                    self.assertLessEqual(len(r["text"].split()), 40)

    def test_hindi_text_contains_no_devanagari_or_tamil(self) -> None:
        """Checklist §7: Hindi-English replies written in Latin script."""
        for r in _load_csv(INPUTS / "replies_hi.csv"):
            with self.subTest(reply=r["reply_id"]):
                self.assertIsNone(DEVANAGARI.search(r["text"]), r["text"])
                self.assertIsNone(TAMIL.search(r["text"]), r["text"])

    def test_tamil_text_contains_tamil_script(self) -> None:
        """Checklist §7: Tamil-English replies written in Tamil script
        with English words in Latin."""
        for r in _load_csv(INPUTS / "replies_ta.csv"):
            with self.subTest(reply=r["reply_id"]):
                self.assertIsNotNone(TAMIL.search(r["text"]), r["text"])


class Part3Answers(unittest.TestCase):
    def test_hindi_readings_row_count_matches_inputs(self) -> None:
        self.assertEqual(len(_load_jsonl(ANSWERS / "readings_hi.jsonl")), 50)

    def test_tamil_readings_row_count_matches_inputs(self) -> None:
        self.assertEqual(len(_load_jsonl(ANSWERS / "readings_ta.jsonl")), 50)

    def test_every_hindi_reply_has_a_readings_row(self) -> None:
        input_ids = {r["reply_id"] for r in _load_csv(INPUTS / "replies_hi.csv")}
        answer_ids = {r["reply_id"] for r in _load_jsonl(ANSWERS / "readings_hi.jsonl")}
        self.assertEqual(input_ids, answer_ids)

    def test_every_tamil_reply_has_a_readings_row(self) -> None:
        input_ids = {r["reply_id"] for r in _load_csv(INPUTS / "replies_ta.csv")}
        answer_ids = {r["reply_id"] for r in _load_jsonl(ANSWERS / "readings_ta.jsonl")}
        self.assertEqual(input_ids, answer_ids)

    def test_every_reply_has_at_least_one_required_entity(self) -> None:
        for path in ("readings_hi.jsonl", "readings_ta.jsonl"):
            for row in _load_jsonl(ANSWERS / path):
                with self.subTest(path=path, reply=row["reply_id"]):
                    types = {e["type"] for e in row["entities"]}
                    self.assertTrue(
                        types & REQUIRED_ENTITY_TYPES,
                        f"{row['reply_id']}: no required entity types",
                    )

    def test_entity_schema_is_consistent(self) -> None:
        for path in ("readings_hi.jsonl", "readings_ta.jsonl"):
            for row in _load_jsonl(ANSWERS / path):
                for entity in row["entities"]:
                    with self.subTest(path=path, reply=row["reply_id"],
                                       entity=entity.get("entity_id")):
                        self.assertIn(entity["type"], ALLOWED_ENTITY_TYPES)
                        self.assertIn("entity_id", entity)
                        self.assertIn("surface", entity)
                        if entity["type"] == "name":
                            self.assertRegex(entity["name_recording_path"], NAME_PATH_RE)
                        else:
                            self.assertIn("accepted_readings", entity)
                            self.assertGreater(
                                len(entity["accepted_readings"]), 0,
                                f"{row['reply_id']}/{entity['entity_id']}: no readings",
                            )

    def test_reviewer_fix_b1_dropped_raw_digit_in_ta_048_reference(self) -> None:
        """B1: dev_ta_048's 'clean' had '15 days' — fix applied before packaging."""
        rows = {r["reply_id"]: r for r in _load_jsonl(INTERNAL / "reference_readings_ta.jsonl")}
        self.assertIn("ta_048", rows)
        ref = rows["ta_048"]["reference_reading"]
        self.assertNotIn("15 days", ref)
        self.assertIn("பதினைந்து days", ref)

    def test_reviewer_fix_b2_pnr_transliteration_in_tamil(self) -> None:
        """B2: dev_ta_012 / dev_ta_032 had 'பிஓஆர்' — correct Tamil PNR reads letter-by-letter."""
        rows = {r["reply_id"]: r for r in _load_jsonl(INTERNAL / "reference_readings_ta.jsonl")}
        for rid in ("ta_012", "ta_032"):
            with self.subTest(reply=rid):
                self.assertNotIn("பிஓஆர்", rows[rid]["reference_reading"])
                self.assertIn("பீ என் ஆர்", rows[rid]["reference_reading"])


    def test_tamil_reference_years_read_as_two_thousand(self) -> None:
        """B3: 'இருபது ஆயிரத்து' (twenty thousand) misread 2026/2027 as 20,026/20,027."""
        for row in _load_jsonl(INTERNAL / "reference_readings_ta.jsonl"):
            with self.subTest(reply=row["reply_id"]):
                self.assertNotIn("இருபது ஆயிரத்து", row["reference_reading"])


class Part3NamePool(unittest.TestCase):
    """v5 (30 Nov 2026, mid-term feedback "17 is thin"): 50 names, each used exactly twice.

    28 shared names (one WAV serves both scripts), 11 Hindi-only names
    (aspirates, vocalic r, nukta: sounds Tamil script cannot write) and
    11 Tamil-only names (zha, retroflex l/n, trilled r, alveolar n). The original 17 are kept.
    """

    ORIGINAL_17 = {"rahul", "priya", "arjun", "meera", "vikram", "divya", "rohan", "ananya", "rajesh",
                   "kavya", "suresh", "deepa", "amit", "karthik", "pooja", "saurabh", "bhavna"}

    def _name_paths(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for lang in ("hi", "ta"):
            out[lang] = {
                e["name_recording_path"]
                for row in _load_jsonl(ANSWERS / f"readings_{lang}.jsonl")
                for e in row["entities"] if e["type"] == "name"
            }
        return out

    def _slugs(self, paths: set[str]) -> set[str]:
        return {p.split("/")[-1][:-4] for p in paths}

    def test_pool_has_fifty_names_and_keeps_the_original_seventeen(self) -> None:
        paths = self._name_paths()
        all_slugs = self._slugs(paths["hi"] | paths["ta"])
        self.assertEqual(len(all_slugs), 50)
        self.assertTrue(self.ORIGINAL_17 <= all_slugs)

    def test_shared_names_are_used_once_in_each_language(self) -> None:
        for r in _load_csv(INTERNAL / "names_to_record.csv"):
            if r["languages"] == "hi-en;ta-en":
                with self.subTest(name=r["name_slug"]):
                    used = r["used_in_replies"].split(";")
                    self.assertEqual(sorted(u[:2] for u in used), ["hi", "ta"])

    def test_shared_hindi_only_and_tamil_only_split(self) -> None:
        paths = self._name_paths()
        hi, ta = self._slugs(paths["hi"]), self._slugs(paths["ta"])
        self.assertEqual(len(hi & ta), 28)
        self.assertEqual(len(hi - ta), 11)
        self.assertEqual(len(ta - hi), 11)
        self.assertTrue({"saurabh", "bhavna"} <= hi - ta, "aspirated Hindi-only names stay Hindi-only")

    def test_every_name_is_used_exactly_twice(self) -> None:
        for r in _load_csv(INTERNAL / "names_to_record.csv"):
            with self.subTest(name=r["name_slug"]):
                used = r["used_in_replies"].split(";")
                self.assertEqual(len(used), 2)
                self.assertEqual(int(r["used_in_replies_count"]), len(used))

    def test_every_name_entity_appears_in_its_reply_once_at_the_start(self) -> None:
        """Catches the ta_004 defect: an answers name that the reply text did not contain."""
        for lang in ("hi", "ta"):
            texts = {r["reply_id"]: r["text"] for r in _load_csv(INPUTS / f"replies_{lang}.csv")}
            for row in _load_jsonl(ANSWERS / f"readings_{lang}.jsonl"):
                names = [e for e in row["entities"] if e["type"] == "name"]
                with self.subTest(reply=row["reply_id"]):
                    self.assertEqual(len(names), 1)
                    text = texts[row["reply_id"]]
                    self.assertTrue(text.startswith(names[0]["surface"]), text[:30])
                    self.assertEqual(text.count(names[0]["surface"]), 1)

    def test_every_referenced_name_wav_is_in_the_recording_manifest(self) -> None:
        manifest = {r["planned_wav_path"] for r in _load_csv(INTERNAL / "names_to_record.csv")}
        paths = self._name_paths()
        self.assertEqual(paths["hi"] | paths["ta"], manifest)

    def test_recorded_status_matches_the_wav_files(self) -> None:
        """'recorded' rows have their WAV; 'to_record' rows are the open recording list."""
        for r in _load_csv(INTERNAL / "names_to_record.csv"):
            with self.subTest(name=r["name_slug"]):
                wav = ANSWERS / r["planned_wav_path"]
                self.assertIn(r["status"], {"recorded", "to_record"})
                if r["status"] == "recorded":
                    self.assertTrue(wav.is_file(), f"{wav} missing")
                if wav.is_file():
                    self.assertEqual(r["status"], "recorded", "a WAV exists; mark the row recorded")

    def test_languages_column_matches_where_the_name_is_used(self) -> None:
        for r in _load_csv(INTERNAL / "names_to_record.csv"):
            replies = r["used_in_replies"].split(";")
            with self.subTest(name=r["name_slug"]):
                langs = {x[:2] for x in replies}
                self.assertEqual(r["languages"], ";".join(f"{l}-en" for l in ("hi", "ta") if l in langs))
                if "hi" in langs:
                    self.assertTrue(r["devanagari"])
                if "ta" in langs:
                    self.assertTrue(r["tamil"])


class Part3SubmissionLayout(unittest.TestCase):
    """PS p.10/p.19: answers/ holds accepted readings and name recordings only."""

    def test_answers_folder_holds_only_submission_files(self) -> None:
        allowed = {"readings_hi.jsonl", "readings_ta.jsonl", "names", ".gitkeep"}
        self.assertTrue({p.name for p in ANSWERS.iterdir()} <= allowed)

    def test_inputs_folder_holds_only_replies(self) -> None:
        allowed = {"replies_hi.csv", "replies_ta.csv", ".gitkeep"}
        self.assertTrue({p.name for p in INPUTS.iterdir()} <= allowed)

    def test_upi_handles_cover_name_in_id_and_word_in_id(self) -> None:
        """Appendix B: a name (rahul, sharma) or word inside an ID is read as that word.
        *_007 carries the PS's own name example; *_015 carries an ordinary word."""
        expected = {"007": "rahul.sharma@oksbi", "015": {"hi": "bijli.bill@ybl", "ta": "minsaram.bill@ybl"}}
        native_rahul = {"hi": "राहुल", "ta": "ராகுல்"}
        for lang in ("hi", "ta"):
            rows = {r["reply_id"]: r for r in _load_jsonl(ANSWERS / f"readings_{lang}.jsonl")}
            upi = {k: next(e for e in rows[f"{lang}_{k}"]["entities"] if e["type"] == "email_upi") for k in expected}
            with self.subTest(lang=lang):
                self.assertEqual(upi["007"]["surface"], expected["007"])
                self.assertEqual(upi["015"]["surface"], expected["015"][lang])
                self.assertTrue(all(r.startswith(native_rahul[lang]) for r in upi["007"]["accepted_readings"]),
                                "the name inside the ID must be read as the name, not spelt out")


class Part3AppendixBCoverage(unittest.TestCase):
    """Item types from Appendix B that the set must exercise in each language."""

    def _entities(self, lang: str) -> list[dict]:
        return [e for row in _load_jsonl(ANSWERS / f"readings_{lang}.jsonl") for e in row["entities"]]

    def test_upi_handles_with_dot_and_at_are_present(self) -> None:
        for lang in ("hi", "ta"):
            with self.subTest(lang=lang):
                upis = [e for e in self._entities(lang) if e["type"] == "email_upi"]
                self.assertGreaterEqual(len(upis), 2)
                for e in upis:
                    self.assertIn("@", e["surface"])
                    self.assertIn(".", e["surface"])
                    joined = " | ".join(e["accepted_readings"])
                    self.assertIn("dot", joined)
                    self.assertIn("at the rate", joined)

    def test_double_and_triple_digit_readings_are_present(self) -> None:
        for lang in ("hi", "ta"):
            readings = [r for e in self._entities(lang) if e["type"] == "id"
                        for r in e["accepted_readings"]]
            with self.subTest(lang=lang):
                self.assertTrue(any("double " in r for r in readings))
                self.assertTrue(any("triple " in r for r in readings))

    def test_no_accepted_reading_contains_a_digit(self) -> None:
        """PS p.10: listeners write the words they hear and never convert to digits."""
        for lang in ("hi", "ta"):
            for e in self._entities(lang):
                for r in e.get("accepted_readings", []):
                    with self.subTest(lang=lang, entity=e["surface"], reading=r):
                        self.assertIsNone(re.search(r"[0-9०-९௦-௯]", r))

    def test_every_fact_has_a_native_script_reading(self) -> None:
        native = {"hi": DEVANAGARI, "ta": TAMIL}
        for lang in ("hi", "ta"):
            for e in self._entities(lang):
                if e["type"] == "name":
                    continue
                with self.subTest(lang=lang, entity=e["surface"]):
                    self.assertTrue(any(native[lang].search(r) for r in e["accepted_readings"]))

    def test_no_scale_change_readings_for_lakh_amounts(self) -> None:
        """Appendix B: 'million' readings are not accepted for lakh/crore text."""
        for lang in ("hi", "ta"):
            for e in self._entities(lang):
                if e["type"] == "amount":
                    for r in e["accepted_readings"]:
                        with self.subTest(lang=lang, entity=e["surface"], reading=r):
                            self.assertNotIn("million", r)
                            self.assertNotIn("hundred thousand", r)

    def test_every_numeral_fact_in_a_reply_has_readings(self) -> None:
        """Only duration ranges like '2-3 din' (not amount/date/time/ID) may stay unlisted."""
        for lang in ("hi", "ta"):
            texts = {r["reply_id"]: r["text"] for r in _load_csv(INPUTS / f"replies_{lang}.csv")}
            for row in _load_jsonl(ANSWERS / f"readings_{lang}.jsonl"):
                text = texts[row["reply_id"]]
                for e in row["entities"]:
                    text = text.replace(e["surface"], " ")
                with self.subTest(reply=row["reply_id"]):
                    leftovers = re.findall(r"\S*\d\S*", text)
                    self.assertTrue(all(re.fullmatch(r"\d+-\d+", t) for t in leftovers), leftovers)

    def test_hindi_reference_readings_keep_hindi_words_in_devanagari(self) -> None:
        latin_hindi = re.compile(r"\b(?:bhai|har|mahine|tarikh|baar|khul|lagenge|warna|dikh|ji)\b")
        for row in _load_jsonl(INTERNAL / "reference_readings_hi.jsonl"):
            with self.subTest(reply=row["reply_id"]):
                self.assertIsNone(latin_hindi.search(row["reference_reading"]))
                self.assertIsNotNone(DEVANAGARI.match(row["reference_reading"]),
                                     "name at the head should be in Devanagari")

    def test_no_reading_spells_out_punctuation_or_symbols(self) -> None:
        """Appendix B rejects 'colon' for times and 'rupee sign' for amounts."""
        for lang in ("hi", "ta"):
            for e in self._entities(lang):
                for r in e.get("accepted_readings", []):
                    with self.subTest(lang=lang, entity=e["surface"], reading=r):
                        self.assertNotIn("colon", r)
                        self.assertNotIn("rupee sign", r)
                        self.assertNotIn("NEEDS_REVIEW", r)


class Part3SymbolsAreRead(unittest.TestCase):
    """Reviewer rule (12 Nov 2026): a symbol in the reply must survive into every
    accepted reading. The rupee sign is said as the currency word, AM/PM as the
    part of day, and the dash of a day range as 'muthal' / 'to'."""

    CURRENCY = ("रुपये", "रुपया", "ரூபாய்", "rupees")
    DAYPART = re.compile(
        r"सुबह|दोपहर|शाम|रात|காலை|மதியம்|மாலை|இரவு"
        r"|\ba m\b|\bp m\b|in the morning|in the afternoon|in the evening|at night"
    )
    RANGE = re.compile(r"\d+\s*[-–]\s*\d+")

    def test_every_rupee_amount_reading_says_the_currency(self) -> None:
        for lang in ("hi", "ta"):
            for row in _load_jsonl(ANSWERS / f"readings_{lang}.jsonl"):
                for e in row["entities"]:
                    if e["type"] == "amount" and "₹" in e["surface"]:
                        for r in e["accepted_readings"]:
                            with self.subTest(reply=row["reply_id"], reading=r):
                                self.assertTrue(any(c in r for c in self.CURRENCY))

    def test_every_am_pm_time_reading_keeps_the_part_of_day(self) -> None:
        for lang in ("hi", "ta"):
            for row in _load_jsonl(ANSWERS / f"readings_{lang}.jsonl"):
                for e in row["entities"]:
                    if e["type"] == "time" and re.search(r"\b(AM|PM)\b", e["surface"]):
                        for r in e["accepted_readings"]:
                            with self.subTest(reply=row["reply_id"], reading=r):
                                self.assertIsNotNone(self.DAYPART.search(r))

    def test_tamil_day_ranges_are_listed_and_read_the_dash(self) -> None:
        texts = {r["reply_id"]: r["text"] for r in _load_csv(INPUTS / "replies_ta.csv")}
        for row in _load_jsonl(ANSWERS / "readings_ta.jsonl"):
            ranges = [e for e in row["entities"] if self.RANGE.search(e["surface"])]
            with self.subTest(reply=row["reply_id"]):
                self.assertEqual(len(ranges), len(self.RANGE.findall(texts[row["reply_id"]])))
                for e in ranges:
                    self.assertEqual(e["type"], "time")
                    for r in e["accepted_readings"]:
                        self.assertTrue("முதல்" in r or " to " in r, r)

    def test_tamil_reference_readings_keep_rupee_and_range_words(self) -> None:
        texts = {r["reply_id"]: r["text"] for r in _load_csv(INPUTS / "replies_ta.csv")}
        for row in _load_jsonl(INTERNAL / "reference_readings_ta.jsonl"):
            ref, text = row["reference_reading"], texts[row["reply_id"]]
            with self.subTest(reply=row["reply_id"]):
                self.assertGreaterEqual(ref.count("ரூபாய்"), text.count("₹"))
                self.assertIsNone(re.search(r"[஀-௿]+ to [஀-௿]+", ref))
                self.assertGreaterEqual(ref.count("முதல் "), len(self.RANGE.findall(text)))


class Part3Anonymity(unittest.TestCase):
    def test_no_team_identifier_in_any_contributed_file(self) -> None:
        for p in ROOT.rglob("*"):
            if p.is_file() and p.suffix in (".csv", ".jsonl"):
                with self.subTest(path=p.name):
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                    self.assertIsNone(ANON.search(txt),
                                       f"team identifier found in {p.name}")


if __name__ == "__main__":
    unittest.main()
