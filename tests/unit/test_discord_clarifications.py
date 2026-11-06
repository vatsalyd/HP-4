"""Provenance/scope checks for organiser replies supplied on 4 November.

These validate the reference log, not model quality or an external Discord feed.
"""
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
DOCUMENT = ROOT / "docs/references/discord_clarifications.md"


class DiscordClarificationProvenance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = DOCUMENT.read_text(encoding="utf-8")
        headings = list(re.finditer(r"^#{2,3} DC-(\d{2}) — .+$", cls.text, re.MULTILINE))
        cls.entries = {int(match[1]): cls.text[match.start():headings[i + 1].start() if i + 1 < len(headings) else
                                              cls.text.index("## Unanswered questions")]
                       for i, match in enumerate(headings)}

    def test_entries_have_unique_stable_anchors_and_new_source_attribution(self):
        ids = [int(value) for value in re.findall(r'<a id="dc-(\d{2})"></a>', self.text)]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(sorted(ids), list(range(1, max(ids) + 1)))
        self.assertTrue(set(range(1, 34)).issubset(self.entries))
        for number in range(20, 34):
            with self.subTest(entry=number):
                self.assertIn("**Confirmed answer:** Ankit", self.entries[number])
                self.assertIn("**Question", self.entries[number])
        self.assertIn("their timezone was not supplied", self.text)
        self.assertIn("Message permalinks were not supplied", self.text)

    def test_only_explicitly_resolved_october_dates_replace_old_relative_labels(self):
        for number, time in ((18, "03:38 AM"), (19, "11:56 PM")):
            entry = self.entries[number]
            self.assertIn(f"**28 October 2026, {time}**", entry)
            self.assertIn("**Provenance update:**", entry)
            self.assertIn("earlier supplied extract displayed", entry)
            self.assertIn("same answer, not a second clarification", entry)
        for number in (20, 21, 22, 29):
            self.assertIn("**1 November 2026, 03:40 AM**", self.entries[number])

    def test_relative_and_time_only_answer_dates_remain_unresolved(self):
        for number in (23, 24, 25, 26, 27, 28, 32):
            answer_attribution = self.entries[number].split("**Question", 1)[0]
            with self.subTest(entry=number):
                self.assertIn("Yesterday at", answer_attribution)
                self.assertNotRegex(answer_attribution, r"\d+ November 2026")
        self.assertIn('**“12:50 AM”**, date/timezone not supplied', self.entries[33])
        self.assertIn("Do not infer these dates", self.entries[33])

    def test_track2_allowances_are_separate_and_do_not_change_track1_scope(self):
        boundary = self.text.index('<a id="track-2-context"></a>')
        self.assertLess(self.text.index('<a id="dc-28"></a>'), boundary)
        self.assertGreater(self.text.index('<a id="dc-29"></a>'), boundary)
        for number in range(29, 34):
            with self.subTest(entry=number):
                self.assertIn("**Scope:** Track 2 only", self.entries[number])
        self.assertIn("does not add `round0.zip` to the Track 1 submission", self.entries[29])
        self.assertIn("does not independently authorize Track 1 output post-processing", self.entries[33])
        self.assertIn("**After that run, no output edits or choosing between generations.**", self.entries[33])
        self.assertIn("**exactly 10 renderings per description**", self.entries[33])

    def test_part1_sentence_refinement_does_not_modify_baseline_or_english_script(self):
        entry = self.entries[24]
        for phrase in ("**5–20 words**", "**Write numbers as words in Devanagari, not digits or symbols**",
                       "**Leave out IDs such as PNRs or UPI IDs.**", "not permission to normalize the frozen baseline",
                       "not a blanket instruction to put English words in Devanagari"):
            self.assertIn(phrase, entry)

    def test_part4_answers_inputs_and_blind_word_judgments_stay_distinct(self):
        for phrase in ("`answers/clip_metadata.csv` itself", "**two listeners per clip**",
                       "`answers/ratings.csv`", "`answers/heard_words.csv`",
                       "**final window, after outputs are locked**"):
            self.assertIn(phrase, self.entries[20])
        self.assertIn("**Every clip needs a `reference_audio_path`, including minimal-pair clips**", self.entries[26])
        self.assertIn("belongs in `inputs/`", self.entries[26])
        for phrase in ("**before seeing the text**", "**both listeners agree on the word heard**",
                       "Keep `text` and `target_word` as intended"):
            self.assertIn(phrase, self.entries[28])

    def test_scoring_details_preserve_qualifications_and_do_not_invent_new_quotas(self):
        for phrase in ("**not constant**", "**no minimum spread**", "without weighting by clip count",
                       "**six criterion–language combinations equally**", "**average ranks**",
                       "does not announce a reduction of the contributed-set size requirement"):
            self.assertIn(phrase, self.entries[27])
        for phrase in ("**Results points use absolute accuracy:**", "facts/names **3 points**",
                       "mixed-language reading **2 points**", "**complete system with the complete baseline on the same hardware**",
                       "**not clearly worse than the baseline's**"):
            self.assertIn(phrase, self.entries[25])
        self.assertIn("not an exhaustive limit", self.entries[22])
        self.assertIn("**“twelve million”**", self.entries[22])
        self.assertIn("No replacement metric or waiver supplied", self.text.split("## Unanswered questions", 1)[1])


if __name__ == "__main__":
    unittest.main()
