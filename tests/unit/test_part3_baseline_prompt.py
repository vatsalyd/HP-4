"""The frozen Part 3 baseline prompt (sarvam-m, Appendix C) stays byte-identical to the reference copy."""
from __future__ import annotations

import hashlib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPT = ROOT / "configs/part3_reader/sarvam_m_appendix_c_prompt.txt"
SPEC = ROOT / "docs/references/Track_1_Full_Execution_and_Team_Task_Spec.md"
FROZEN_SHA256 = "1ae0404628f9746b66fa07f4214beba1d1e8f1d90c2f9a048e074af289a28238"


def spec_prompt() -> str:
    text = SPEC.read_text(encoding="utf-8")
    sec = text[text.index("### 16.3 Exact Part 3 baseline prompt to preserve"):]
    start = sec.index("```text\n") + len("```text\n")
    return sec[start:sec.index("\n```", start)]


class FrozenBaselinePrompt(unittest.TestCase):
    def test_matches_the_reference_copy_byte_for_byte(self):
        self.assertEqual(PROMPT.read_bytes(), spec_prompt().encode("utf-8"))

    def test_hash_is_the_frozen_value(self):
        self.assertEqual(hashlib.sha256(PROMPT.read_bytes()).hexdigest(), FROZEN_SHA256)

    def test_single_reply_slot_lf_only_and_tamil_suffix_kept(self):
        raw = PROMPT.read_bytes()
        self.assertNotIn(b"\r", raw)
        text = raw.decode("utf-8")
        self.assertEqual(text.count("{reply}"), 1)
        self.assertTrue(text.endswith("{reply}"))
        self.assertIn("meeting-ல", text)
        self.assertNotIn("{", text.replace("{reply}", ""))

    def test_filling_replaces_only_the_reply(self):
        text = PROMPT.read_text(encoding="utf-8")
        filled = text.replace("{reply}", "Rahul ji, aapka ₹75,000 ka EMI 15/11/2026 ko debit hoga.")
        self.assertTrue(filled.startswith(text[:text.index("{reply}")]))
        self.assertNotIn("{reply}", filled)


if __name__ == "__main__":
    unittest.main()
