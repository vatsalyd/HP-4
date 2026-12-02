"""Indian English pool: text rules and tier selection (src/rime/part1_data/english_pool.py)."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.part1_data import english_pool as ep  # noqa: E402

S = json.loads((ROOT / "configs/part2_voice/english_pool_v1.json").read_text(encoding="utf-8"))["select"]


def clip(**kw):
    x = dict(p_eng=0.9, vad_status="complete", speech_seconds=4.0, clip_frac=0.0,
             whisper_text="There is one boy near the house.", sravaani_text="there is one boy near the house",
             human_text="")
    x.update(kw)
    return x


class TextTest(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(ep.number_words(33), "thirty three")
        self.assertEqual(ep.number_words(105), "one hundred five")
        self.assertEqual(ep.number_words(2026), "two thousand twenty six")
        self.assertEqual(ep.number_words(1_000_000), "one million")
        with self.assertRaises(ValueError):
            ep.number_words(-1)

    def test_normaliser_makes_whisper_and_sravaani_agree(self):
        self.assertEqual(ep.norm_words("Thirty-three prototypes, shouldn't!"),
                         ep.norm_words("thirty three prototypes shouldnt"))
        self.assertEqual(ep.norm_words("33 prototypes"), ["thirty", "three", "prototypes"])
        self.assertEqual(ep.norm_words("1,000 & 5%"), ["one", "thousand", "and", "five", "percent"])
        self.assertEqual(ep.norm_words("<noise> a [breathing] cat {x}"), ["a", "cat"])

    def test_human_transcript_only_when_latin(self):
        self.assertEqual(ep.human_english("<noise> There is one boy. [breathing]", 0.9), "There is one boy.")
        self.assertEqual(ep.human_english("కాట్ {cat} అండ్ {and} రోడ్డు {road}", 0.9), "")
        self.assertEqual(ep.human_english("यह एक मंदिर है", 0.9), "")
        self.assertEqual(ep.human_english("[noise]", 0.9), "")
        self.assertAlmostEqual(ep.latin_share("ab यह"), 0.5)

    def test_char_dist(self):
        self.assertEqual(ep.char_dist("a cat", "A cat."), 0.0)
        self.assertEqual(ep.char_dist("", ""), 0.0)
        self.assertEqual(ep.char_dist("", "x"), 1.0)
        self.assertGreater(ep.char_dist("a cat", "a dog"), 0.3)


class SelectTest(unittest.TestCase):
    def test_tiers(self):
        self.assertEqual(ep.select_clip(clip(), S)["tier"], "A")
        b = ep.select_clip(clip(sravaani_text="there is one boy near the hous"), S)
        self.assertEqual((b["tier"], b["text_source"]), ("B", "asr_near_WS"))
        c = ep.select_clip(clip(sravaani_text="completely different words here"), S)
        self.assertEqual(c["tier"], "C")
        h = ep.select_clip(clip(human_text="There is one boy near the house."), S)
        self.assertEqual((h["tier"], h["text"], h["dist_asr_human"]), ("H+", "There is one boy near the house.", 0.0))
        h2 = ep.select_clip(clip(human_text="A girl is sitting under a big tree today."), S)
        self.assertEqual(h2["tier"], "H")
        self.assertEqual(ep.select_clip(clip(), S)["text"], "There is one boy near the house.")

    def test_filters_in_order(self):
        self.assertEqual(ep.select_clip(clip(vad_status="vad_empty"), S)["reject_reason"], "vad:vad_empty")
        self.assertEqual(ep.select_clip(clip(whisper_text=""), S)["reject_reason"], "asr:empty")
        self.assertEqual(ep.select_clip(clip(p_eng=0.3), S)["reject_reason"], "lang")
        self.assertEqual(ep.select_clip(clip(speech_seconds=20), S)["reject_reason"], "dur")
        self.assertEqual(ep.select_clip(clip(clip_frac=0.01), S)["reject_reason"], "audio:clipping")
        r = ep.select_clip(clip(speech_seconds=1.0), S)
        self.assertEqual((r["reject_reason"], r["tier"]), ("dur", ""))     # below abs_min_sec: no rescue

    def test_option1_rescue(self):
        r = ep.select_clip(clip(speech_seconds=2.0), S)                     # short but the recognisers agree
        self.assertEqual((r["reject_reason"], r["override"], r["tier"]), ("", "dur", "A"))
        r = ep.select_clip(clip(speech_seconds=2.0, sravaani_text="nothing alike at all"), S)
        self.assertEqual(r["reject_reason"], "dur")                         # no agreement, no rescue
        fast = ep.select_clip(clip(speech_seconds=1.6), S)                  # also too fast: rescued once
        self.assertEqual(fast["reject_reason"], "")


if __name__ == "__main__":
    unittest.main()
