"""End-term Part 2 scorer (scripts/evaluation/score_part2_endterm.py): reference lookup, formulas, paired bootstrap."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("p2score", ROOT / "scripts/evaluation/score_part2_endterm.py")
MOD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MOD)


def rows(sim, cer, ref_sim=0.8, ref_cer=0.1, n=4):
    return [dict(pooled_id=f"{t}/{lang}_{i}", role=role, language=lang, similarity=sim[role], reference_similarity=ref_sim,
                 cer=cer[role], reference_cer=ref_cer)
            for lang in ("hi", "ta", "en") for i in range(n) for t in ("1960",) for role in ("system", "baseline")]


class ReferenceLookupTest(unittest.TestCase):
    def test_finds_each_layout_and_stops_on_missing_or_ambiguous(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "a/3089").mkdir(parents=True)
            (d / "a/3089/C_hi_09.wav").write_bytes(b"x")
            (d / "1960__t01_s2.wav").write_bytes(b"x")
            (d / "9309_spk_1.wav").write_bytes(b"x")
            got = MOD.find_references(d, ["3089/C_hi_09", "1960/t01_s2", "9309/spk_1"])
            self.assertEqual(got["3089/C_hi_09"].name, "C_hi_09.wav")
            with self.assertRaises(SystemExit):
                MOD.find_references(d, ["3089/C_hi_10"])
            (d / "3089__C_hi_09.wav").write_bytes(b"x")
            with self.assertRaises(SystemExit):
                MOD.find_references(d, ["3089/C_hi_09"])


class NoHostPathTest(unittest.TestCase):
    def test_stop_messages_and_tool_versions(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "items.csv").write_text("pooled_id,text\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as e:
                MOD.read_items(d / "items.csv")
            self.assertNotIn(str(d), str(e.exception.code))                   # file name only, no folder
        from unittest import mock
        with mock.patch("importlib.metadata.version", lambda name: "9.9"):    # the scoring env has these installed
            v = MOD.tool_versions()
        for k in ("transformers", "torch", "huggingface_hub", "python"):
            self.assertTrue(v[k])
        self.assertEqual(v["whisper"], MOD.WHISPER)


class FormulaTest(unittest.TestCase):
    def test_points_follow_the_instructions(self):
        res = {(r["measure"], r["role"]): r for r in MOD.summarize(
            rows({"system": 0.6, "baseline": 0.4}, {"system": 0.1, "baseline": 0.55}), seed=20261203)}
        self.assertAlmostEqual(res["speaker_similarity", "system"]["points"], 2 * 0.6 / 0.8, places=4)
        self.assertAlmostEqual(res["intelligibility", "baseline"]["points"], 1.5 * 0.45 / 0.9, places=4)
        self.assertAlmostEqual(res["intelligibility", "system"]["points"], 1.5, places=4)      # held at 1.5
        diff = res["speaker_similarity", "system_minus_baseline"]
        self.assertAlmostEqual(diff["points"], 2 * 0.2 / 0.8, places=4)
        self.assertEqual((diff["ci_low"], diff["ci_high"]), (diff["points"], diff["points"]))  # constant items

    def test_cap_and_reference_at_or_below_zero(self):
        res = {(r["measure"], r["role"]): r for r in MOD.summarize(
            rows({"system": 0.9, "baseline": 0.3}, {"system": 0.0, "baseline": 0.0}, ref_sim=-0.1, ref_cer=1.2),
            seed=20261203)}
        self.assertAlmostEqual(res["speaker_similarity", "system"]["points"], 2 * 0.9, places=4)  # own value
        self.assertAlmostEqual(res["intelligibility", "system"]["points"], 1.5, places=4)

    def test_ci_has_appendix_a_shape(self):
        r = rows({"system": 0.6, "baseline": 0.4}, {"system": 0.1, "baseline": 0.3})
        for x in r:
            x["similarity"] += (hash(x["pooled_id"]) % 7) / 100
        s = {(x["measure"], x["role"]): x for x in MOD.summarize(r, seed=20261203)}["speaker_similarity", "system"]
        self.assertLessEqual(s["ci_low"], s["points"])
        self.assertGreaterEqual(s["ci_high"], s["points"])


class SummaryStageTest(unittest.TestCase):
    def test_summary_writes_summary_and_means_from_items(self):
        import csv
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            r = rows({"system": 0.6, "baseline": 0.4}, {"system": 0.1, "baseline": 0.3})
            with open(d / "part2_items.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, list(r[0]))
                w.writeheader()
                w.writerows(r)
            MOD.main(["summary", "--out", str(d), "--seed", "20261203"])
            m = list(csv.DictReader(open(d / "part2_means.csv", encoding="utf-8")))
            self.assertEqual(list(m[0]), ["role", "language", "n", "similarity", "reference_similarity", "cer",
                                          "reference_cer"])
            self.assertEqual([(x["role"], x["language"], x["n"]) for x in m][:2], [("system", "hi", "4"), ("system", "ta", "4")])
            self.assertEqual((m[0]["similarity"], m[3]["cer"]), ("0.6", "0.3"))
            self.assertTrue((d / "part2_summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
