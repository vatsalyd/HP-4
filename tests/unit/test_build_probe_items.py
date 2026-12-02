"""Probe item builder and the Maithili native-tempo config."""
import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFS = {"open_en_1": {"language": "en", "enrollment_path": "open_en_1/enrollment.wav", "ref_text": "x"},
        "open_hi_1": {"language": "hi", "enrollment_path": "open_hi_1/enrollment.wav", "ref_text": "y"}}


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load("build_probe_items", "scripts/evaluation/build_probe_items.py")

    def test_cross_product_ids_and_stable_seeds(self):
        sents = [{"sentence_id": "01", "text": " हम घर जाइत छी। "}, {"sentence_id": "02", "text": "ई नीक अछि।"}]
        rows = self.mod.build(REFS, sents, "mai", 7)
        self.assertEqual([r["item_id"] for r in rows],
                         ["open_en_1/mai_01", "open_en_1/mai_02", "open_hi_1/mai_01", "open_hi_1/mai_02"])
        self.assertEqual(rows[0]["text"], "हम घर जाइत छी।")
        self.assertEqual(rows[2]["enrollment_language"], "hi")
        self.assertEqual(rows, self.mod.build(REFS, sents, "mai", 7))  # deterministic
        self.assertEqual({r["item_id"]: r["seed"] for r in rows},
                         {r["item_id"]: r["seed"] for r in self.mod.build(REFS, sents[::-1], "mai", 7)})
        self.assertNotEqual(rows[0]["seed"], self.mod.build(REFS, sents, "mai", 8)[0]["seed"])

    def test_language_column(self):
        sents = [{"sentence_id": "01", "text": "Hello.", "language": "en"}, {"sentence_id": "02", "text": "नमस्ते", "language": "hi"}]
        rows = self.mod.build(REFS, sents, None, 7)
        self.assertEqual([(r["item_id"], r["target_language"]) for r in rows[:2]],
                         [("open_en_1/en_01", "en"), ("open_en_1/hi_02", "hi")])
        with self.assertRaises(ValueError):
            self.mod.build(REFS, [{"sentence_id": "01", "text": "x"}], None, 7)

    def test_bad_sentences(self):
        for sents in ([{"sentence_id": "1", "text": "a"}, {"sentence_id": "1", "text": "b"}],
                      [{"sentence_id": "1", "text": "  "}]):
            with self.assertRaises(ValueError):
                self.mod.build(REFS, sents, "mai", 1)

    def test_writes_dt_dir_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "refs.json").write_text(json.dumps(REFS), encoding="utf-8")
            (d / "s.csv").write_text("sentence_id,text\n01,हम घर जाइत छी।\n", encoding="utf-8")
            args = ["--refs", str(d / "refs.json"), "--sentences", str(d / "s.csv"), "--lang", "mai",
                    "--seed", "3", "--out", str(d / "mai_dev")]
            self.mod.main(args)
            rows = list(csv.DictReader(open(d / "mai_dev/devtest_manifest.csv", encoding="utf-8")))
            self.assertEqual(len(rows), 2)
            self.assertTrue((d / "mai_dev/enrollment_ref_text.json").exists())
            with self.assertRaises(SystemExit):
                self.mod.main(args)


class MaiConfigTest(unittest.TestCase):
    def test_config(self):
        cfg = json.loads((ROOT / "configs/part2_voice/native_tempo_mai.json").read_text(encoding="utf-8"))
        v3 = json.loads((ROOT / "configs/part2_voice/native_tempo_v3.json").read_text(encoding="utf-8"))
        self.assertEqual((cfg["arms"], cfg["model"]), (v3["arms"], v3["model"]))
        self.assertEqual(cfg["items"]["languages"], ["mai"])
        self.assertEqual(cfg["native_tempo"]["rate"], {"mai": 4.51})
        gen = _load("probe_gen", "scripts/inference/omnivoice_anchor_probe.py")
        gen.check_arms(cfg["arms"], False, cfg["native_tempo"], ("mai",))
        # a 40-syllable Maithili sentence gets a few seconds, not a degenerate length
        self.assertTrue(200 < gen.native_tokens("क" * 40, "mai", cfg["native_tempo"]) < 300)


if __name__ == "__main__":
    unittest.main()
