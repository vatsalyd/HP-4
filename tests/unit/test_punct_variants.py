"""Punctuation probe input (scripts/evaluation/punct_variants.py)."""
import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("punct_variants", ROOT / "scripts/evaluation/punct_variants.py")
MOD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MOD)
COLS = ["item_id", "speaker_id", "enrollment_language", "enrollment_path", "target_language", "sentence_id", "text", "seed"]


def items():
    texts = {"mai_001": "क, ख।", "mai_002": "ग?", "mai_003": "घ।", "mai_004": "ङ 'च', छ।"}
    return [dict(item_id=f"{spk}/mai_{s}", speaker_id=spk, enrollment_language="en", enrollment_path=f"{spk}/e.wav",
                 target_language="mai", sentence_id=s, text=t, seed=str(7 + k))
            for spk in ("en_1", "hi_1") for k, (s, t) in enumerate(texts.items())]


class PunctVariantsTest(unittest.TestCase):
    def test_variants(self):
        rows = MOD.variant_rows(items())
        ids = [r["item_id"] for r in rows]
        self.assertNotIn("en_1/mai_mai_003__orig", ids)                  # no punctuation of interest: dropped
        self.assertEqual(sum(i.endswith("__orig") for i in ids), 3)       # 001, 002, 004 once each
        self.assertFalse(any("mai_002__danda" in i for i in ids))         # question without comma: orig only
        d = {r["item_id"].split("__", 1)[1]: r for r in rows if "mai_001" in r["item_id"]}
        self.assertEqual((d["orig"]["text"], d["danda"]["text"], d["ellipsis"]["text"]), ("क, ख।", "क। ख।", "क... ख।"))
        self.assertEqual(len({r["seed"] for r in d.values()}), 1)         # same seed: only the text differs
        self.assertEqual(len({r["speaker_id"] for r in rows}), 2)         # speakers rotate

    def test_cli_writes_probe_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "dt").mkdir()
            with open(d / "dt/devtest_manifest.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, COLS)
                w.writeheader()
                w.writerows(items())
            (d / "dt/enrollment_ref_text.json").write_text("{}", encoding="utf-8")
            cfg = dict(items=dict(languages=["mai"], n_expected=160), arms=[dict(name="raw"), dict(name="native_shrink")])
            (d / "c.json").write_text(json.dumps(cfg), encoding="utf-8")
            MOD.main(["--dt-dir", str(d / "dt"), "--config", str(d / "c.json"), "--out", str(d / "out")])
            out = json.loads((d / "out/config.json").read_text(encoding="utf-8"))
            n = len(list(csv.DictReader(open(d / "out/devtest_manifest.csv", encoding="utf-8"))))
            self.assertEqual(([x["name"] for x in out["arms"]], out["items"]["n_expected"]), (["raw"], n))
            with self.assertRaises(SystemExit):
                MOD.main(["--dt-dir", str(d / "dt"), "--config", str(d / "c.json"), "--out", str(d / "out")])


if __name__ == "__main__":
    unittest.main()
