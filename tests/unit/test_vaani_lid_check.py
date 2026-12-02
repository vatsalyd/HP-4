"""Vaani language-share check (scripts/data/vaani_lid_check.py): the summary arithmetic and resume."""
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("vaani_lid_check", ROOT / "scripts/data/vaani_lid_check.py")
MOD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MOD)


def row(shard, dur, top, p, is_top):
    return dict(shard=shard, row=0, state="X", duration=dur, top=top, p_lang=p, lang="eng", is_top=is_top)


class SummaryTest(unittest.TestCase):
    def test_hours_shares_and_scale(self):
        rows = [row("a", 3600, "eng", 0.9, 1), row("a", 3600, "tel", 0.6, 0),
                row("b", 1800, "eng", 0.4, 1), row("b", 1800, "hin", 0.1, 0)]
        s = MOD.summarize(rows, n_shards=10)
        self.assertEqual(s["shards"], 2)
        self.assertAlmostEqual(s["total"]["h"], 3.0)
        self.assertAlmostEqual(s["total"]["top"], 1.5)   # 1 h + 0.5 h whose top label is eng
        self.assertAlmostEqual(s["total"]["p5"], 2.0)    # p >= 0.5: 0.9 and 0.6
        self.assertAlmostEqual(s["total"]["p8"], 1.0)
        self.assertAlmostEqual(s["scaled"]["h"], 15.0)   # 3 h over 2 shards x 10
        self.assertAlmostEqual(s["per_shard"]["b"]["top"], 0.5)

    def test_csv_strings_and_resume_skip(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "lid.csv"
            with open(out, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, MOD.COLUMNS + ["lang", "is_top"])
                w.writeheader()
                w.writerow(row("train-00000-of-00150.parquet", "7200", "eng", "0.85", "1"))
            # the shard is already in the CSV, so no model is loaded and only the summary runs
            MOD.main(["--lang", "eng", "--n-shards", "150", "--out", str(out), str(Path(d) / "train-00000-of-00150.parquet")])
            s = MOD.summarize(list(csv.DictReader(open(out, encoding="utf-8"))), 150)
        self.assertAlmostEqual(s["total"]["p8"], 2.0)
        self.assertAlmostEqual(s["scaled"]["p8"], 300.0)


if __name__ == "__main__":
    unittest.main()
