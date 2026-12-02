"""Appendix A selection for Part 2 (scripts/evaluation/select_part2_eval.py)."""
import csv
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("sel2", ROOT / "scripts/evaluation/select_part2_eval.py")
MOD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MOD)


def pooled(teams=("9984", "1111", "2222", "3333", "4444"), per=12):
    return [dict(team_id=t, item_id=f"{lang}_{i:02d}", language=lang, text=f"t{i}")
            for t in teams for lang in ("hi", "ta", "en", "mai") for i in range(per)]


class SelectTest(unittest.TestCase):
    def test_items_follow_appendix_a(self):
        rows = pooled()
        got = MOD.select_items(rows, 7)
        self.assertEqual([sum(r["selection"] == f"part2_items_{l}" for r in got) for l in ("hi", "ta", "en")], [25] * 3)
        self.assertFalse(any(r["team_id"] == "9984" or r["language"] == "mai" for r in got))
        hi = [r["pooled_id"] for r in got if r["language"] == "hi"]
        cand = sorted({f"{r['team_id']}/{r['item_id']}" for r in rows if r["language"] == "hi" and r["team_id"] != "9984"},
                      key=lambda i: (int(hashlib.sha256(f"7|part2_items_hi|{i}".encode()).hexdigest(), 16), i.encode()))
        self.assertEqual(hi, cand[:25])                       # independent re-implementation of the rule
        self.assertNotEqual(hi, [r["pooled_id"] for r in MOD.select_items(rows, 8) if r["language"] == "hi"])

    def test_opponents(self):
        opp = MOD.select_opponents(["9984", "1111", "2222", "3333", "4444"], 7)
        self.assertEqual(len(opp), 3)
        self.assertNotIn("9984", opp)
        with self.assertRaises(ValueError):
            MOD.select_opponents(["9984", "1111"], 7)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with open(d / "items.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, ["team_id", "item_id", "language", "text"])
                w.writeheader()
                w.writerows(pooled())
            (d / "teams.txt").write_text("9984\n1111\n2222\n3333\n4444\n", encoding="utf-8")
            MOD.main(["--items", str(d / "items.csv"), "--teams", str(d / "teams.txt"), "--seed", "5", "--out", str(d / "o")])
            meta = json.loads((d / "o/selection.json").read_text(encoding="utf-8"))
            self.assertEqual((meta["counts"], len(meta["opponents"])), ({"hi": 25, "ta": 25, "en": 25}, 3))
            sel = list(csv.DictReader(open(d / "o/part2_selected_items.csv", encoding="utf-8")))
            self.assertEqual(len(sel), 75)
            self.assertEqual(sel[0]["text"][0], "t")              # input columns kept


if __name__ == "__main__":
    unittest.main()
