"""Blind listening pack (scripts/evaluation/make_listen_pack.py)."""
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("make_listen_pack", ROOT / "scripts/evaluation/make_listen_pack.py")
MOD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MOD)


def setup(d: Path, items=("open_en_1/mai_mai_081", "open_ta_2/mai_mai_095")):
    with open(d / "m.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["item_id", "enrollment_path", "text"])
        w.writeheader()
        for i in items:
            spk = i.split("/")[0]
            w.writerow(dict(item_id=i, enrollment_path=f"{spk}/enrollment.wav", text=f"text {i}"))
            (d / "enr" / spk).mkdir(parents=True, exist_ok=True)
            (d / "enr" / spk / "enrollment.wav").write_bytes(b"enr-" + spk.encode())
            for arm in "AB":
                for mode in ("raw", "native_shrink"):
                    p = d / arm / mode / (i.replace("/", "__") + ".wav")
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(f"{arm}|{mode}|{i}".encode())


class ListenPackTest(unittest.TestCase):
    def test_blind_letters_and_key_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            setup(d)
            args = ["--manifest", str(d / "m.csv"), "--enr-dir", str(d / "enr"), "--system", f"A={d / 'A'}",
                    "--system", f"B={d / 'B'}", "--out", str(d / "pack")]
            MOD.main(args)
            key = list(csv.DictReader(open(d / "pack/key.csv", encoding="utf-8-sig")))
            self.assertEqual(len(key), 8)
            for k in key:   # every letter file holds exactly the clip the key says
                body = (d / "pack" / f"{k['nn']}_{k['letter']}.wav").read_bytes().decode()
                self.assertEqual(body, f"{k['arm']}|{k['mode']}|{k['item_id']}")
            self.assertEqual((d / "pack/01_0_enrollment.wav").read_bytes(), b"enr-open_en_1")
            orders = [[k["arm"] + k["mode"] for k in key if k["nn"] == nn] for nn in ("01", "02")]
            self.assertEqual(sorted(orders[0]), sorted(orders[1]))
            page = (d / "pack/index.html").read_text(encoding="utf-8")
            self.assertIn('src="02_b.wav"', page)
            self.assertIn("text open_ta_2/mai_mai_095", page)
            self.assertNotIn("native_shrink", page)          # the page never names a system
            with self.assertRaises(SystemExit):          # never overwrites a pack
                MOD.main(args)

    def test_missing_clip_stops(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            setup(d)
            (d / "B/raw/open_ta_2__mai_mai_095.wav").unlink()
            with self.assertRaises(SystemExit):
                MOD.main(["--manifest", str(d / "m.csv"), "--enr-dir", str(d / "enr"), "--system", f"A={d / 'A'}",
                          "--system", f"B={d / 'B'}", "--out", str(d / "pack")])
            self.assertFalse((d / "pack").exists())

    def test_one_per_sentence_rotates_speakers(self):
        items = [dict(item_id=f"{spk}/mai_mai_{s:03d}") for spk in ("en_1", "hi_1", "ta_1") for s in range(81, 88)]
        got = [i["item_id"] for i in MOD.one_per_sentence(items)]
        self.assertEqual(len(got), 7)
        self.assertEqual(len({g.split("/")[1] for g in got}), 7)
        self.assertEqual([g.split("/")[0] for g in got][:4], ["en_1", "hi_1", "ta_1", "en_1"])
        cross = [dict(item_id=f"{spk}/{lang}_0{n}") for spk in ("en_1", "hi_1", "ta_1") for lang in ("en", "hi", "ta")
                 for n in (1, 2) if not spk.startswith(lang)]           # nobody speaks their own language
        got = [i["item_id"] for i in MOD.one_per_sentence(cross)]
        self.assertEqual(len(got), 6)                                   # every sentence kept
        self.assertTrue(all(not g.startswith(g.split("/")[1][:2]) for g in got))

    def test_letters_deterministic_and_vary_by_item(self):
        s = ["A_raw", "A_native_shrink", "B_raw", "B_native_shrink", "C_raw", "C_native_shrink"]
        self.assertEqual(MOD.letters_for(1, "x", s), MOD.letters_for(1, "x", s))
        self.assertEqual(sorted(MOD.letters_for(1, "x", s).values()), list("abcdef"))
        self.assertTrue(any(MOD.letters_for(1, f"i{k}", s) != MOD.letters_for(1, "i0", s) for k in range(1, 6)))


if __name__ == "__main__":
    unittest.main()
