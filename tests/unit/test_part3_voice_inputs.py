"""Part 3 voice step converter (scripts/inference/part3_voice_inputs.py) and the two entry scripts."""
import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("p3v", ROOT / "scripts/inference/part3_voice_inputs.py")
MOD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MOD)


def jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


class ConvertTest(unittest.TestCase):
    def test_system_and_baseline_rows_map_to_part2_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            hi = jsonl(d / "hi.jsonl", [{"id": "8511/hi-en-14", "lang": "hi", "clean": "डॉक्टर व्यास"}])
            ta = jsonl(d / "ta.jsonl", [{"id": "3089/ta-040", "lang": "ta-en", "clean": "உங்க exam"}])
            (d / "replies.csv").write_text("pooled_id,text\n8511/hi-en-14,x\n3089/ta-040,y\n", encoding="utf-8")
            MOD.main(["--jsonl", str(hi), str(ta), "--speaker", "5709_spk2.wav", "--replies", str(d / "replies.csv"),
                      "--out", str(d / "o/inputs.csv")])
            rows = list(csv.DictReader(open(d / "o/inputs.csv", encoding="utf-8")))
            self.assertEqual([(r["item_id"], r["target_language"], r["enrollment_path"]) for r in rows],
                             [("8511/hi-en-14", "hi", "5709_spk2.wav"), ("3089/ta-040", "ta", "5709_spk2.wav")])
            self.assertEqual(rows[0]["text"], "डॉक्टर व्यास")                    # text passed through unchanged

    def test_stops_on_bad_input(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "replies.csv").write_text("pooled_id\na/1\nb/2\n", encoding="utf-8")
            cases = [[{"id": "a/1", "lang": "hi", "clean": "x"}],                                  # missing b/2
                     [{"id": "a/1", "lang": "hi", "clean": "x"}, {"id": "a/1", "lang": "hi", "clean": "y"}],
                     [{"id": "a/1", "lang": "fr", "clean": "x"}, {"id": "b/2", "lang": "hi", "clean": "y"}],
                     [{"id": "a/1", "lang": "hi", "clean": " "}, {"id": "b/2", "lang": "hi", "clean": "y"}]]
            for rows in cases:
                with self.assertRaises(SystemExit):
                    MOD.convert([jsonl(d / "x.jsonl", rows)], "s.wav", d / "replies.csv")


class EntryScriptTest(unittest.TestCase):
    def test_both_scripts_use_the_frozen_runner_and_seed(self):
        for name, run in (("part3_voice_system.sh", "part3_system_voice"), ("part3_voice_baseline.sh", "part3_baseline_voice")):
            text = (ROOT / "scripts/reproduce" / name).read_text(encoding="utf-8")
            for must in ("part3_voice_inputs.py", "part2_generate.py", "gpu_log.sh", run, "20261203",
                         "5709_spk2.wav", "omnivoice_lora_merged", "set -euo pipefail"):
                self.assertIn(must, text, f"{name} lacks {must}")


if __name__ == "__main__":
    unittest.main()
