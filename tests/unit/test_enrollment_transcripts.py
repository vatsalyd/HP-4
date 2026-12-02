"""Enrollment transcripts with SraVaani (scripts/inference/enrollment_transcripts.py), with a fake ASR model."""
import csv
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("enrollment_transcripts", ROOT / "scripts/inference/enrollment_transcripts.py")
MOD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MOD)
SR = 16000


def speech_with_pauses(seconds=26.0):
    t = np.arange(int(seconds * SR)) / SR
    x = 0.3 * np.sin(2 * np.pi * 200 * t)
    for p in (5.0, 9.0, 17.0, 22.0):                          # 200 ms pauses
        x[int(p * SR):int((p + 0.2) * SR)] = 0
    return x.astype("float32")


class CutPointsTest(unittest.TestCase):
    def test_pieces_short_and_cut_in_pauses(self):
        x = speech_with_pauses()
        cuts = MOD.cut_points(x, SR, 12.0)
        bounds = [0, *cuts, len(x)]
        self.assertTrue(all(b1 - b0 <= 12 * SR for b0, b1 in zip(bounds, bounds[1:])))
        self.assertTrue(all(abs(float(x[c])) < 1e-6 for c in cuts))  # every cut lands in silence
        self.assertEqual(MOD.cut_points(x[:5 * SR], SR, 12.0), [])    # short clip: one piece


class PromptPiecesTest(unittest.TestCase):
    def test_leading_pieces_within_limit(self):
        b = [0, 8 * SR, 15 * SR, 26 * SR]
        self.assertEqual(MOD.prompt_pieces(b, SR, 10), 1)
        self.assertEqual(MOD.prompt_pieces(b, SR, 16), 2)
        self.assertEqual(MOD.prompt_pieces([0, 12 * SR, 20 * SR], SR, 5), 1)   # at least one piece


class EndSentenceTest(unittest.TestCase):
    def test_final_mark(self):
        self.assertEqual(MOD.end_sentence("उस रामानन्द की खोज करता है "), "उस रामानन्द की खोज करता है।")
        self.assertEqual(MOD.end_sentence("ஒரு மனிதனை அறிமுகம் செய்வது"), "ஒரு மனிதனை அறிமுகம் செய்வது.")
        self.assertEqual(MOD.end_sentence("lord but im glad"), "lord but im glad.")
        self.assertEqual(MOD.end_sentence("already done।"), "already done।")
        self.assertEqual(MOD.end_sentence("is it?"), "is it?")


class CliTest(unittest.TestCase):
    def test_writes_refs_in_probe_format(self):
        sf = __import__("soundfile")
        calls = []

        class Fake:
            def to(self, _):
                return self

            def eval(self):
                return self

            def transcribe(self, paths, batch_size, return_hypotheses):
                calls.append(paths)
                return [types.SimpleNamespace(text=f" part{i} ") for i, _ in enumerate(paths)]

        fake_tf = types.SimpleNamespace(AutoModel=types.SimpleNamespace(from_pretrained=lambda *a, **k: Fake()))
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(sys.modules, {"transformers": fake_tf}):
            d = Path(d)
            (d / "enr/spk1").mkdir(parents=True)
            sf.write(d / "enr/spk1/enrollment.wav", speech_with_pauses(), SR)
            with open(d / "speakers.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, ["speaker_id", "language", "enrollment_path"])
                w.writeheader()
                w.writerow(dict(speaker_id="spk1", language="hi", enrollment_path="spk1/enrollment.wav"))
            args = ["--speakers", str(d / "speakers.csv"), "--enr-dir", str(d / "enr"), "--out", str(d / "refs.json")]
            MOD.main(args)
            refs = json.loads((d / "refs.json").read_text(encoding="utf-8"))
            self.assertEqual(set(refs["spk1"]) >= {"language", "enrollment_path", "ref_text", "asr"}, True)
            self.assertEqual(refs["spk1"]["ref_text"], " ".join(f"part{i}" for i in range(len(calls[0]))) + ".")
            self.assertGreaterEqual(refs["spk1"]["pieces"], 3)
            self.assertTrue(refs["spk1"]["asr"].startswith("ARTPARK-IISc/SraVaani-1.0@"))
            with self.assertRaises(SystemExit):                      # never overwrites
                MOD.main(args)
            MOD.main(["--speakers", str(d / "speakers.csv"), "--enr-dir", str(d / "enr"), "--out",
                      str(d / "short/refs.json"), "--max-piece-s", "10", "--prompt-max-s", "10"])
            short = json.loads((d / "short/refs.json").read_text(encoding="utf-8"))["spk1"]
            self.assertEqual(short["ref_text"], "part0.")                    # first piece only, own text
            self.assertTrue(short["full_text"].startswith("part0 part1"))
            info = sf.info(str(d / "short" / short["prompt_path"]))
            self.assertLessEqual(info.duration, 10.0)
            self.assertAlmostEqual(float(short["prompt_seconds"]), info.duration, places=2)


if __name__ == "__main__":
    unittest.main()
