"""Part 2 system entry point (scripts/inference/part2_generate.py) with fake ASR and fake OmniVoice."""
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
spec = importlib.util.spec_from_file_location("part2_generate", ROOT / "scripts/inference/part2_generate.py")
MOD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MOD)
CFG = json.loads((ROOT / "configs/part2_voice/final_system.json").read_text(encoding="utf-8"))
SR = 16000


def speech(seconds):
    t = np.arange(int(seconds * SR)) / SR
    x = 0.3 * np.sin(2 * np.pi * 200 * t)
    for p in range(4, int(seconds), 5):
        x[p * SR:int((p + 0.2) * SR)] = 0
    return x.astype("float32")


class ConfigTest(unittest.TestCase):
    def test_final_settings_per_language(self):
        L = CFG["languages"]
        self.assertEqual(sorted(L), ["en", "hi", "mai", "ta"])
        for lang in ("hi", "ta"):
            self.assertEqual((L[lang]["prompt_max_s"], L[lang]["arm"]["duration_from"]), (10, "native"))
            self.assertEqual(L[lang]["arm"]["floor"], {"min_word_s": 0.25, "pause_s": 0.15})
        self.assertEqual((L["en"]["prompt_max_s"], L["en"]["arm"]["duration_from"]), (18, "enroll"))
        self.assertEqual((L["mai"]["prompt_max_s"], L["mai"]["arm"]["duration_from"]), (10, "enroll"))
        for s in L.values():
            self.assertEqual((s["arm"]["pad_duration"], s["arm"]["tail_s"]), (0.2, 0.3))
            self.assertNotIn("accent_instruct", s["arm"])
            MOD.PROBE.check_arms([s["arm"]], False, CFG["native_tempo"], tuple(L))

    def test_item_seed(self):
        self.assertEqual(MOD.item_seed(7, "a/b"), MOD.item_seed(7, "a/b"))
        self.assertNotEqual(MOD.item_seed(7, "a/b"), MOD.item_seed(8, "a/b"))
        self.assertLess(MOD.item_seed(7, "a/b"), 2**31)


class EndToEndTest(unittest.TestCase):
    def run_main(self, d, rows):
        import soundfile as sf
        calls, prompts = [], []

        class ASR:
            def to(self, _):
                return self

            def eval(self):
                return self

            def transcribe(self, paths, batch_size, return_hypotheses):
                return [types.SimpleNamespace(text=f"piece{i}") for i, _ in enumerate(paths)]

        class Model:
            sampling_rate = 24000

            def create_voice_clone_prompt(self, ref_audio, ref_text):
                prompts.append((sf.info(ref_audio).duration, ref_text))
                return ("PROMPT", ref_text)

        def fake_gen(model, text, lang, arm, prompt, anchor_prompt=None, target_tokens=None):
            calls.append((lang, arm["name"], target_tokens is not None, prompt))
            return np.full(2400, 0.1, dtype="float32"), {}

        mods = {"transformers": types.SimpleNamespace(AutoModel=types.SimpleNamespace(from_pretrained=lambda *a, **k: ASR())),
                "omnivoice": types.SimpleNamespace(OmniVoice=types.SimpleNamespace(from_pretrained=lambda *a, **k: Model())),
                "torch": types.SimpleNamespace(float16="fp16", cuda=types.SimpleNamespace(empty_cache=lambda: None))}
        with open(d / "in.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, ["item_id", "enrollment_path", "target_language", "text"])
            w.writeheader()
            w.writerows(rows)
        with mock.patch.dict(sys.modules, mods), mock.patch.object(MOD.PROBE, "generate_arm", fake_gen), \
                mock.patch.object(MOD.PROBE, "set_seed", lambda s: None):
            MOD.main(["--inputs", str(d / "in.csv"), "--enr-root", str(d / "enr"), "--model", "M", "--seed", "11",
                      "--out", str(d / "out")])
        return calls, prompts

    def test_one_output_per_input_and_routing(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "enr/s1").mkdir(parents=True)
            sf.write(d / "enr/s1/e.wav", speech(26), SR)
            rows = [dict(item_id=f"s1/{lang}_1", enrollment_path="s1/e.wav", target_language=lang, text="text one.")
                    for lang in ("hi", "ta", "en", "mai")]
            calls, prompts = self.run_main(d, rows)
            self.assertEqual([c[:3] for c in calls], [("hi", "floor_pad_tail", True), ("ta", "floor_pad_tail", True),
                                                       ("en", "pad_tail", False), ("mai", "pad_tail", False)])
            self.assertEqual(len(prompts), 2)                     # one prompt per (enrollment, prompt length)
            short, medium = sorted(p[0] for p in prompts)
            self.assertLessEqual(short, 10.0)
            self.assertTrue(10.0 < medium <= 18.0)
            self.assertTrue(all(p[1].endswith(".") for p in prompts))
            recs = list(csv.DictReader(open(d / "out/receipts.csv", encoding="utf-8")))
            self.assertEqual([r["status"] for r in recs], ["ok"] * 4)
            self.assertEqual(len(list((d / "out").glob("*.wav"))), 4)
            self.assertEqual(recs[0]["seed"], str(MOD.item_seed(11, "s1/hi_1")))
            calls2, _ = self.run_main(d, rows)                    # resume: nothing regenerated
            self.assertEqual(calls2, [])

    def test_bad_inputs_stop(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "x.csv").write_text("item_id,enrollment_path,target_language,text\na,e.wav,fr,hello\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                MOD.read_inputs(d / "x.csv", set(CFG["languages"]))
            (d / "y.csv").write_text("item_id,enrollment_path,target_language,text\na,e.wav,hi,x\na,e.wav,hi,y\n",
                                     encoding="utf-8")
            with self.assertRaises(SystemExit):
                MOD.read_inputs(d / "y.csv", set(CFG["languages"]))


if __name__ == "__main__":
    unittest.main()
