"""Part 2 scored-baseline runner (scripts/inference/part2_baseline_generate.py): pins match Week 1, seeds, inputs."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("p2b", ROOT / "scripts/inference/part2_baseline_generate.py")
MOD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MOD)
WEEK1 = ROOT / "baselines/week1/reproduction/notebooks"


class Week1ParityTest(unittest.TestCase):
    def test_pins_and_settings_match_the_approved_baseline(self):
        common = (WEEK1 / "part2_common.py").read_text(encoding="utf-8")
        for repo, rev in MOD.PINS.values():
            self.assertIn(f'("{repo}", "{rev}")', common)
        for name in ("SEED_CODE", "SEED_WEIGHTS", "SEED_CONFIG"):
            self.assertIn(f'{name} = "{getattr(MOD, name)}"', common)
        tts = (WEEK1 / "part2_tts_sources.py").read_text(encoding="utf-8")
        self.assertIn(MOD.DESCRIPTION[:60], tts)
        conv = (WEEK1 / "part2_convert.py").read_text(encoding="utf-8")
        self.assertIn("diffusion_steps=25, length_adjust=1.0, inference_cfg_rate=.7, fp16=True", conv)
        self.assertEqual((MOD.VC["diffusion_steps"], MOD.VC["inference_cfg_rate"], MOD.VC["f0_condition"]), (25, 0.7, False))

    def test_seed_policy_matches_week1(self):
        import hashlib
        self.assertEqual(MOD.item_seed(42, "a/b"),
                         (42 + int(hashlib.sha256(b"a/b").hexdigest()[:8], 16)) % 2**32)

    def test_inputs_and_stage_arguments(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "in.csv"
            p.write_text("item_id,enrollment_path,target_language,text\na,e.wav,hi,x\n", encoding="utf-8")
            with self.assertRaises(SystemExit):                       # convert needs its model paths
                MOD.main(["convert", "--inputs", str(p), "--out", str(Path(d) / "o")])
            p.write_text("item_id,enrollment_path,target_language,text\na,e.wav,hi,x\na,e.wav,hi,y\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                MOD.read_inputs(p)


if __name__ == "__main__":
    unittest.main()
