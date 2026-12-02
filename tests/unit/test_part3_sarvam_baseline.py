import ast
import unittest
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "scripts" / "inference" / "part3_sarvam_baseline"
FILES = ["rewrite_dataset_sarvam_v100_pairs_timing.py", "compare_models_v2.py"]


class SarvamBaselineScriptsTest(unittest.TestCase):
    def test_files_present_and_parse(self):
        for name in FILES:
            src = (D / name).read_text(encoding="utf-8")
            ast.parse(src)

    def test_greedy_no_thinking_sarvam_m(self):
        src = (D / FILES[0]).read_text(encoding="utf-8")
        self.assertIn('MODEL_NAME = "sarvamai/sarvam-m"', src)
        self.assertIn("do_sample=False", src)
        self.assertIn("enable_thinking=False", src)

    def test_no_secrets(self):
        for name in FILES:
            src = (D / name).read_text(encoding="utf-8")
            self.assertNotRegex(src, r"hf_[A-Za-z0-9]{20,}")
            self.assertNotIn("/home/", src)


if __name__ == "__main__":
    unittest.main()
