"""Post-freeze load shim for the Part 2 baseline (scripts/inference/parler_attn_shim.py), with a fake parler_tts."""
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHIM = ROOT / "scripts/inference/parler_attn_shim.py"
FAKE = '''class Base:
    @classmethod
    def from_pretrained(cls, path, **k):
        print("LOADED", cls.__name__, path, sorted(k["attn_implementation"].items())
              if isinstance(k["attn_implementation"], dict) else k["attn_implementation"])
        return cls()


class ParlerTTSForConditionalGeneration(Base):
    pass
'''
RUNNER = '''import sys
from parler_tts import ParlerTTSForConditionalGeneration
if __name__ == "__main__":
    ParlerTTSForConditionalGeneration.from_pretrained(sys.argv[1], attn_implementation=sys.argv[2])
    print("ARGV", sys.argv[1:])
'''


class ShimTest(unittest.TestCase):
    def run_shim(self, attn):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "parler_tts").mkdir()
            (d / "parler_tts/__init__.py").write_text(FAKE, encoding="utf-8")
            (d / "runner.py").write_text(RUNNER, encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(d), PYTHONDONTWRITEBYTECODE="1")
            return subprocess.run([sys.executable, "-B", str(SHIM), str(d / "runner.py"), "M", attn],
                                  capture_output=True, text=True, env=env, check=True).stdout

    def test_sdpa_becomes_week1_setting_and_args_pass_through(self):
        out = self.run_shim("sdpa")
        self.assertIn("LOADED ParlerTTSForConditionalGeneration M [('decoder', 'sdpa'), ('text_encoder', 'eager')]", out)
        self.assertIn("ARGV ['M', 'sdpa']", out)

    def test_other_settings_untouched(self):
        out = self.run_shim("eager")
        self.assertIn("LOADED ParlerTTSForConditionalGeneration M eager", out)
        self.assertNotIn("shim:", out)

    def test_bytes_match_the_file_used_on_5_dec(self):
        self.assertEqual(hashlib.sha256(SHIM.read_bytes()).hexdigest(),
                         "3b0b2bcbad2c21be0453a79472fbd396750a01499b4a15bb462a37207e1da9b7")


if __name__ == "__main__":
    unittest.main()
