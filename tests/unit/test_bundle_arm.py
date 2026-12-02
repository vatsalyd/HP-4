"""Part 2 arm bundles (configs/part2_voice/arms.json, scripts/release/bundle_arm.py)."""
import importlib.util
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bundle_arm", ROOT / "scripts/release/bundle_arm.py")
MOD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MOD)
ARMS = json.loads((ROOT / "configs/part2_voice/arms.json").read_text(encoding="utf-8"))


class ArmsTest(unittest.TestCase):
    def test_every_listed_file_exists_and_arms_are_separate(self):
        self.assertEqual(sorted(ARMS["arms"]), ["A", "B", "C"])
        for arm in ARMS["arms"]:
            with self.subTest(arm=arm):
                files = MOD.arm_files(ARMS, arm)
                self.assertEqual([f for f in files if not (ROOT / f).is_file()], [])
                self.assertIn("configs/part2_voice/arms.json", files)
        prefixes = [a["gpu_log_prefix"] for a in ARMS["arms"].values()]
        dirs = [a["run_dir"] for a in ARMS["arms"].values()]
        self.assertEqual(len(set(prefixes)), 3)
        self.assertEqual(len(set(dirs)), 3)
        with self.assertRaises(ValueError):
            MOD.arm_files(ARMS, "Z")

    def test_bundle_round_trip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            MOD.main(["--arm", "C", "--out", d])
            meta = json.loads((Path(d) / "C/BUNDLE.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["arm"], "C")
            self.assertEqual(len(meta["files"]), len(MOD.arm_files(ARMS, "C")))
            with tarfile.open(Path(d) / "C.tgz") as t:
                self.assertIn("C/configs/part2_voice/native_tempo_v3.json", t.getnames())
            with self.assertRaises(SystemExit):
                MOD.main(["--arm", "C", "--out", d])


if __name__ == "__main__":
    unittest.main()
