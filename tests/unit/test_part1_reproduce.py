"""Part 1 reproduction: frozen-hash checks (reproduce_part1.py) and the master script (scripts/run_part1.sh)."""
import hashlib
import importlib.util
import io
import json
import re
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


repro = load_script("reproduce_part1", "scripts/data/reproduce_part1.py")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def quiet(fn, *args, **kwargs):
    with redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


class FrozenConfig(unittest.TestCase):
    def test_shipped_config_names_both_final_manifests(self):
        frozen = repro.load_config(repro.DEFAULT_CONFIG)["frozen"]
        self.assertEqual(frozen["pipeline_manifest"]["sha256"][:8], "582b22a2")
        self.assertEqual(frozen["baseline_pipeline_manifest"]["sha256"][:8], "271fdc8a")
        self.assertEqual(frozen["manifest_final"]["sha256"][:8], "d64f7f33")
        self.assertEqual(frozen["quality_policy"]["path"], "configs/part1_data/quality_gate_policy.v1.json")

    def test_policy_and_denoising_config_hashes_match_the_repo_files(self):
        frozen = repro.load_config(repro.DEFAULT_CONFIG)["frozen"]
        for name in ("quality_policy", "denoising_config"):
            self.assertEqual(repro.sha256_file(REPO / frozen[name]["path"]), frozen[name]["sha256"], name)

    def test_rejects_short_hash_and_missing_section(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "c.json"
            bad.write_text(json.dumps({"frozen": {"x": {"path": "a", "sha256": "abc"}}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "short hash"):
                repro.load_config(bad)
            bad.write_text(json.dumps({}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing section"):
                repro.load_config(bad)


class Verify(unittest.TestCase):
    def test_match_then_tampered_then_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {"frozen": {"m": {"path": "runs/m.csv", "sha256": write(root / "runs/m.csv", b"kept\n")}}}
            self.assertTrue(quiet(repro.verify, config, root))
            (root / "runs/m.csv").write_bytes(b"kept\r\n")  # a line-ending change is a mismatch
            self.assertFalse(quiet(repro.verify, config, root))
            (root / "runs/m.csv").unlink()
            self.assertFalse(quiet(repro.verify, config, root))


def find_bash():
    """A bash that can run this checkout's Python: Git Bash on Windows (WSL's bash cannot), else bash."""
    if sys.platform == "win32":
        git = shutil.which("git")
        roots = list(Path(git).resolve().parents)[:3] if git else []
        for candidate in [root / "bin/bash.exe" for root in roots] + [root / "usr/bin/bash.exe" for root in roots]:
            if candidate.exists():
                return str(candidate)
        return None
    return shutil.which("bash")


@unittest.skipUnless(find_bash(), "bash is required")
class MasterScript(unittest.TestCase):
    SCRIPT = REPO / "scripts/run_part1.sh"

    def run_script(self, *args, **env):
        import os
        import subprocess
        full_env = dict(os.environ, DRY_RUN="1", PY3=Path(sys.executable).as_posix())
        full_env.update(env)
        return subprocess.run([find_bash(), "scripts/run_part1.sh", *args], capture_output=True, text=True,
                              encoding="utf-8", env=full_env, cwd=REPO)

    def commands(self, *args):
        done = self.run_script(*args)
        self.assertEqual(done.returncode, 0, done.stderr)
        return [line for line in done.stdout.splitlines() if line.startswith("+ ")]

    def test_script_has_lf_endings_and_help(self):
        self.assertNotIn(b"\r\n", self.SCRIPT.read_bytes())
        self.assertEqual(self.run_script("help").returncode, 0)

    def test_full_runs_every_stage_in_order(self):
        lines = self.commands("full", "t9")
        order = ["part1_run1.py fetch-respin", "part1_run1.py prepare --tag t9_run1 --source pool --chunks 64",
                 "part1_run1.py run --tag t9_run1", "part1_run1.py merge --tag t9_run1",
                 "part1_run2_w2v.py --run1-tag t9_run1 --out-tag t9_run2 --min-lid 0.4 --shard 0 --of 4",
                 "part1_run2_w2v.py --run1-tag t9_run1 --out-tag t9_run2 --min-lid 0.4 --shard 3 --of 4",
                 "part1_run2_select.py --run1-tag t9_run1 --w2v-tag t9_run2",
                 "run_quality_gate_manifest.py --manifest runs/part1_data/t9_run2/selection/manifest_final.csv"]
        positions = []
        for needle in order:
            hits = [i for i, line in enumerate(lines) if needle in line]
            self.assertTrue(hits, f"missing step: {needle}")
            positions.append(hits[0])
        self.assertEqual(positions, sorted(positions))
        gate = next(line for line in lines if "run_quality_gate_manifest.py" in line)
        self.assertIn("--policy configs/part1_data/quality_gate_policy.v1.json", gate)

    def test_selection_settings_are_the_frozen_run_settings(self):
        driver = (REPO / "scripts/data/run_run2_final.sh").read_text(encoding="utf-8")
        frozen = re.search(r"part1_run2_select\.py --run1-tag \"\$R1\" --w2v-tag \"\$R2\" \\\n\s+(.*?)\s+--out-name",
                           driver, re.S).group(1).replace("\\\n", " ").split()
        select = next(line for line in self.commands("full", "t9") if "part1_run2_select.py" in line)
        used = select.split("--w2v-tag t9_run2", 1)[1].split("--out-name")[0].split()
        self.assertEqual(used, frozen)

    def test_clip_list_uses_the_launchers_list_source(self):
        lines = self.commands("full", "t8", "runs/part1_data/t8_clips.csv")
        self.assertTrue(any("prepare --tag t8_run1 --source baseline --manifest runs/part1_data/t8_clips.csv --chunks 4"
                            in line for line in lines))
        self.assertFalse(any("--source pool" in line for line in lines))

    def test_refuses_frozen_and_bad_tags_and_the_baselines_folder(self):
        for args in (("full", "run1_pool_v1"), ("full", "quality_gated"), ("full", "selection"), ("full", "a b"),
                     ("full",)):
            done = self.run_script(*args)
            self.assertNotEqual(done.returncode, 0, args)
            self.assertIn("ERROR", done.stderr, args)
        for target in ("baselines/week1/new_build", "baselines/not/yet/there", "runs/../baselines/x"):
            done = self.run_script("baseline", target)
            self.assertNotEqual(done.returncode, 0, target)
            self.assertIn("never write into baselines/", done.stderr, target)

    def test_baseline_needs_a_token_and_a_new_folder(self):
        done = self.run_script("baseline", "runs/part1_data/does_not_exist_yet", DRY_RUN="0", HF_TOKEN="")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("HF_TOKEN", done.stderr)
        self.assertIn("exists", self.run_script("baseline", "configs").stderr)

    def test_unknown_command_fails(self):
        self.assertEqual(self.run_script("everything").returncode, 2)


if __name__ == "__main__":
    unittest.main()
