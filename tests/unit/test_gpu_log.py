"""GPU-time ledger wrapper (scripts/reproduce/gpu_log.sh)."""
import csv
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/reproduce/gpu_log.sh"
BASH = shutil.which("bash")


@unittest.skipIf(BASH is None, "bash not available")
class GpuLogTest(unittest.TestCase):
    def run_logged(self, log, *cmd):
        env = dict(os.environ, GPU_LOG=str(log), MSYS_NO_PATHCONV="1")
        return subprocess.run([BASH, str(SCRIPT), *cmd], env=env, capture_output=True, text=True, timeout=60)

    def test_rows_and_exit_code(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "gpu_log.csv"
            self.assertEqual(self.run_logged(log, "ok_run", "true").returncode, 0)
            self.assertEqual(self.run_logged(log, "bad_run", "bash", "-c", 'echo "x"; exit 3').returncode, 3)
            rows = list(csv.DictReader(open(log, encoding="utf-8")))
        self.assertEqual([r["run"] for r in rows], ["ok_run", "bad_run"])  # one header, then one row per run
        self.assertEqual([r["exit_code"] for r in rows], ["0", "3"])
        self.assertGreaterEqual(float(rows[0]["hours"]), 0.0)
        self.assertEqual(rows[1]["command"], "bash -c echo 'x'; exit 3")   # quotes made CSV-safe

    def test_usage(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.run_logged(Path(d) / "g.csv", "only_name").returncode, 2)

    def test_killed_wrapper_still_writes_row(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "gpu_log.csv"
            env = dict(os.environ, GPU_LOG=str(log), MSYS_NO_PATHCONV="1")
            script = f"bash '{SCRIPT.as_posix()}' killed_run sleep 30 & p=$!; sleep 1; kill -TERM $p; wait $p; echo rc=$?"
            r = subprocess.run([BASH, "-c", script], env=env, capture_output=True, text=True, timeout=60)
            self.assertIn("rc=143", r.stdout, r.stderr)
            rows = list(csv.DictReader(open(log, encoding="utf-8")))
        self.assertEqual([(x["run"], x["exit_code"]) for x in rows], [("killed_run", "143")])


if __name__ == "__main__":
    unittest.main()
