"""Validate the active execution plan; these checks do not run an ASR model."""
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "docs/references/Track_1_Full_Execution_and_Team_Task_Spec.md"
TASK_ID = r"(?:FND|P[1-4]|TEST|INT)-\d{2}"


class ExecutionSpecContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = SPEC.read_text(encoding="utf-8")

    def test_task_ids_and_dependencies_survive_execution_change(self):
        families = {"FND": 5, "P1": 10, "P2": 6, "P3": 11,
                    "P4": 8, "TEST": 6, "INT": 8}
        expected = {f"{family}-{index:02d}" for family, count in families.items()
                    for index in range(1, count + 1)}
        actual = re.findall(rf"^### ({TASK_ID}) — ", self.text, re.MULTILINE)
        self.assertEqual(len(actual), 54)
        self.assertEqual(len(actual), len(set(actual)), "Task IDs must be unique")
        self.assertEqual(set(actual), expected)
        for line in self.text.splitlines():
            if "**Dependencies:**" in line:
                for dependency in re.findall(TASK_ID, line.split("**Dependencies:**", 1)[1]):
                    with self.subTest(dependency=dependency):
                        self.assertIn(dependency, expected)

    def test_single_system_change_has_provenance_and_resolving_anchor(self):
        anchors = re.findall(r'<a id="([^"]+)"></a>', self.text)
        self.assertEqual(len(anchors), len(set(anchors)))
        for anchor in re.findall(r"\[[^\]]+\]\(#([^)]+)\)", self.text):
            with self.subTest(anchor=anchor):
                self.assertIn(anchor, anchors)
        self.assertIn("p1-single-system", anchors)
        announcement = next(line for line in self.text.splitlines()
                            if line.startswith("**User-directed execution change,"))
        self.assertIn("29 October 2026", announcement)
        self.assertIn("not an organiser requirement", announcement)
        self.assertIn("must still be selected and verified", announcement)
        version_row = next(line for line in self.text.splitlines()
                           if line.startswith("| 1.0.2 |"))
        self.assertIn("User-directed", version_row)

    def test_no_obsolete_distributed_asr_in_active_instructions(self):
        # Keep the original version-log entry as history, rather than rewriting it.
        active = self.text.split("### 16.4 Version log", 1)[0]
        forbidden = (r"four(?:-way| disjoint)? ASR", r"four workers",
                     r"four partitions", r"all four jobs", r"all workers",
                     r"each worker", r"SHA256\(source_id\).*mod 4",
                     r"effective_workers", r"P1 worker → merger")
        for pattern in forbidden:
            with self.subTest(pattern=pattern):
                self.assertNotRegex(active, re.compile(pattern, re.IGNORECASE))
        structure = (ROOT / "docs/Structure_and_Integration.md").read_text(encoding="utf-8")
        data_row = next(line for line in structure.splitlines()
                        if line.startswith("| `src/rime/part1_data/`"))
        self.assertIn("one resumable SSH IndicConformer-RNNT + KenLM job", data_row)
        self.assertIn("pyannote VAD segmentation on clean 16 kHz audio", data_row)
        self.assertIn("deterministic parsing", data_row)
        self.assertIn("language-aware selection", data_row)
        self.assertNotIn("partitions", data_row)

    def test_single_run_handoff_documents_resume_and_data_boundaries(self):
        contract = self.text.split("### 7.2 Single-system transcription execution contract", 1)[1]
        contract = contract.split("### P1-01", 1)[0]
        required = ("/home/iitm150/HP-4", "asr_job_manifest.csv", "source_id",
                    "weight hashes", "`mai`", "checkpoint/code revisions",
                    "environment and host/GPU identity", "one active writer",
                    "atomic", "per-ID progress ledger", "input/audio/model/code/config",
                    "Refuse incompatible reuse", "attempt history",
                    "`not_processed`", "`failed`", "canonical transcript table",
                    "runs/part1_data/<run_id>/", "Vaani-only Maithili speech",
                    "calibration/audit separation", "contributed-test exclusions",
                    "matched TTS control", "tested interruption/resume")
        for requirement in required:
            with self.subTest(requirement=requirement):
                self.assertIn(requirement, contract)
        p1_04 = self.text.split("### P1-04", 1)[1].split("### P1-05", 1)[0]
        self.assertIn("assigned = completed + failed + not_processed", p1_04)
        self.assertIn("Do not label a run with unprocessed IDs complete", p1_04)
        self.assertIn("reject unexpected IDs, duplicate canonical rows", p1_04)
        self.assertIn("single full transcription job", self.text)
        self.assertIn("remaining_audio_hours × measured_RTF`", self.text)


if __name__ == "__main__":
    unittest.main()
