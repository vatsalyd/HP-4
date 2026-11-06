"""Reference/provenance checks for the complete Part 1 implementation plan."""
import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/Part_1_Improved_Dataset_Implementation_Plan.md"


class Part1ImplementationPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = PLAN.read_text(encoding="utf-8")
        cls.config = json.loads((ROOT / "configs/part1_data/source_and_dev.json").read_text(encoding="utf-8"))
        cls.spec = (ROOT / "docs/references/Track_1_Full_Execution_and_Team_Task_Spec.md").read_text(encoding="utf-8")

    def test_uses_authoritative_sources_and_existing_task_ids(self):
        for source in ("InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf", "discord_clarifications.md#dc-03",
                       "Track_1_Full_Execution_and_Team_Task_Spec.md#s7", "Track%201%20Q%26A.pdf"):
            self.assertIn(source, self.text)
        task_ids = set(re.findall(r"\bP1-\d{2}\b", self.text))
        expected = {f"P1-{i:02d}" for i in range(1, 11)}
        self.assertEqual(task_ids, expected)
        for task_id in task_ids:
            self.assertIn(f"### {task_id} —", self.spec)
        self.assertIn("subordinate to", self.text)

    def test_pool_and_development_numbers_match_implemented_configuration(self):
        self.assertIn(self.config["source_revision"], self.text)
        self.assertIn(f'{self.config["expected_source_rows"]:,}', self.text)
        self.assertIn(f'{self.config["expected_shards"]} shards', self.text)
        self.assertIn(f'**{self.config["dev_seed"]}**', self.text)
        # Validate the allocation table numerically rather than trusting its printed total.
        table = self.text.split("The current configuration uses seed", 1)[1].split("The selector separates", 1)[0]
        numbers = re.findall(r"^\| (Empty|Nonempty without restricted markers|Restricted marker) \| (\d+) \| (\d+) \| (\d+) \|$",
                             table, re.MULTILINE)
        self.assertEqual(len(numbers), 3)
        self.assertEqual(sum(int(r[1]) for r in numbers), self.config["calibration_count"])
        self.assertEqual(sum(int(r[2]) for r in numbers), self.config["dev_count"] - self.config["calibration_count"])
        self.assertEqual(sum(int(r[3]) for r in numbers), self.config["dev_count"])
        targets = {"Empty": "empty_original", "Nonempty without restricted markers": "nonempty_original",
                   "Restricted marker": "restricted_marker"}
        for row in numbers:
            self.assertEqual(int(row[1]) + int(row[2]), int(row[3]))
            self.assertEqual(int(row[3]), self.config["dev_targets"][targets[row[0]]])

    def test_production_and_audit_boundaries_are_explicit(self):
        for phrase in ("one resumable denoise → segment → transcribe → rescore → parse → select job", "100 calibration", "100 sealed audit",
                       "not PS quotas", "Lock the policy before opening sealed audit labels",
                       "mark that audit spent", "new unbiased sample", "not an unbiased",
                       "ASR fitting", "derived descendants", "official 100 authored"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, self.text)
        self.assertIn("assigned = completed + failed + not_processed", self.text)
        self.assertIn("remaining_audio_hours × measured_RTF", self.text)

    def test_read_only_baseline_and_matched_recipe_survive_dev_reservation(self):
        for phrase in ("10,031", "Prescribed baseline control exception",
                       "Do not apply this new exclusion to the mandated baseline control",
                       "Apply no development-reservation row filter inside the shared TTS loader",
                       "equal optimizer steps", "unchanged `baseline_pipeline_manifest.csv`",
                       "Final acceptance", "reported alongside"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase.lower(), self.text.lower())
        runbook = (ROOT / "docs/Part_1_Data_Preparation_SSH.md").read_text(encoding="utf-8")
        self.assertIn("mandated complete baseline control is an explicit exception", runbook)

    def test_interfaces_keep_path_id_and_provenance_distinctions(self):
        for phrase in ("repository-relative audio paths", "manifest-relative audio paths",
                       "shard-local `source_row`", "global scan position", "Join by audio hash",
                       "`path_base=repository`", "`path_base=manifest`", "`pair_id`", "`audio_sha256`",
                       "exact Part 1 population used for training", "provenance.csv", "training_exclusions.csv"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, self.text)

    def test_implemented_preparation_is_not_claimed_as_full_asr_system(self):
        for phrase in ("not a completed run on the actual SSH pool", "New native development labels",
                       "New ASR environment/weights/runner", "Not implemented or pinned",
                       "no actual ASR checkpoint SHA", "Planned modules, created only when"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase.lower(), self.text.lower())
        self.assertIn("their presence in this document does not mean those components exist", self.text)
        self.assertIn("not a verified label", self.text)
        self.assertIn("not invented calibrated probabilities", self.text)


if __name__ == "__main__":
    unittest.main()
