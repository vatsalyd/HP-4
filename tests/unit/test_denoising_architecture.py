"""Validate the user-directed denoising plan; no model/quality run is claimed."""
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


class DenoisingArchitecture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = (ROOT / "docs/references/Track_1_Full_Execution_and_Team_Task_Spec.md").read_text(encoding="utf-8")
        cls.plan = (ROOT / "docs/Part_1_Improved_Dataset_Implementation_Plan.md").read_text(encoding="utf-8")
        cls.gate = cls.spec.split("### 7.3 DeepFilterNet:", 1)[1].split("### P1-01", 1)[0]
        cls.detail = cls.plan.split("### C0. Add DeepFilterNet", 1)[1].split("### C1.", 1)[0]

    def test_both_diagrams_put_denoising_before_asr_and_preserve_baseline_branch(self):
        self.assertIn("V --> UP[Resample to 48 kHz]", self.spec)
        self.assertIn("UP --> N[DeepFilterNet after 100-clip calibration gate]", self.spec)
        self.assertIn("N --> DN[Resample to 16 kHz]", self.spec)
        self.assertIn("DN --> VAD[pyannote VAD on clean 16 kHz audio]", self.spec)
        self.assertIn("VAD --> A[IndicConformer encoder + RNNT decoder]", self.spec)
        self.assertIn("A --> LM[KenLM rescoring]", self.spec)
        self.assertIn("LM --> DP[Deterministic parsing: strip tags, brackets, noise markers; normalize whitespace and Unicode]", self.spec)
        self.assertIn("DP --> L[Language-aware selection: Hindi/unknown rejection + keep/drop/repair]", self.spec)
        self.assertIn("V[Permitted Vaani Maithili pool] --> B[Prescribed baseline cleaning]", self.spec)
        self.assertIn("L --> PM[Improved training manifest]", self.spec)
        # Plan pipeline mermaid: DFN before VAD, parsing is text-cleanup only, language rejection
        # has moved into language-aware selection downstream of parsing.
        self.assertIn("SRC --> UP[Resample 16 kHz → 48 kHz<br/>pinned resampler + length check]", self.plan)
        self.assertIn("UP --> DFN[DeepFilterNet denoising", self.plan)
        self.assertIn("DFN --> DN[Resample 48 kHz → 16 kHz<br/>clean audio at pyannote's native rate]", self.plan)
        self.assertIn("DN --> VAD[pyannote voice-activity detection<br/>clean audio → segments", self.plan)
        self.assertIn("VAD --> ASR[IndicConformer encoder<br/>+ RNNT decoder per segment", self.plan)
        self.assertIn("ASR --> LM[KenLM rescoring", self.plan)
        self.assertIn("LM --> DP[Deterministic parsing: text cleanup only]", self.plan)
        self.assertIn("DP --> DP1[strip annotation tags", self.plan)
        self.assertIn("SEL --> SEL1{language_id_and_rejection", self.plan)

    def test_gate_uses_existing_100_calibration_not_the_sealed_100(self):
        config = json.loads((ROOT / "configs/part1_data/source_and_dev.json").read_text())
        self.assertEqual(config["calibration_count"], 100)
        self.assertEqual(config["dev_count"] - config["calibration_count"], 100)
        for text in (self.gate, self.detail):
            with self.subTest(scope=text[:50]):
                self.assertIn("100 calibration", text)
                self.assertIn("100 audit clips sealed", text)
                self.assertIn("same", text)
        self.assertIn("not 100 additional independent observations", self.detail)
        self.assertIn("gold transcript", self.detail)

    def test_gate_requires_paired_quality_evidence_not_just_quieter_audio(self):
        for phrase in ("same provisional IndicConformer", "paired CER/WER",
                       "blinded pairs", "word/consonant preservation",
                       "speaker-characteristic changes", "resampling-only bypass control",
                       "delay compensation", "Predeclare the acceptance rule",
                       "failed or inconclusive gate blocks full-scale processing"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, self.gate)
        for phrase in ("same native gold", "scoreable metric denominators", "failures",
                       "explicit pass/fail/inconclusive", "no full run without pass"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, self.detail)

    def test_pending_checkpoint_and_implementation_are_not_reported_as_validated(self):
        row = next(line for line in self.spec.splitlines() if line.startswith("| Denoising stage |"))
        self.assertIn("pending", row)
        self.assertNotRegex(row, r"\b[0-9a-f]{40,64}\b")
        for phrase in ("public pre-PS DeepFilterNet checkpoint", "licence/release evidence",
                       "not implemented by the current source-extraction CLI"):
            self.assertIn(phrase, self.gate)
        self.assertIn("Software tests alone cannot claim the native quality gate passed", self.detail)
        self.assertIn("https://github.com/Rikorose/DeepFilterNet", self.spec)
        self.assertIn("**User-directed preprocessing change, 29 October 2026:**", self.spec)

    def test_denoised_hash_and_failure_handoffs_preserve_originals_and_controls(self):
        for phrase in ("original-parent hash", "denoised-input hash", "per-stage status",
                       "prescribed baseline and its original audio bypass this stage entirely"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, self.spec)
        for phrase in ("denoised_manifest.csv", "actual denoised derivative",
                       "original hash next to a denoised file", "no raw-audio fallback",
                       "baseline control always retains its original audio"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, self.plan)
        self.assertIn("Development reservations propagate through denoised descendants", self.gate)

    def test_partial_denoising_task_does_not_create_an_asr_task_cycle(self):
        p1_03 = self.spec.split("### P1-03", 1)[1].split("### P1-04", 1)[0]
        dependencies = next(line for line in p1_03.splitlines() if "**Dependencies:**" in line)
        self.assertNotIn("P1-05", dependencies)
        self.assertIn("provisional P1-03 ASR pilot", self.gate)
        self.assertIn("does not depend on completion of the whole P1-05", self.gate)
        self.assertIn("remaining ASR-dependent P1-05 checks follow", self.gate)
        self.assertIn("100-clip paired calibration gate", self.spec)

    def test_language_filter_uses_validated_evidence_and_accepts_code_switching(self):
        self.assertIn("Reject Hindi/other-language speech and unresolved unknown-language cases", self.plan)
        self.assertIn("restricted transcript marker alone does not establish unknown language", self.plan)
        self.assertIn("permit Hindi/English words inside otherwise valid Maithili", self.plan)
        self.assertIn("forced `mai` ASR output or Devanagari text is not proof", self.plan)

    def test_agent_and_team_guides_match_the_processing_order_and_status(self):
        for relative in ("AGENTS.md", "README.md", "docs/Structure_and_Integration.md"):
            text = (ROOT / relative).read_text(encoding="utf-8")
            with self.subTest(path=relative):
                self.assertIn("DeepFilterNet", text)
                self.assertIn("100", text)
                self.assertIn("baseline", text)
        runbook = (ROOT / "docs/Part_1_Data_Preparation_SSH.md").read_text(encoding="utf-8")
        self.assertIn("they do not implement denoising", runbook)
        self.assertIn("#p1-plan-denoising", runbook)
        self.assertIn('<a id="p1-plan-denoising"></a>', self.plan)
        self.assertIn("DFN, VAD, ASR, LM, parsing or selection failures cannot silently fall back to original audio",
                      (ROOT / "docs/Structure_and_Integration.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
