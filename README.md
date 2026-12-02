# Rime Track 1 — IIT_9984

**Language:** Maithili · **Lead research part:** Part 3.

Start with [AGENTS.md](AGENTS.md) (its *State after the mid-term* section summarises the [submitted mid-term report](submission/midterm/9984_midterm/report.pdf)), the [execution and team task specification](docs/references/Track_1_Full_Execution_and_Team_Task_Spec.md) and [Discord clarifications](docs/references/discord_clarifications.md). The proposed Part 1 pipeline is original Vaani preservation → resample to 48 kHz → DeepFilterNet denoising (promoted only after the 100-clip calibration gate) → resample to 16 kHz → pyannote voice-activity detection on clean audio → IndicConformer encoder with RNNT decoder → KenLM rescoring → deterministic parsing (text cleanup: strip Vaani annotation tags, strip inline brackets, normalize whitespace and Unicode) → language-aware selection (Hindi/unknown-language rejection + keep/drop/repair). Downstream: Indic Parler TTS → Seed-VC voice conversion, with a learned mixed-language reader and a separate evaluator. The baseline branch always bypasses DFN/VAD and retains original audio.

## Repository map

| Location | Purpose |
|---|---|
| [docs/references/](docs/references/README.md) | Official PDFs, current execution spec, Discord clarification record and original screenshot |
| [baselines/week1/](baselines/week1/README.md) | Preserved submitted baseline and reproduction workspace; edit neither to develop the next system |
| `src/rime/` | Part 1 source-preparation utilities; other component packages remain scaffolds |
| `configs/` | Pinned Part 1 source/dev preparation configuration; future component folders |
| `scripts/` | Offline Part 1 preparation CLI and SSH evidence-transfer helpers; future entry-point folders |
| `environments/` | Source-preparation environment notes; future component-specific locks |
| `tests/` | Repository/reference checks and Part 1 extraction, resume, review-pack and CLI tests |
| `data/` | Empty raw/interim/processed/manifest locations; runtime contents excluded from Git |
| `runs/`, `checkpoints/` | Empty runtime output locations; contents excluded from Git |
| `evaluation/` | Empty development/internal-test/released-input/locked-output locations |
| `contributed/` | Our Part 1–4 contributed test sets (inputs and answers), frozen as the accepted 30 Nov 2026 set (`submission/endterm/9984_test_set/`); answers are never inference features |
| [submission/](submission/README.md) | `midterm/`: the frozen record of the submitted mid-term package and its report/results sources; `endterm/`: the next submission |
| [archived/](archived/README.md) | Historical plans, audits and packaging tools; not the current implementation |
| [docs/maintenance/](docs/maintenance/Repository_Cleanup_Report.md) | Cleanup report, original file inventory, move/deletion records and verification |

## Current implementation status

The first active implementation is **P1-01 source preparation and P1-02 blank review-pack export**: offline cached-Parquet checks, full original-audio extraction, durable resume and a reproducible 200-item development selection. Use the [SSH runbook](docs/Part_1_Data_Preparation_SSH.md). Native labels, DeepFilterNet denoising, its paired calibration gate, ASR inference, improved-data quality policy and the new training pipeline remain unimplemented. Other components remain scaffolds. Allocate a task ID and preserve downstream contracts before extending them.

**Next handoff:** [correct the unknown-speaker dev selection on SSH](docs/Part_1_Dev_Reselection_SSH.md). The separate v2 selector handles `NA` placeholders without changing extraction code or re-extracting audio. Preserve v1; inspect the new 100/100 coverage, use its versioned union exclusions and send only calibration clips for native review.

The [complete Part 1 improved-dataset implementation plan](docs/Part_1_Improved_Dataset_Implementation_Plan.md) maps the remaining work to reference tasks, files, owners, tests and acceptance gates through final corpus freeze and matched voice validation.

Before full-pool processing, compare original/denoised versions of the same 100 calibration clips for native word/speaker preservation and fixed-ASR accuracy. Keep the other 100 audit clips sealed. Pin the eligible denoiser and processing settings only after this check passes; the frozen baseline retains original audio throughout.

Run the repository checks with `python -B -m unittest discover -s tests/unit -p 'test_*.py'`. Follow [AGENTS.md](AGENTS.md) for mandatory testing, pipeline compatibility and baseline protection.

Run the Part 1 command-line handoff tests with `python -B -m unittest discover -s tests/integration -p 'test_part1_preparation_cli.py'`. Real Parquet tests require PyArrow; a skip is not a verified extraction path.

The working legacy Week-1 scripts are preserved under `baselines/week1/reproduction/notebooks/`. Their local reproduction root is **`baselines/week1/reproduction/`**, containing both `notebooks/` and `artifacts/`. Commands in their historical guides are relative to that reproduction root. See the [baseline guide](baselines/week1/README.md) before running them.

The curated frozen evidence under that baseline `artifacts/` directory is intentionally versioned so a clone can verify its snapshot. New runtime data remains ignored and belongs outside `baselines/`. This preserved local subset does not include the missing full remote manifest or trained model.

The user permits new SSH originals to be transferred byte-for-byte into a fresh folder under `baselines/week1/recovered_from_ssh/`, without editing any existing baseline file. Use the [small-evidence transfer guide](docs/Fetch_Small_SSH_Evidence.md). Local import reports remain outside the baseline tree.

**Recovery status:** the 29 October small transfer recovered and verified 146 files, including the complete 10,031-pair manifest, reviews, training receipts and per-item scores. See [Recovered baseline evidence status](docs/Recovered_Baseline_Evidence_Status.md). Trained model weights and the complete retained audio pool still require separate backup.

Do not rebuild the submitted baseline to begin Part 1 improvements. Start new runs, manifests and configurations in the active workspace and keep the prescribed baseline manifest unchanged.

## SSH backup before adopting the new layout

The SSH machine still has the old root layout until you migrate it manually. Its files have not been moved by this local cleanup. Back up the exact remote baseline before a Git pull or path migration. The [SSH backup guide](docs/SSH_Baseline_Backup.md) lists what is irreplaceable, what already exists locally and what can be downloaded again.

See [Structure and integration](docs/Structure_and_Integration.md) for ownership and handoff conventions. We will implement each component step by step.
