# Rime Track 1 — IIT_9984

**Language:** Maithili · **Lead research part:** Part 3.

Start with [AGENTS.md](AGENTS.md), the [execution and team task specification](docs/references/Track_1_Full_Execution_and_Team_Task_Spec.md) and [Discord clarifications](docs/references/discord_clarifications.md). The proposed system is Vaani/IndicConformer data preparation → Indic Parler TTS → Seed-VC voice conversion, with a learned mixed-language reader and a separate evaluator.

## Repository map

| Location | Purpose |
|---|---|
| [docs/references/](docs/references/README.md) | Official PDFs, current execution spec, Discord clarification record and original screenshot |
| [baselines/week1/](baselines/week1/README.md) | Preserved submitted baseline and reproduction workspace; edit neither to develop the next system |
| `src/rime/` | Empty packages for the future shared utilities and four components |
| `configs/` | Empty per-component configuration folders |
| `scripts/` | Empty data/training/inference/evaluation/release entry-point folders |
| `environments/` | Empty folders for future component-specific dependency locks |
| `tests/` | Repository safety/reference tests and empty locations for future component tests |
| `data/` | Empty raw/interim/processed/manifest locations; runtime contents excluded from Git |
| `runs/`, `checkpoints/` | Empty runtime output locations; contents excluded from Git |
| `evaluation/` | Empty development/internal-test/released-input/locked-output locations |
| `contributed/` | Empty Part 1–4 input/answer locations; restricted answers are not for model inference |
| [archived/](archived/README.md) | Historical plans, audits and packaging tools; not the current implementation |
| [docs/maintenance/](docs/maintenance/Repository_Cleanup_Report.md) | Cleanup report, original file inventory, move/deletion records and verification |

## Current implementation status

The new component implementation, configuration, script and environment scaffold is intentionally empty. Repository safety tests now check frozen evidence, Git byte preservation and reference links; future component tests must accompany implementation. No new training pipeline, API, dependency set or runnable CLI has been implemented. Allocate a task ID from the execution spec before filling a component. Freeze its interface with its downstream consumer before integrating it.

Run the repository checks with `python -B -m unittest discover -s tests/unit -p 'test_*.py'`. Follow [AGENTS.md](AGENTS.md) for mandatory testing, pipeline compatibility and baseline protection.

The working legacy Week-1 scripts are preserved under `baselines/week1/reproduction/notebooks/`. Their local reproduction root is **`baselines/week1/reproduction/`**, containing both `notebooks/` and `artifacts/`. Commands in their historical guides are relative to that reproduction root. See the [baseline guide](baselines/week1/README.md) before running them.

The curated frozen evidence under that baseline `artifacts/` directory is intentionally versioned so a clone can verify its snapshot. New runtime data remains ignored and belongs outside `baselines/`. This preserved local subset does not include the missing full remote manifest or trained model.

Do not rebuild the submitted baseline to begin Part 1 improvements. Start new runs, manifests and configurations in the active workspace and keep the prescribed baseline manifest unchanged.

## SSH backup before adopting the new layout

The SSH machine still has the old root layout until you migrate it manually. Its files have not been moved by this local cleanup. Back up the exact remote baseline before a Git pull or path migration. The [SSH backup guide](docs/SSH_Baseline_Backup.md) lists what is irreplaceable, what already exists locally and what can be downloaded again.

See [Structure and integration](docs/Structure_and_Integration.md) for ownership and handoff conventions. We will implement each component step by step.
