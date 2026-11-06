# Structure and integration

The implementation plan is [the execution spec](references/Track_1_Full_Execution_and_Team_Task_Spec.md). This document maps it to the new empty workspace. It defines locations rather than implementing interfaces.

For the detailed Part 1 build sequence, use the subordinate [improved-dataset implementation plan](Part_1_Improved_Dataset_Implementation_Plan.md); it preserves the execution spec's single-SSH contract and distinguishes implemented preparation from planned ASR/selection work.

## Ownership and empty scaffold

| Location | Owner roles / tasks | Future responsibility |
|---|---|---|
| `src/rime/common/` | OPS/EVAL; FND-03–05 | IDs, manifests, hashes, audio I/O, configuration, run/compute records |
| `src/rime/part1_data/` | DATA/LANG; P1-01–07 | Vaani source inventory, DeepFilterNet/100-calibration gate, pyannote VAD segmentation on clean 16 kHz audio, one resumable SSH IndicConformer-RNNT + KenLM job, deterministic parsing (text cleanup: strip annotation tags/brackets/noise markers, normalize whitespace and Unicode) followed by language-aware selection (Hindi/unknown-language rejection + keep/drop/repair), raw/derived provenance |
| `src/rime/part1_tts/` | TTS; P1-08–10 | Codec preparation, matched baseline/improved training, voice experiments |
| `src/rime/part2_voice/` | VOICE/TTS; P2-01–06 | Enrollment, multilingual TTS, VC and frozen pre-P3 voice |
| `src/rime/part3_reader/` | READER; P3-01–11 | Exact fixed baseline, learned reader, semantic checks and optional streaming |
| `src/rime/part4_evaluator/` | EVAL; P4-01–08 | Criterion evaluators, minimal-pair output and validation |
| `src/rime/pipeline/` | OPS/all owners; INT-01 | Common request/output handoff and system variants |
| `configs/<component>/` | Component owner | Future model/data/training/inference configuration files |
| `environments/<component>/` | OPS/component owner | Future tested dependency locks; no untested pins were introduced |
| `scripts/{data,training,inference,evaluation,release}/` | Component owner/OPS | Future thin command entry points |
| `tests/{unit,integration,fixtures}/` | Component owner/EVAL | Future contract checks and integration fixtures |

Most component scaffolds still contain empty `__init__.py` and `.gitkeep` files. P1-01 source extraction and the P1-02 review-pack preparation now have an offline CLI, configuration and tests; follow the [SSH preparation runbook](Part_1_Data_Preparation_SSH.md). This implements raw inventory/extraction and development selection only; DeepFilterNet, its 100-clip calibration comparison, ASR, human labels, automatic quality selection and the new model pipeline remain unimplemented. Repository safety checks are in `tests/unit/test_repository_contracts.py`; component changes must add their own tests under [AGENTS.md](../AGENTS.md).

P1-02 also has a separate [unknown-speaker reselection handoff](Part_1_Dev_Reselection_SSH.md). It corrects `NA` grouping, writes a fresh v2 review pack and versioned union reservations, and preserves the original extraction identity and v1 outputs. Future training exporters must explicitly read the new ledger named and hashed in v2 `selection.json`; the old `dev_reserved.csv` alone is insufficient.

## Data and model boundaries

- `data/raw/`: original permitted inputs. Preserve source identity and hashes.
- `data/interim/`: ASR proposals, job outputs and automatic decisions.
- `data/processed/`: selected/derived data used for new experiments.
- `data/manifests/`: new versioned manifests; the original baseline manifest stays in the baseline reproduction workspace.
- `runs/`: run-specific configurations, logs, outputs, metrics and receipts.
- `checkpoints/`: new weights/adapters, never confused with public starting weights or frozen baseline weights.
- `evaluation/dev/` and `evaluation/internal_test/`: independent development and sealed internal tests.
- `evaluation/released_inputs/` and `evaluation/locked_outputs/`: final-window data and locked output locations.
- `contributed/part_1/` through `part_4/`: official authored/recorded test contributions, each with `inputs/` and `answers/`.

Data, answers, weights and runtime output contents are ignored by Git. The empty markers remain trackable. Git is not the sole storage for recordings, model checkpoints or original training receipts; use hash-verified backups.

## Integration rules to apply as implementation begins

1. Pick a task ID and agree input/output fields with the next component owner.
2. Use stable request/clip/pair IDs and model/config/data hashes; never join shuffled review rows by position.
3. Add implementation and its verified configuration in a new active location, keeping baseline snapshot files unchanged.
4. Save original input, intermediate output and final output identity; distinguish failed work from deliberate policy rejection.
5. Keep the P1 data-only matched control and pre-P3 voice checkpoint roles distinct.
6. Models may read declared inputs; final scoring answers and hidden source metadata are not inference features.
7. Add integration entry points only when they actually run. Document setup and a small real smoke check with the implementation.

The planned active-selection pipeline is 48 kHz resample → DeepFilterNet → 16 kHz resample → pyannote VAD on clean audio → IndicConformer encoder + RNNT decoder → KenLM rescoring → deterministic parsing (text cleanup only: strip annotation tags such as `[UNK]`/`[NOISE]`/`[MUSIC]`, strip inline brackets/parentheses used as annotation, normalize whitespace and Unicode NFC, canonicalize punctuation and digits) → language-aware selection (Hindi/unknown-language rejection + keep/drop/repair). DeepFilterNet is still promoted only after a paired check on the 100 calibration source clips; the other 100 audit clips remain sealed during selection. Preserve the original source inventory, add a derivative manifest, and bind ASR inputs and final improved training pairs to actual VAD-segment and denoised hashes plus original-parent hashes. DFN, VAD, ASR, LM, parsing or selection failures cannot silently fall back to original audio. The complete prescribed baseline branch always bypasses DFN and VAD. When DFN produces a derivative and VAD splits it into segments, the reservation ledger must propagate exclusions through parent `source_id` and parent `source_sha256` ancestry so reserved audio cannot leak into training via a DFN derivative or a VAD child.

## Remote-layout transition

This restructure changes local tracked paths; it does not move anything on SSH. Back up the remote `notebooks/` source, all baseline artifacts and trained weights before pulling structural changes. Existing runs may contain absolute paths and pinned source hashes. Preserve the old server layout until a separate, verified reproduction migration is complete; do not delete it simply because the new directories exist.
