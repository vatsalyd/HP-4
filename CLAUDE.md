# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

**Rime Track 1 — IIT_9984.** Part 1 language: Maithili. Lead research: Part 3. The planned system is a 4-part pipeline:

1. **Part 1 (`src/rime/part1_data`)** — Vaani source preservation → 48 kHz resample → DeepFilterNet (gated by a 100-clip paired check; baseline branch bypasses) → 16 kHz resample → pyannote VAD on clean audio → IndicConformer encoder with RNNT decoder → KenLM rescoring → deterministic parsing (text cleanup only: strip Vaani annotation tags such as `[UNK]`/`[NOISE]`/`[MUSIC]`/`[LAUGHTER]`, strip inline brackets, normalize whitespace and Unicode NFC, canonicalize punctuation and digits) → language-aware selection (Hindi/unknown-language rejection + keep/drop/repair). DFN/VAD/ASR/LM/parsing/selection failures must not silently fall back to original audio; dev reservations propagate through parent `source_id` + `source_sha256` ancestry so neither DFN derivatives nor their VAD children can leak into training. Currently only source preparation (P1-01) and blank review-pack export + v2 unknown-speaker dev reselection (P1-02) are implemented; everything else is an empty scaffold.
2. **Part 2 (`src/rime/part2_voice`)** — Indic Parler TTS → Seed-VC voice conversion; frozen pre-P3 voice checkpoint.
3. **Part 3 (`src/rime/part3_reader`)** — learned mixed-language reader (lead research part).
4. **Part 4 (`src/rime/part4_evaluator`)** — separate evaluator.

The pipeline runs behind `src/rime/pipeline/` and shares utilities from `src/rime/common/`.

## Mandatory reading before changing code

1. [AGENTS.md](AGENTS.md) — baseline-protection, test, and pipeline rules. Follow it strictly.
2. [docs/references/Track_1_Full_Execution_and_Team_Task_Spec.md](docs/references/Track_1_Full_Execution_and_Team_Task_Spec.md) — official architecture, task IDs, interfaces, acceptance gates. **Do not change the architecture** or swap models/routes without an explicit user instruction.
3. [docs/references/discord_clarifications.md](docs/references/discord_clarifications.md) — organiser clarifications; only update from user-supplied messages.
4. [docs/Structure_and_Integration.md](docs/Structure_and_Integration.md) — component ownership and new-work placement.
5. [docs/Part_1_Improved_Dataset_Implementation_Plan.md](docs/Part_1_Improved_Dataset_Implementation_Plan.md) — maps remaining Part 1 work to tasks, files, owners, tests, gates.

Before coding: identify the task ID, inputs, output artifacts, dependencies, downstream consumer, and completion gate. Do not fill empty scaffolds speculatively — they are intentional.

## Hard rules enforced in this repo

- **`baselines/` is read-only.** Never edit, move, delete, overwrite, reformat or regenerate any file there (code, notebooks, tests, manifests, CSVs, reviews, audio, submission ZIPs, hashes). Keep the `baselines/** -text` gitattribute intact. The only writes permitted are byte-exact SSH-recovered originals into a fresh, uniquely named `baselines/week1/recovered_from_ssh/<new_dir>/`. Put local SSH-import reports under `evaluation/dev/ssh_import_reports/`, never inside `baselines/`.
- **Never run a baseline command that writes into `baselines/`** (no training, installing, or scoring there). Run experiments in `runs/`, `data/`, or new active locations.
- **Preserve pipeline contracts**: stable IDs, manifest columns, language codes, audio rates, hashes, and the P1 matched data-only control vs pre-P3 voice checkpoint distinction. Add a tested adapter instead of silently changing a consumer's input. Never join shuffled review rows by position.
- **Distinguish missing work, processing failure, and deliberate rejection.** Denoising failures cannot silently fall back to original audio.
- **Keep `inputs/` vs `answers/` split intact under `contributed/part_*/`.** Final scoring answers and hidden source metadata are not inference features.
- **Do not train/tune on contributed held-out material.** Do not touch `contributed/part_*/answers/`.
- The prescribed baseline branch always bypasses denoising and retains original audio.
- Do not start SSH sessions, GPU training, downloads, installs or external submissions without user authorization. The user runs SSH steps manually.

## Tests

Every new behavior, component, script, config contract or bug fix must include meaningful tests (happy path, failure, handoff; ID/hash/provenance/coverage for data work; load+inference+save/reload for model changes in scope). Do not weaken assertions, drop difficult items, or regenerate frozen expected hashes to hide a failure. Do not edit frozen baseline tests.

Unit checks (repository safety, contracts, Part 1 extraction, resume, review-pack, dev reselect):

```bash
python -B -m unittest discover -s tests/unit -p 'test_*.py'
```

Part 1 CLI integration tests (needs PyArrow for real Parquet; a skip is not a verified extraction path):

```bash
python -B -m unittest discover -s tests/integration -p 'test_part1_preparation_cli.py'
```

Single test file / case:

```bash
python -B -m unittest tests.unit.test_part1_preparation
python -B -m unittest tests.unit.test_part1_preparation.ClassName.test_method
```

Preserved legacy regression suite is read-only; if running it, prevent subprocesses from writing bytecode into the protected folder:

```bash
# bash
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s baselines/week1/reproduction/notebooks -p 'test_*.py'
```

```powershell
# PowerShell
$env:PYTHONDONTWRITEBYTECODE = '1'; python -B -m unittest discover -s baselines/week1/reproduction/notebooks -p 'test_*.py'
```

Never run legacy setup/build/training/scoring commands that would write into `baselines/`.

## Part 1 CLIs

SSH-side offline entry points (no model downloads). Follow [docs/Part_1_Data_Preparation_SSH.md](docs/Part_1_Data_Preparation_SSH.md) and [docs/Part_1_Dev_Reselection_SSH.md](docs/Part_1_Dev_Reselection_SSH.md).

```bash
# Source preparation (preflight | extract | select-dev)
python -B scripts/data/prepare_part1.py preflight   --shards-dir <HF_SNAPSHOT>
python -B scripts/data/prepare_part1.py extract     --shards-dir <HF_SNAPSHOT>
python -B scripts/data/prepare_part1.py select-dev  --baseline-manifest <FROZEN_MANIFEST>

# v2 unknown-speaker dev reselection (preserves v1; writes fresh pack + versioned union exclusions)
python -B scripts/data/reselect_dev.py --previous-dev <v1_dir> --baseline-manifest <FROZEN_MANIFEST>
```

Default config: `configs/part1_data/source_and_dev.json`. Default run dir: `runs/part1_data/source_v1`.

The v2 selector handles `NA` placeholders without re-extracting audio. Future training exporters must read the new ledger named and hashed in v2 `selection.json`; the old `dev_reserved.csv` alone is insufficient.

## Repository layout (big picture)

- `src/rime/{common,part1_data,part1_tts,part2_voice,part3_reader,part4_evaluator,pipeline}/` — component packages; most still only have `__init__.py`.
- `configs/<component>/` — pinned JSON configs (only `part1_data/source_and_dev.json` is live).
- `scripts/{data,training,inference,evaluation,release}/` — thin CLI entry points; `data/` is live.
- `environments/<component>/` — component-specific dependency notes/locks (kept separate because components need incompatible stacks).
- `tests/{unit,integration,fixtures}/` — repository/reference contracts plus Part 1 preparation/CLI tests.
- `data/{raw,interim,processed,manifests}/`, `runs/`, `checkpoints/`, `evaluation/`, `contributed/` — runtime output locations; contents gitignored, `.gitkeep` markers tracked.
- `baselines/week1/` — frozen submission + reproduction snapshot; read-only. `recovered_from_ssh/` is the only writable path and only for byte-exact new transfers.
- `docs/references/` — official PDFs, execution spec, Discord clarifications record.
- `docs/` — SSH runbooks, implementation plans, recovery status, structure/integration doc.
- `archived/` — historical plans/audits/packaging; not current implementation and not to be deleted to make active docs read cleaner.

## Commits

- Inspect staged changes for protected baseline changes, secrets, unintended files and missing tests before committing.
- Report finished work with: files changed, task covered, tests run with results, integration impact, remaining limitations. Never claim a push, model run or evaluation succeeded without checking its result.
