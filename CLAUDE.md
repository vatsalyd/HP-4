# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

**Rime Track 1 — IIT_9984.** Part 1 language: Maithili. Lead research: Part 3. `IIT_9984` is an internal label; anything submitted uses the team code **`9984`** only and must never reveal the institute.

The mid-term was **submitted on 12 November 2026**. The report, [submission/midterm/9984_midterm/report.pdf](submission/midterm/9984_midterm/report.pdf), is the source of truth for what was built and measured. [AGENTS.md § State after the mid-term](AGENTS.md#state-after-the-mid-term) summarises it. Most of the reported work ran on the team server, and its code is **not yet in this repository**. Bring it in with tests before citing its numbers again.

The 4-part system:

1. **Part 1 (`src/rime/part1_data`)**
   - **As built:** Vaani source preservation → resample → pyannote VAD → IndicConformer encoder with RNN-T decoder → deterministic text cleanup (strip Vaani annotation tags such as `[UNK]`/`[NOISE]`/`[MUSIC]`/`[LAUGHTER]` and inline brackets, normalise whitespace and Unicode NFC, canonicalise punctuation and digits) → gates (RESPIN Maithili-minus-Hindi ΔL ≥ 0.4, 2.5–15 s, 6–20 chars/s, clipping ≤ 0.1%) → second recogniser (Maithili w2v-BERT 2.0) → tiers (H+, H, A, B).
   - **Result:** the Balanced manifest, 27,571 pairs and 44.26 h. Precision is 0.50 against the baseline's 0.28.
   - **Rejected on measurement:** DeepFilterNet (it deleted real speech), which the spec gated on the 100-clip paired check, and a Vaani-trained KenLM filter (it leaked and favoured Hindi). Do not reintroduce either without a new controlled measurement and user approval.
   - **Next:** a signal-to-noise gate.
   - **Rules that stay:** failures never fall back silently to original audio, and dev reservations propagate through parent `source_id` + `source_sha256` ancestry.
   - **In this repo:** source preparation (P1-01) and the blank review pack plus v2 unknown-speaker dev reselection (P1-02).
2. **Part 2 (`src/rime/part2_voice`)**
   - **Baseline:** public Indic Parler-TTS → Seed-VC V2.
   - **Current:** Parler fine-tuned on the Balanced manifest → Seed-VC. It is **worse** than the baseline, because Maithili-only adaptation makes the model forget Hindi, Tamil and English.
   - **Planned:** **OmniVoice alone, without Seed-VC**, fine-tuned only with a Hindi/Tamil/English rehearsal mix.
   - **Dev set:** the 160-item `part2_dev_open_v1`. Its builders are in this repo (`dev_set*.py`, `configs/part2_voice/`).
   - **Rule that stays:** the frozen pre-P3 voice checkpoint.
3. **Part 3 (`src/rime/part3_reader`)** — the lead research part.
   - **Current:** a three-pass reader (rules → MixLID / ITRANS / IndicXlit). It is rated above the prescribed `sarvam-m` baseline, but it is **not yet learned**.
   - **Next:** fine-tune MixLID and IndicXlit on the synthetic labelled corpus (H3b).
4. **Part 4 (`src/rime/part4_evaluator`)**
   - **Evaluator:** public UTMOS22 + Whisper CER + WavLM.
   - **Result:** adapting the UTMOS head did not improve ranking (H4a not supported).
   - **Next:** a frozen CER normalisation ablation (H4b), then acoustic minimal-pair evidence (H4c).

The pipeline and the mid-term packager are in `src/rime/pipeline/`. Shared utilities are in `src/rime/common/`.

## Mandatory reading before changing code

1. [AGENTS.md](AGENTS.md) — baseline-protection, test, pipeline and submission rules, plus the post-mid-term state. Follow it strictly.
2. [The submitted mid-term report](submission/midterm/9984_midterm/report.pdf) — current systems, results, failure analysis, revised plan (Table 3) and our choices (Table 4).
3. [docs/references/Track_1_Full_Execution_and_Team_Task_Spec.md](docs/references/Track_1_Full_Execution_and_Team_Task_Spec.md) — official architecture, task IDs, interfaces, acceptance gates. **Do not change the architecture** or swap models/routes without an explicit user instruction.
4. [docs/references/discord_clarifications.md](docs/references/discord_clarifications.md) — organiser clarifications; only update from user-supplied messages.
5. [docs/Structure_and_Integration.md](docs/Structure_and_Integration.md) — component ownership and new-work placement.
6. [docs/Part_1_Improved_Dataset_Implementation_Plan.md](docs/Part_1_Improved_Dataset_Implementation_Plan.md) — maps Part 1 work to tasks, files, owners, tests, gates.

Before coding: identify the task ID, inputs, output artifacts, dependencies, downstream consumer, and completion gate. Do not fill empty scaffolds speculatively — they are intentional.

## Hard rules enforced in this repo

- **`baselines/` is read-only.** Never edit, move, delete, overwrite, reformat or regenerate any file there (code, notebooks, tests, manifests, CSVs, reviews, audio, submission ZIPs, hashes). Keep the `baselines/** -text` gitattribute intact. The only writes permitted are byte-exact SSH-recovered originals into a fresh, uniquely named `baselines/week1/recovered_from_ssh/<new_dir>/`. Put local SSH-import reports under `evaluation/dev/ssh_import_reports/`, never inside `baselines/`.
- **Never run a baseline command that writes into `baselines/`** (no training, installing, or scoring there). Run experiments in `runs/`, `data/`, or new active locations.
- **Preserve pipeline contracts**: stable IDs, manifest columns, language codes, audio rates, hashes, and the P1 matched data-only control vs pre-P3 voice checkpoint distinction. Add a tested adapter instead of silently changing a consumer's input. Never join shuffled review rows by position.
- **Distinguish missing work, processing failure, and deliberate rejection.** Denoising failures cannot silently fall back to original audio.
- **Keep `inputs/` vs `answers/` split intact under `contributed/part_*/`.** Final scoring answers and hidden source metadata are not inference features.
- **Do not train/tune on contributed held-out material.** The contributed test sets are frozen as `9984_test_set.zip` (30 Nov 2026 repair, accepted as the replacement for the mid-term set, [DC-37](docs/references/discord_clarifications.md#dc-37)). Do not edit them, and never modify files that reviewers changed. Report a failing check instead.
- **`submission/midterm/` is the frozen record of what was uploaded.** Never edit it or rebuild into it. Verify it by rebuilding to a scratch folder and diffing. New submission work goes in `submission/endterm/`. A submitted package holds only the files the guidelines name, with everything else in `extra_files/`.
- **Submission ZIPs are git-ignored** (`submission/**/*.zip`, over 100 MB). **Never write a submission password** into any file, commit, README or log.
- The prescribed baseline branch always bypasses denoising and retains original audio.
- Do not start SSH sessions, GPU training, downloads, installs or external submissions without user authorization. The user runs SSH steps manually.

## Tests

Every new behavior, component, script, config contract or bug fix must include meaningful tests (happy path, failure, handoff; ID/hash/provenance/coverage for data work; load+inference+save/reload for model changes in scope). Do not weaken assertions, drop difficult items, or regenerate frozen expected hashes to hide a failure. Do not edit frozen baseline tests.

Unit checks (repository safety, reference/link contracts, Part 1 extraction, resume, review-pack, dev reselect, Part 2 dev sets, contributed test sets, mid-term packager and results sheet):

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

## Mid-term packager

`scripts/release/build_midterm_package.py` stages and checks a package from `contributed/part_*` and `submission/midterm/source/` (report.tex, report.pdf, results.csv). It writes `<team>_midterm/` and `extra_files/`, and with `--zip <dir>` writes `<team>_Rime.zip`. With `--password-env VAR`, the ZIP is protected with the password held in that environment variable. The default `--out` is under `runs/`. To check the frozen record, see [submission/midterm/README.md](submission/midterm/README.md). The raw Part 4 delivery is not in Git: unzip the team's `part_4_test_set.zip` to a scratch folder and pass it with `--part4-source`.

The report is LaTeX compiled on Overleaf by the user; there is no TeX toolchain locally. Bump `\reportversion` on every edit, because the packager rejects a PDF compiled from an older version. The end-term report must use double-column conference format (mid-term guidelines §1.1).

## Repository layout (big picture)

- `src/rime/{common,part1_data,part1_tts,part2_voice,part3_reader,part4_evaluator,pipeline}/` — component packages. Live: `part1_data` (preparation, dev reselect), `part2_voice` (dev-set builders) and `pipeline/midterm_package.py`. `part3_reader` and `part4_evaluator` are still scaffolds here.
- `configs/<component>/` — pinned JSON configs (`part1_data/source_and_dev.json`, `part2_voice/dev_set_v1.json`, `part2_voice/dev_set_open_v1.json`).
- `scripts/{data,training,inference,evaluation,release}/` — thin CLI entry points; `data/` and `release/` are live.
- `environments/<component>/` — component-specific dependency notes/locks (kept separate because components need incompatible stacks).
- `tests/{unit,integration,fixtures}/` — repository/reference contracts, Part 1 preparation/CLI, Part 2 dev sets, contributed test sets, packager and results-sheet tests.
- `contributed/part_1…4/` — our contributed test sets (inputs and answers), frozen as the accepted 30 Nov 2026 set. Parts 1–3 are tracked in Git; the Part 4 delivery is not (size). The official packaged set is `submission/endterm/9984_test_set/` (Part 4 unchanged from `submission/midterm/9984_midterm/test_set/part4/`).
- `submission/` — `midterm/` (frozen submitted record + report/results sources) and `endterm/` (next submission).
- `data/{raw,interim,processed,manifests}/`, `runs/`, `checkpoints/`, `evaluation/` — runtime output locations; contents gitignored, `.gitkeep` markers tracked.
- `baselines/week1/` — frozen submission + reproduction snapshot; read-only. `recovered_from_ssh/` is the only writable path and only for byte-exact new transfers.
- `docs/references/` — official PDFs (PS, Q&A, mid-term guidelines), execution spec, mid-term checklist, Discord clarifications record.
- `docs/` — SSH runbooks, implementation plans, recovery status, structure/integration doc.
- `archived/` — historical plans/audits/drafts (including the earlier mid-term report drafts); not current implementation and not to be deleted to make active docs read cleaner.

## Commits

- Inspect staged changes for protected baseline changes, secrets, passwords, unintended files (no submission ZIPs) and missing tests before committing.
- Report finished work with: files changed, task covered, tests run with results, integration impact, remaining limitations. Never claim a push, model run or evaluation succeeded without checking its result.
