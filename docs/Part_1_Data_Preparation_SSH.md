# Part 1: original audio and 200 development clips on SSH

**Tasks:** P1-01, the review-pack portion of P1-02, and the minimum FND-04/05 contracts needed for these handoffs. See [execution spec](references/Track_1_Full_Execution_and_Team_Task_Spec.md#p1-single-system).

This stage extracts the complete permitted source pool and prepares blank native-review sheets. It does not run ASR, choose quality thresholds, create human labels, build the final improved training dataset or train a model. The following commands are for the user to run manually on SSH. Nothing needs to be installed on Windows.

**Updated next stage:** DeepFilterNet is planned before transcription, subject to a paired original/denoised check on the 100 calibration clips. Keep the other 100 audit clips sealed during tuning. The current commands still preserve/extract original audio only; they do not implement denoising. See the [complete improved-dataset plan](Part_1_Improved_Dataset_Implementation_Plan.md#p1-plan-denoising).

**Development-selection fix, 1 November 2026:** the legacy `prepare_part1.py select-dev` treats literal `NA` as a known speaker. Preserve its code and existing v1 pack for extraction identity/history, but use the separate [v2 reselection guide](Part_1_Dev_Reselection_SSH.md) for new selection. If source extraction is already complete, go straight to that guide; do not repeat extraction.

## 1. Transfer the new code from Windows

The working files need to reach SSH first; creating them locally does not publish them to GitHub. This small code-only archive avoids pulling the repository restructure into the existing baseline workspace. It does not contain recordings, models, credentials or baseline files. If you instead transfer these files through Git, start at step 2 once the same code is on the server.

Run this whole block in Windows PowerShell:

```powershell
& {
    $ErrorActionPreference = 'Stop'
    Set-Location 'D:\projects\HP-4'
    New-Item -ItemType Directory -Force '.\evaluation\dev' | Out-Null
    $RimeCode = '.\evaluation\dev\part1_preparation_code.tar.gz'
    $RimeFiles = @(
        'src/rime/__init__.py',
        'src/rime/common/__init__.py',
        'src/rime/common/artifacts.py',
        'src/rime/part1_data/__init__.py',
        'src/rime/part1_data/preparation.py',
        'src/rime/part1_data/dev_reselect.py',
        'scripts/data/prepare_part1.py',
        'scripts/data/reselect_dev.py',
        'configs/part1_data/source_and_dev.json',
        'environments/data/README.md',
        'tests/fixtures/part1_fixture.py',
        'tests/unit/test_part1_preparation.py',
        'tests/unit/test_dev_reselect.py',
        'tests/integration/test_part1_preparation_cli.py',
        'tests/integration/test_dev_reselect_cli.py',
        'docs/Part_1_Data_Preparation_SSH.md',
        'docs/Part_1_Dev_Reselection_SSH.md',
        'docs/Part_1_Improved_Dataset_Implementation_Plan.md'
    )
    tar -czf $RimeCode @RimeFiles
    if ($LASTEXITCODE -ne 0) { throw 'Code archive failed; stop here.' }
    scp $RimeCode 'iitm150@100.67.227.31:/tmp/rime_part1_preparation_code.tar.gz'
    if ($LASTEXITCODE -ne 0) { throw 'Code upload failed; stop here.' }
}
```

On SSH, inspect and unpack this archive made from our own files:

```bash
cd /home/iitm150/HP-4
tar -tzf /tmp/rime_part1_preparation_code.tar.gz
tar -xzf /tmp/rime_part1_preparation_code.tar.gz -C /home/iitm150/HP-4
```

The extraction only adds/replaces the listed active code/config/documentation files. It does not move the old `notebooks/`, `artifacts/` or any frozen baseline files. Do not change preparation code/config after the run starts: the component hashes are part of its resume identity.

## 2. Check the existing SSH environment and run software tests

Use the existing baseline Python environment as an executable, without changing its packages. This stage only needs Python 3.10+ and PyArrow. It does not import PyTorch, Transformers, Hugging Face clients, SoundFile or any model. See [environment notes](../environments/data/README.md).

Run this whole block on SSH; the child Bash stops on an error:

```bash
bash <<'RIME_CHECK'
set -euo pipefail
cd /home/iitm150/HP-4
RIME_PYTHON=/home/iitm150/HP-4/notebooks/.venv/bin/python
test -x "$RIME_PYTHON"
"$RIME_PYTHON" -B -c 'import sys, pyarrow; print(sys.version); print("PyArrow:", pyarrow.__version__)'
free -h
df -h .
PYTHONDONTWRITEBYTECODE=1 "$RIME_PYTHON" -B -m unittest discover -s tests/unit -p 'test_part1_preparation.py'
PYTHONDONTWRITEBYTECODE=1 "$RIME_PYTHON" -B -m unittest discover -s tests/integration -p 'test_part1_preparation_cli.py'
PYTHONDONTWRITEBYTECODE=1 "$RIME_PYTHON" -B -m unittest discover -s tests/unit -p 'test_dev_reselect.py'
PYTHONDONTWRITEBYTECODE=1 "$RIME_PYTHON" -B -m unittest discover -s tests/integration -p 'test_dev_reselect_cli.py'
RIME_CHECK
```

Require the Parquet tests to run, not skip. Missing PyArrow or a missing old environment is a setup issue: stop and inspect it rather than upgrading the shared training environment. Test fixtures are generated non-speech PCM files in temporary directories, not permitted research training data or real evaluation results.

## 3. Verify all cached shards, then extract one shard first

The required cached directory is:

```text
/home/iitm150/HP-4/.cache/huggingface/hub/datasets--ARTPARK-IISc--Vaani/snapshots/9e6ed4f94f7060e633cbc500480623ae7521522c/audio/Maithili/
```

`preflight` is offline. It checks all filenames, reads Parquet metadata, requires the configured 259,081 rows, hashes all 146 shard files and records source/config/code/environment identity. This full hash pass takes disk I/O; there is no download or token prompt. It records the pinned cache location and local hashes, without making a new remote authenticity check.

```bash
bash <<'RIME_PILOT'
set -euo pipefail
cd /home/iitm150/HP-4
RIME_PYTHON=/home/iitm150/HP-4/notebooks/.venv/bin/python
RIME_SHARDS="$PWD/.cache/huggingface/hub/datasets--ARTPARK-IISc--Vaani/snapshots/9e6ed4f94f7060e633cbc500480623ae7521522c/audio/Maithili"
"$RIME_PYTHON" -B scripts/data/prepare_part1.py preflight --shards-dir "$RIME_SHARDS"
"$RIME_PYTHON" -B scripts/data/prepare_part1.py extract --shards-dir "$RIME_SHARDS" --max-shards 1
du -sh data/raw/vaani_maithili_v1
cat runs/part1_data/source_v1/extraction_status.json
RIME_PILOT
```

Review `preflight.json`, free space and the actual first-shard size/timing before continuing. Its uncompressed audio-column estimate excludes filesystem/ledger overhead and is not a storage guarantee. Check free inodes with `df -i .` too: this produces roughly 259,081 individual audio files. The cached Parquet files remain in place, so budget for both copies.

The diagnostic limit intentionally reports `incomplete` and publishes no complete CSV manifests. It does not reduce the full source population. The same job resumes in the next step.

## 4. Extract the full pool

Use an existing `tmux`/`screen` session if available. This is a CPU/disk job, with no GPU use. Run:

```bash
bash <<'RIME_EXTRACT'
set -euo pipefail
cd /home/iitm150/HP-4
RIME_PYTHON=/home/iitm150/HP-4/notebooks/.venv/bin/python
RIME_SHARDS="$PWD/.cache/huggingface/hub/datasets--ARTPARK-IISc--Vaani/snapshots/9e6ed4f94f7060e633cbc500480623ae7521522c/audio/Maithili"
"$RIME_PYTHON" -B scripts/data/prepare_part1.py extract --shards-dir "$RIME_SHARDS"
cat data/manifests/part1_maithili_v1/source_summary.json
RIME_EXTRACT
```

Each row has a stable ID based on source shard/row. Raw bytes are written unchanged with SHA-256; original transcripts, including empty values and restricted markers, are retained in the inventory. Different source rows sharing the same audio remain distinct in the raw inventory. Later training-manifest construction must deduplicate them.

PCM WAV validation checks frame counts and basic metadata; it is not a clean-audio, language or transcript correctness test. Unsupported/corrupt bytes are still preserved, flagged and listed in `source_failures.csv`. Missing embedded audio bytes are accounted for as extraction failures. Unsupported encodings need inspection; the code does not transcode or silently discard them. A complete inventory with source failures exits with code **2** and prints the relevant report. Inspect it before proceeding.

To resume an interruption, rerun the same extraction command. It verifies source hashes and existing audio, reuses compatible completed work and restores missing outputs from original bytes. It refuses to overwrite conflicting audio or combine different code/config/environment identities. Attempt timings and interruptions remain in SQLite and `attempts.json`. Never delete the cache or progress database to address a transient interruption.

## 5. Select and export the 200 development clips

After extraction and any failure inspection, use the corrected selector. **This block is for a first-ever selection only.** If a v1 pack already exists, use the [reselection guide](Part_1_Dev_Reselection_SSH.md) so its metadata and prior exposure are included:

```bash
bash <<'RIME_DEV'
set -euo pipefail
cd /home/iitm150/HP-4
RIME_PYTHON=/home/iitm150/HP-4/notebooks/.venv/bin/python
"$RIME_PYTHON" -B scripts/data/reselect_dev.py --no-previous-dev \
  --baseline-manifest artifacts/part1_maithili_full/baseline_pipeline_manifest.csv
cat evaluation/dev/part1_maithili_200_v2/selection.json
RIME_DEV
```

The baseline argument is read-only and checked against our frozen manifest hash. If its server location has changed, use its actual preserved path. Omitting the argument is supported but reports prior baseline exposure as **not checked**; do not interpret that as zero overlap.

Selection uses seed **20261029**, a deterministic speaker-group split and unique audio hashes. Planned allocation:

| Original transcript category | Calibration | Sealed audit | Total |
|---|---:|---:|---:|
| Empty | 75 | 75 | 150 |
| Nonempty without restricted markers | 20 | 20 | 40 |
| Restricted-marker transcript | 5 | 5 | 10 |
| **Total** | **100** | **100** | **200** |

This allocation is our diagnostic choice, not a PS quota or an unbiased sample of the pool. If a category is short in one speaker-isolated split, other eligible clips in that same split fill the remaining slots; target and actual counts are reported. If 100 unique clips cannot be obtained in either split, selection stops rather than shrinking the set or leaking speakers. Audio with conflicting known speaker metadata is excluded from development selection. Missing speaker IDs are disclosed; zero known overlap does not prove unknown speakers differ.

`selection.json` also reports actual speaker/shard coverage, available district counts and duration ranges. Duration, district and noise are not fixed quotas in this first selector; native review establishes noise/language labels, and missing district metadata stays unknown. Inspect coverage before starting ASR tuning rather than claiming the set is balanced on unmeasured attributes.

## 6. Native review and handoff

Each split contains `audio/`, `clips.csv`, independent blank `reviewer_A.csv`/`reviewer_B.csv` sheets and a blank `adjudication.csv`. Match by `source_id`, never row position. The sheets omit original transcripts and ASR guesses so they do not prime the reviewer.

Reviewers record their name/native-language qualification, then fill:

- `language`: `maithili`, `hindi`, `other` or `uncertain`. Otherwise valid Maithili can include Hindi/English words.
- `gold_transcript`: actual spoken words, native words in Devanagari and English words in Latin script. Do not translate into Hindi. Leave unclear portions explicitly uncertain in notes rather than inventing words.
- `audio_usable`: `yes`, `no` or `uncertain`; listen for understandable speech, severe noise/clipping and overlap.
- `overlapping_speakers` and `uncertain`: `yes` or `no`; describe issues in `notes`.

Keep independent judgments before adjudicating disagreements. Write the accepted-orthography guide alongside this work. Do not consult `selection_private.csv` while making independent transcripts. This script prepares blank sheets; it does not validate/score completed labels yet.

Use only calibration labels to choose ASR decoders and automatic selection thresholds. Keep audit labels restricted to the evaluator until the procedure is locked. These clips evaluate transcription/filtering, not unseen TTS voice generalization. They are distinct from the official 100 authored sentences and final seeded precision sample.

The legacy `dev_reserved.csv` stays unchanged. New selection writes `dev_reserved_part1_maithili_200_v2.csv`, reserving selected audio hashes, supplied previous selections and every identical-audio copy for exclusion from ASR fitting and the improved TTS training population; those training exporters must consume the new hash-bound ledger, including derivative ancestry. The mandated complete baseline control is an explicit exception: do not remove its pairs using the new reservation ledger. Report baseline overlap and use separate unseen sentences for voice generalization checks. The ASR inference job may still transcribe development audio for measurement. Speaker isolation is currently between calibration and audit; it does not claim no speaker overlap with all historical or future training. Any later ASR fitting needs its own training-speaker leakage checks. Frozen baseline data and prior training remain untouched.

## Outputs and next gate

```text
data/raw/vaani_maithili_v1/audio/shard_00000/...
data/manifests/part1_maithili_v1/
  source_inventory.csv       every original source row, raw text and provenance
  asr_job_manifest.csv       technically validated audio; ASR status not_processed
  source_failures.csv        missing/unsupported/corrupt source records
  source_summary.json       coverage, counts and manifest hashes
  dev_reserved.csv          historical v1 exclusions, if v1 exists; unchanged
  dev_reserved.summary.json historical v1 contract, if v1 exists; unchanged
  dev_reserved_part1_maithili_200_v2.csv new union exclusions, bound by selection.json
evaluation/dev/part1_maithili_200_v2/
  calibration/              100 audio files and blank independent review sheets
  audit/                    100 audio files and blank independent review sheets
  selection_private.csv     source metadata and original text; not a reviewer prompt
  selection.json            seed, target/actual strata, overlap and provenance
  dev_reserved_part1_maithili_200_v2.csv exact copy of the new training exclusion list
runs/part1_data/source_v1/
  run.json                  source/config/code/environment identity
  preflight.json            source hashes/counts and space estimate
  progress.sqlite3          durable ID-based progress; keep WAL/SHM with a live DB
  extraction_status.json    current completion status
  attempts.json             completed/interrupted attempt durations
```

Owner markers and OS lock files are administrative artifacts. Raw data, review contents and runtime receipts remain ignored by Git. Existing native sheets are never overwritten: rerunning `select-dev` on the published folder fails. Interrupted exports remain in hidden `.partial` staging directories; rerun selection if no final folder was published, and never review staging files.

**Next gate:** all source rows reconciled, 200 unique development clips exported, native labels/orthography completed, then the early P1-05/P1-03 paired DeepFilterNet and provisional-ASR comparison on the 100 calibration clips. Full-pool denoising/transcription starts only after that gate passes and both recipes are pinned; keep the 100 audit clips sealed during selection. No denoising benefit, full ASR ETA or improved precision result is claimed by this preparation stage.
