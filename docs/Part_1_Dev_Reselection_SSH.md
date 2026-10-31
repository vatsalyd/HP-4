# Part 1: correct unknown-speaker development selection

**Task:** P1-02 review-pack correction. **Owner:** DATA; native-review handoff to LANG/EVAL. **Inputs:** complete original source inventory, compatible extraction receipt and previous selection metadata. **Outputs:** a fresh v2 100/100 pack plus its versioned training exclusions. **Consumer:** native calibration review, then the paired DeepFilterNet/IndicConformer gate. No denoising or ASR is implemented by this command.

Use the [execution spec](references/Track_1_Full_Execution_and_Team_Task_Spec.md#s7), [improved-data plan](Part_1_Improved_Dataset_Implementation_Plan.md) and [original extraction runbook](Part_1_Data_Preparation_SSH.md). The existing extraction code, configuration, original audio, source receipts and v1 files must stay unchanged. This correction does not require re-extraction.

## What changed and what remains uncertain

The user reported that Vaani stores many missing speaker IDs as `NA`. The v1 selector recognizes only blank IDs as missing, so it grouped every `NA` clip as one known speaker. The reported 62% pool share and 0/80 split are SSH observations supplied by the user, not locally reproduced real-pool measurements.

The separate [reselection entry point](../scripts/data/reselect_dev.py) and [module](../src/rime/part1_data/dev_reselect.py) normalize this explicit list for grouping: blank, `na`, `n/a`, `nan`, `none`, `null`, `unknown`, `not available`, `not_available`, `<na>` and `-`, ignoring case and surrounding whitespace. This is our metadata policy, not an organiser rule. `0` remains a valid known ID. Known IDs retain case after whitespace trimming. Original `speaker_id` values are preserved; extra selection fields explain normalization.

Unknown clips are grouped by **audio SHA-256**. Known speakers and identical audio stay within one half. This does **not** establish that two different unknown clips came from different people; disclose that limitation. Both halves report their actual unknown-speaker counts/fractions. An exactly equal fraction is not promised; do not repeatedly try seeds until results look attractive.

The default `--prior-use unknown` conservatively prevents every clip in the supplied previous selections, and all their known speakers, from entering the new audit. It reads selection metadata, not sealed human labels. `--prior-use used` applies the same protection. Use `--prior-use unused` only if those selections were never used for review-driven decisions, training or tuning. If an audit has already informed decisions, it is spent; do not claim it remains sealed.

Training reservations always contain the union of v2 and every supplied previous selection, plus identical-audio copies. Derivative ancestry must also be excluded by future training exporters. **The prescribed complete baseline control is an exception:** never filter its required population. Future exporters must explicitly consume `dev_reserved_part1_maithili_200_v2.csv` and verify its hash from v2 `selection.json`; reading only the old `dev_reserved.csv` would miss newly reserved clips. No training exporter is implemented yet.

## 1. Transfer only the new selector and its checks

Run in **Windows PowerShell**. This copies new active files; it does not pull the repo restructure or overwrite extraction code. No SSH commands are run by the coding agent.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    Set-Location 'D:\projects\HP-4'
    $RimeFiles = @(
        'src/rime/part1_data/dev_reselect.py',
        'scripts/data/reselect_dev.py',
        'tests/unit/test_dev_reselect.py',
        'tests/integration/test_dev_reselect_cli.py',
        'docs/Part_1_Dev_Reselection_SSH.md',
        'docs/Part_1_Improved_Dataset_Implementation_Plan.md'
    )
    $RimeArchive = Join-Path $env:TEMP ('rime_dev_reselection_' + [guid]::NewGuid().ToString('N') + '.tar.gz')
    tar -czf $RimeArchive @RimeFiles
    if ($LASTEXITCODE -ne 0) { throw 'Archive failed; stop.' }
    scp $RimeArchive 'iitm150@100.67.227.31:/tmp/rime_dev_reselection.tar.gz'
    if ($LASTEXITCODE -ne 0) { throw 'Upload failed; stop.' }
}
```

On **SSH**, inspect the archive, then unpack the listed new files:

```bash
cd /home/iitm150/HP-4
tar -tzf /tmp/rime_dev_reselection.tar.gz
tar -xzf /tmp/rime_dev_reselection.tar.gz -C /home/iitm150/HP-4
```

If another team member already implemented a selector at these paths, preserve and compare it before unpacking. Do not overwrite independent work merely to match this guide.

## 2. Test, then create v2

Run this whole block on **SSH**. It stops on failure, uses the existing Python environment, performs no downloads and uses no GPU:

```bash
bash <<'RIME_RESELECT'
set -euo pipefail
cd /home/iitm150/HP-4
RIME_PYTHON=/home/iitm150/HP-4/notebooks/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
"$RIME_PYTHON" -B -m unittest discover -s tests/unit -p 'test_dev_reselect.py'
"$RIME_PYTHON" -B -m unittest discover -s tests/integration -p 'test_dev_reselect_cli.py'
"$RIME_PYTHON" -B scripts/data/reselect_dev.py \
  --prior-use unknown \
  --baseline-manifest artifacts/part1_maithili_full/baseline_pipeline_manifest.csv
cat evaluation/dev/part1_maithili_200_v2/selection.json
RIME_RESELECT
```

Require real Parquet tests to run, not skip. The command verifies the existing source receipt/code/runtime identity and inventory hash; an incompatibility is an error to investigate, not a reason to rewrite the receipt. The baseline argument is read-only and requires the frozen manifest hash. Use the actual preserved path if it moved. Omitting it reports baseline exposure as not checked.

Default prior selection is `evaluation/dev/part1_maithili_200_v1`. For additional earlier packs, repeat `--previous-dev <repository-relative-path>` and include **every** previous version, including v1. For a first-ever selection, `--no-previous-dev` explicitly declares no prior pack. Neither flag opens review answers. Keep `--prior-use unknown` unless exposure is established.

If v2 already exists, stop and inspect it: this command will not edit it. A necessary new selection needs a new `--output evaluation/dev/part1_maithili_200_v3` and the full `--previous-dev` history. Do not create new versions to improve measured model scores. A crash before the final pack is published may leave hidden `.partial` staging folders; never review them. Same-byte reuse of the versioned reservation ledger permits retry after an interrupted publication; a conflicting ledger is refused.

## 3. Verify the gate and start calibration review

Before reviewing, check v2 `selection.json`:

- `items = 200`, `calibration = 100`, `audit = 100`.
- `known_speakers_overlap = 0` and `audio_hashes_overlap = 0`.
- `pool_speaker_metadata` correctly counts `NA` as unknown; inspect both halves in `coverage_by_split`, including strata, durations and unknown fractions.
- `previous_selections`, `prior_exposure`, source/selection/code hashes and `frozen_baseline_overlap` are disclosed.
- `reservation_manifest` points to `data/manifests/part1_maithili_v1/dev_reserved_part1_maithili_200_v2.csv`; its `reservation_sha256` matches. A byte-identical copy accompanies the pack.

Outputs:

```text
evaluation/dev/part1_maithili_200_v2/
  calibration/                 100 original WAVs, clips.csv, blank A/B/adjudication sheets
  audit/                       100 original WAVs and blank sheets; restricted to audit owner
  selection_private.csv        raw metadata plus normalized grouping; not a reviewer prompt
  selection.json               coverage, provenance, prior-use policy and exclusions receipt
  dev_reserved_part1_maithili_200_v2.csv  byte-identical copy of the versioned exclusion list
data/manifests/part1_maithili_v1/
  dev_reserved_part1_maithili_200_v2.csv  union reservations; old dev_reserved.csv unchanged
```

Send **only `calibration/`** to the calibration reviewers. Preserve separate native A/B judgments and adjudicate later; join by `source_id`. Do not prime reviewers with `selection_private.csv`. Record actual words, language, usability, overlap and uncertainty, using the original runbook's fields. Keep audit labels/outputs sealed during tuning.

**Completion gate:** verified v2 source/audio hashes, 100/100 coverage, honest missing-speaker disclosure, prior exposure accounted for and versioned exclusions attached. The next coding task is P1-02 gold-label validation/adjudication. The next model task remains the paired 100-calibration DeepFilterNet/provisional-ASR gate after native gold exists. No full-pool denoising or ASR should begin yet.
