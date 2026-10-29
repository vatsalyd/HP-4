# Fetch and arrange small SSH evidence

**Scope:** FND-02, evidence recovery only. No training, installs or model loading. The user permits byte-identical SSH transfers into a new recovery folder under `baselines/`; existing baseline files remain immutable.

The new `scripts/release/transfer_week1_metadata.py` collects only small text-based originals: manifests, human review CSVs, score tables, ASR hypotheses, protocols, run/config/hash receipts and notebook source. It records current package versions and Git/vendor revision/status. It excludes audio, weights, virtual environments, vendor source trees and encoded-data caches. It does not claim to back up the trained model or unrecorded vendor patches.

The selected payload is limited to **32 MiB uncompressed**, with files over **16 MiB** explicitly listed as skipped. Actual ZIP size is printed after collection. Never treat a skipped/missing manifest as recovered. Originals and their hashes are preserved; CSV/config paths still describe the source server.

## Run in Windows PowerShell

This uses the original SSH runtime root `/home/iitm150/HP-4`. It can read original `artifacts/` and `notebooks/`, or their migrated reproduction locations when the original directories are absent. Do not run `git pull` just to obtain the helper; upload this local file directly.

```powershell
Set-Location 'D:\projects\HP-4'
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\release\fetch_week1_metadata.ps1
```

This launches a single script with failure checks, so a failed upload or collection cannot continue into download/import or print a false success line. Execution-policy bypass applies only to this process; it does not change machine policy. The script uploads the fixed helper directly, collects on SSH, downloads to `evaluation/dev/incoming/`, verifies the archive and transfers its exact members into a unique recovery folder. It does not require a Git pull.

If the original virtual-environment executable is missing, use an available Python 3.10/3.11 executable on SSH for the collection command. The helper needs only the standard library. Run it from the original training environment where available so the package inventory describes that environment.

## Automatic arrangement after download

```text
baselines/week1/recovered_from_ssh/week1_small_<timestamp>_<unique_id>/
  Part_1/
    data/                     complete original manifest and source/score receipts
    precision_review/         original selections and human review CSVs
    training/                 training configuration, population and hash receipts
      model_config/           small configs; no weights/tokenizer vocabulary
    voice_evaluation/         original five-sentence evaluation metadata
    dev_sentences.csv
  Part_2/                     input/protocol/review/per-item-score metadata
  Part_4/                     predictions, protocols, references metadata and labels
  Source/
    notebooks/                original small server source files
    runtime.json              package versions and Git/vendor revision/status
  inventory.json              source paths, sizes, hashes, missing/skipped records
```

The local verification report is written **outside baselines** at `evaluation/dev/ssh_import_reports/<transfer_name>.json`. No locally generated README/report is inserted among the transferred originals.

Import validates archive paths, size limits, duplicate/case-colliding names, inventory membership and every file hash before creating the destination. Existing destinations and reports are never overwritten. Known hashes are reported as `matches`, `missing` or `DIFFERS`. A difference is evidence to investigate, not permission to replace a frozen baseline.

Send the final `Evidence ready` path and any missing/skipped/hash-difference output to the agent. The files are already arranged; the agent can inspect the originals without editing them. Recovery folders and runtime reports remain ignored by Git pending review.

## Previous failure and fix

The first helper evaluated `Path(__file__).resolve().parents[2]` while constructing even the `collect` parser. Under `/tmp/<helper>.py` that ancestor does not exist, so collection failed before writing an archive. The parser now makes no assumption about the helper's location. Import defaults to the current working directory, or accepts explicit `--repo`; the wrapper always passes it explicitly.

An `Evidence ready` line printed separately at the interactive prompt after earlier failures was not proof of a successful download. The wrapper prints it only after verified import.

**Still needed separately:** final trained TTS weights and retained audio if a complete backup is wanted. See [SSH_Baseline_Backup.md](SSH_Baseline_Backup.md).
