# Frozen Week-1 baseline

This folder preserves the local files as they existed before the 29 October 2026 repository cleanup. Existing uncommitted changes were preserved. The cleanup did not edit baseline source, data, reviews, submitted Markdown/PDF or the original submission ZIP.

## Contents

| Path | Contents |
|---|---|
| [submission/Baselines.md](submission/Baselines.md) | Submitted baseline description |
| [submission/Baseline.pdf](submission/Baseline.pdf) | Submitted five-page PDF |
| [submission.zip](submission.zip) | Original submitted ZIP, byte-preserved |
| `submission/Part_1/` through `Part_4/` | Attached result/data summaries, reviews and available audio |
| `reproduction/notebooks/` | Original baseline CLI scripts, helpers, notebooks, setup, dependencies, tests and historical guides |
| `reproduction/artifacts/` | Local review bundles and evidence available before cleanup; not the complete remote training workspace |
| [Local_Snapshot_SHA256.json](Local_Snapshot_SHA256.json) | Checksums and old/new locations of every preserved baseline file |

## Run legacy commands from their reproduction root

On a Linux machine with the restructured repository:

```bash
cd /path/to/HP-4/baselines/week1/reproduction
```

From there, historical `notebooks/...` and `artifacts/...` paths resolve within this isolated workspace. Recreate the appropriate pinned environment using the preserved instructions if needed; copying an existing virtual environment to a new absolute path is not a reliable migration. Restore remote artifacts before attempting to score/reproduce the existing runs. No environment or model was installed during cleanup.

Do not run the preserved baseline-building or training command merely to view existing submitted scores. Build a new active experiment outside this folder for improvements. If reproducibility requires a later compatibility fix, preserve this snapshot and make a separately versioned copy with an explicit comparison.

## Reproducibility limits still open

The exact server code may differ from the local working snapshot. Match it against original run hash receipts before claiming exact reproduction. The complete 10,031-pair manifest, trained TTS weights, some original per-item metric files and server receipts have not yet been recovered locally. Relocating folders cannot recreate missing artifacts. See [SSH Baseline Backup](../../docs/SSH_Baseline_Backup.md) and the [cleanup verification](../../docs/maintenance/Baseline_Preservation_Verification.json).

The old evidence collector is preserved unchanged. Its Linux default `--repo` and output restrictions assume the original SSH layout. Use it against that original layout or explicitly pass the correct reproduction root on a migrated server. Keep original server evidence in staging before updating any submission copy.

## Existing offline checks

These check the preserved code without downloading models or training:

```bash
cd /path/to/HP-4/baselines/week1/reproduction
python -m unittest discover -s notebooks -p 'test_*.py'
```

Passing them checks code contracts; it does not verify GPU fit, missing weights, ASR hypotheses or the scientific results by itself.
