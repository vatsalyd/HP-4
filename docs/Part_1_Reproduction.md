# Part 1: the two final manifests and how they are built

The end-term guidelines (§1.2) ask for Part 1's complete, unchanged `pipeline_manifest.csv` and
`baseline_pipeline_manifest.csv`, plus one command that reproduces the part.

| Manifest | Pairs | Hours | SHA-256 (first 8) | Built by |
|---|---:|---:|---|---|
| `pipeline_manifest.csv` (our system, quality-gated) | 22,555 | 37.05 | `582b22a2` | Run 1 → Run 2 → selection → quality gate |
| `baseline_pipeline_manifest.csv` (PS seven-step baseline) | 10,031 | 18.44 | `271fdc8a` | frozen Week-1 code, `rime_cli.py build-baseline` |

The full hashes of both manifests, and of every file they were built from, are in
[configs/part1_data/reproduce_part1.json](../configs/part1_data/reproduce_part1.json).

## One command

[scripts/run_part1.sh](../scripts/run_part1.sh) is the single entry point. It only calls the stage scripts below, with
the frozen settings.

```bash
bash scripts/run_part1.sh verify                  # hash both manifests and every frozen file; changes nothing
bash scripts/run_part1.sh full <tag>              # the whole pipeline on the Vaani pool, into new folders
bash scripts/run_part1.sh full <tag> clips.csv    # the same pipeline on a list of clips (column audio_sha256)
bash scripts/run_part1.sh baseline <new_dir>      # the frozen Week-1 baseline builder (needs HF_TOKEN)
DRY_RUN=1 bash scripts/run_part1.sh full x        # print every command in order without running anything
```

## The stages

| # | Stage | Code | Output of the frozen run |
|---|---|---|---|
| 0 | Source preparation (Vaani pool, 258,671 clips) | `scripts/data/prepare_part1.py` | `source_inventory.csv` |
| 1 | Run 1: items, pyannote VAD, IndicConformer RNN-T, text cleanup, RESPIN ΔL scores, in 64 chunks | `scripts/data/part1_run1.py` → `part1_batch.py`, `part1_respin_scores.py`; `src/rime/part1_data/batch.py`, `denoise.py` | `run1_pool_v1/merged/candidates_all.csv` |
| 2 | Run 2: second recogniser (Maithili w2v-BERT 2.0 + RESPIN LM) on clips with ΔL ≥ 0.4 | `scripts/data/part1_run2_w2v.py` (`run_run2_final.sh`, step 1) | `run2_final/w2v_shard{0..3}of4.csv` |
| 3 | Selection: ΔL ≥ 0.4, 2.5–15 s, 6–20 characters/s, clipping ≤ 0.1%, tiers H+/H/A/B | `scripts/data/part1_run2_select.py` (`run_run2_final.sh`, step 2) | `manifest_final.csv`: 27,571 pairs, `d64f7f33` |
| 4 | Quality gate: acoustic features, SQUIM STOI/PESQ, text disagreement, policy v1 | `scripts/data/run_quality_gate_manifest.py` | `manifest_quality_gated.csv`: 22,555 pairs, `582b22a2` |

Every file in this repository matches the code hash its stage recorded when it ran: the Run 1 launcher `4e66cdbf`, the
RESPIN scorer `fec91ec9`, `batch.py`, `denoise.py`, `part1_batch.py`, `artifacts.py`, the base config `07f6b8c6`,
`part1_run2_w2v.py`, and `part1_run2_select.py` `2c9f7134`. The quality-gate script is the byte-exact server copy.

Re-running selection on the frozen Run 1 and Run 2 outputs, into a fresh folder, reproduced `manifest_final.csv` byte for byte
(28 November 2026). Re-running the gate's decision step on the saved features reproduced `manifest_quality_gated.csv` byte for
byte. Stages 1, 2 and the SQUIM part of stage 4 run neural models on GPUs, which are not guaranteed to be bitwise
deterministic, so a full re-run is compared with the frozen outputs clip by clip.

## Environments

- **`p1-asr`:** Run 1 items/ASR/export/RESPIN, selection, the quality gate and the baseline builder. It is pinned in
  `environments/data/requirements-p1-asr.txt`, exported from the server.
- **`p1-vad`:** the Run 1 VAD stage. Its versions are pinned in `requirements-p1-vad.txt`, as recorded by every Run 1
  chunk. On the server this venv is now a dangling link and must be rebuilt (`setup`).
- **`asrtest`:** Run 2, as in `run_run2_final.sh`. On the server it now links to `p1-asr`, which lacks `pyctcdecode`.
  The version Run 2 used was not recorded.

Known risk: `part1_run1.py fetch-respin` downloads the RESPIN models at the Hugging Face revision current at run time.
The files already on the server are the ones the frozen run used.

## The baseline manifest

The frozen Week-1 builder, which is byte-identical to the server copy, has no model stage:
`baselines/week1/reproduction/notebooks/rime_cli.py build-baseline --output <new folder>`. It downloads the 146 pinned
Vaani parquet shards with a Hugging Face token. These are no longer cached on the cluster (about 15 GB free).
