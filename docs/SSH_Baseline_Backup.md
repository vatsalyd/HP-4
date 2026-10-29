# SSH baseline backup: what we still need

The server used `/home/iitm150/HP-4` with top-level `notebooks/` and `artifacts/`. This local reorganisation did not connect to SSH or verify its current contents. **Back it up before pulling/migrating the new layout.**

The local baseline folder is frozen history, but exact reproduction still needs remote artifacts. Public model revisions alone do not recover our trained weights, native judgments or original generated results.

**Recovery update — 29 October 2026:** the small-file transfer succeeded: 146 original files, no selected files missing/skipped, and 34 audit checks passed. The complete 10,031-pair manifest, reviews, training/hash receipts and original per-item metric/prediction files are now local under `baselines/week1/recovered_from_ssh/week1_small_20261029_124611_48f46d74/`. See [Recovered_Baseline_Evidence_Status.md](Recovered_Baseline_Evidence_Status.md). The trained weights and full audio corpus still need separate backup. The sections below retain the original server locations and explain the scope of each backup.

## Priority 1 — Trained weights and their exact recipe

Copy **the complete run folder**:

```text
/home/iitm150/HP-4/artifacts/baseline_tts_3060_minimal_v4/
```

Most important contents:

- `model/`: final trained weight file(s), model/generation configs, tokenizer/processor assets where present; keep checkpoint/optimizer/RNG state if future faithful resume matters.
- `training_completed.json`: trained-file hashes, actual steps and timing receipt.
- Data recipe, source pins, train/preprocess configs, training populations, gradient checks, logs and timing JSONs.
- `evaluations/week1_dev5_v2/`: original generated samples, text-to-audio mapping, synthesis protocol, Whisper hypotheses/results, completed listening sheet and scores.

**Why:** the trained TTS is unique to our run. A fresh fine-tune is another run and may produce different weights/audio. Its original training/weight-hash receipts and voice evaluation metadata are now local; the full trained checkpoint itself is not.

## Priority 2 — Complete baseline manifest and data identity

Copy the whole folder if storage/transfer permit:

```text
/home/iitm150/HP-4/artifacts/part1_maithili_full/
```

Required evidence:

- `baseline_pipeline_manifest.csv`: **10,031 pairs**, expected SHA-256 `271fdc8a630b9fd8b3a90a30622ab00ff51279d68cdee39ce5224909b6629c36`.
- `source.json`, complete-pool summary/decision receipts, original dev result/report files.
- `dev_review/selection.json` and completed `dev_review/reviewer_A.csv`, including any original notes. The completed sheet's expected hash is `cb41302b349b325eae815a27b07a7dc4d400bd883c9d41fc441da04c2be29302`.
- Every audio file referenced by the complete manifest, for immediate self-contained reproduction.
- `artifacts/maithili_dev_5.csv`, the actual five development texts.

**Why:** the exact manifest/selection/review bytes fix our baseline and its measured 29/50 precision. These small originals are now recovered and verified. The public pinned Vaani audio can generally be downloaded again, so its original public WAVs are less irreplaceable than the manifest and judgments; copying the retained audio avoids recovery/access/path problems. The full retained audio pool was excluded from the small transfer.

## Priority 3 — Original Part 2 and Part 4 evidence

Copy:

```text
/home/iitm150/HP-4/artifacts/part2_week1_pretrained/
/home/iitm150/HP-4/artifacts/part4_week1/
```

Part 2 needs enrollment and source TTS audio, all nine converted WAVs, input/source manifests, public model pins, TTS/VC protocols, original per-item WavLM scores, each language's Whisper hypotheses/results and completed listening sheets. Preserve the Tamil capped hypothesis and its flags rather than replacing it with a new ASR run.

Part 4 needs `manifest.csv`, `predictions.csv`, `evaluator_protocol.json`, `dev_protocol.json`, completed `review/ratings_hi.csv` and `ratings_ta.csv`, reference/generated audio and result JSON. The protocol contains the recorded UTMOS weight-file hash. The reported original predictions SHA-256 is `bc5bcacbcc21395728c6495342f93e4a9a71882041ed289a2b02fb299d35f065`.

**Why:** machine outputs, mappings and human judgments support the submitted numbers. The original per-item ASR/speaker files, predictions/protocol and other small receipts are now recovered and checked. The local submitted packet already preserves the nine cloned clips, relevant enrollment WAVs, completed P2 reviews and six P4 clips/ratings. Additional source/diagnostic audio was not included in the new metadata-only transfer.

## Priority 4 — Exact server source, patches and environment

Copy the original remote `notebooks/` source, requirements, templates and test fixtures. Keep vendor source/checkouts/patches or their exact commit plus diff. Save the original project commit, working-tree status/diff and environment versions.

The local preserved code snapshot is the working tree as of cleanup; it is not proof that its bytes match the scripts used for every server run. Compare original wrapper hashes in run receipts against the remote source. Preserve untracked scripts as well as committed ones.

Useful read-only records to capture on SSH into a backup folder are `git rev-parse HEAD`, `git status --short`, `git diff --binary`, the Python/package version list from each actual environment, and CUDA/GPU/driver information. Do not dump environment variables or credentials. Recreate environments from tested pins; a copied virtual environment can depend on its original absolute path.

## Lighter evidence transfer versus complete backup

For the current metadata-only transfer, use [Fetch_Small_SSH_Evidence.md](Fetch_Small_SSH_Evidence.md). Its tested helper excludes audio/weights, limits size and verifies the ZIP. Under the user's transfer-only exception it copies originals into a fresh `baselines/week1/recovered_from_ssh/` subfolder without changing existing files; local verification reports go under `evaluation/dev/ssh_import_reports/`.

The existing [collector](../baselines/week1/reproduction/notebooks/collect_week1_evidence.py) collects evidence and receipts without model weights or the complete training audio pool. Its [historical instructions](../baselines/week1/reproduction/notebooks/FETCH_WEEK1_EVIDENCE.md) were written for the original root layout; from the new local layout the upload source is:

```powershell
Set-Location 'D:\projects\HP-4'
scp .\baselines\week1\reproduction\notebooks\collect_week1_evidence.py iitm150@100.67.227.31:/home/iitm150/HP-4/notebooks/collect_week1_evidence.py
```

Run that collector on the **old remote root** with `--repo /home/iitm150/HP-4`. A successful evidence ZIP does **not** mean trained weights have been backed up. Download complete run/data folders separately, using an archive or resumable transfer available on the server.

For a complete backup, select these original server paths explicitly:

```text
notebooks/                           (source, fixtures, requirements and vendor provenance)
artifacts/part1_maithili_full/
artifacts/baseline_tts_3060_minimal_v4/
artifacts/maithili_dev_5.csv
artifacts/part2_week1_pretrained/
artifacts/part4_week1/
```

Exclude reinstallable `.venv*`, download caches and bytecode from a source archive if necessary. Preserve final trained weights and scientific evidence; decide separately whether intermediate optimizer/checkpoint/codec caches are worth their storage. Do not delete the old server copies until the downloaded archive's hashes and contents have been verified.

## Public assets that can be recovered later

Pinned original Indic Parler, Whisper, WavLM, Seed-VC, CAM++ and BigVGAN weights, official PDFs, clean public vendor source and pinned Vaani shards are normally recoverable from their publishers while access remains available. Record revisions, licences and hashes now. They do not replace team-trained weights, exact locally generated outputs, human labels or run receipts.

## Part 3

No Sarvam baseline run or Part 3 audio/score exists in the submitted record. There is no missing Part 3 trained/output artifact to invent or retrieve unless the team has run new work since that record.
