# Baseline data and first development precision: only the current steps

This workflow gathers the complete prescribed baseline and measures **one score: development pair precision**. It does not train TTS or run ASR.

## 1. Publish changes and update your SSH copy

On your Windows PC:

```powershell
cd D:\projects\HP-4
git add notebooks
git commit -m "Limit current workflow to baseline data and first dev precision"
git push origin main
```

On your SSH PC:

```bash
cd ~/HP-4
git pull --ff-only origin main
source notebooks/.venv/bin/activate
export HF_HOME="$PWD/.cache/huggingface"
```

Your existing Python 3.11 environment is sufficient; no reinstall is needed. On a fresh server only, `bash notebooks/setup_server.sh` installs the data dependencies into `notebooks/.venv`. CUDA and model access are not needed for this task. Accept [Vaani access](https://huggingface.co/datasets/ARTPARK-IISc/Vaani) on the account your read token belongs to. The build command asks for a hidden token if `HF_TOKEN` is not set.

## 2. Gather the complete baseline and prepare first dev review

```bash
python -u notebooks/rime_cli.py build-baseline \
  --output artifacts/part1_maithili_full
```

The command scans every clip in pinned Vaani Maithili revision `9e6ed4f94f7060e633cbc500480623ae7521522c`:

1. Start with non-empty transcripts.
2. Exclude transcripts containing `[unintelligible]`, `[inaudible]` or `<UNKNOWN_SEGMENT>`, case-insensitively.
3. Remove other angle/square tags, preserving words between paired tags.
4. Delete curly-braced text and `--`.
5. Collapse whitespace; exclude newly empty transcripts.
6. Keep each eligible original audio once and write the sorted, hashed complete manifest.

No ASR correction, extra language/quality filter, spelling normalization, audio trimming or re-encoding is added. Ambiguous/corrupt cases stop with an error for inspection. The full source is approximately 53.1 GB compressed, plus retained audio. Shards are downloaded one at a time into the Hugging Face cache, then read locally in small PyArrow batches. This avoids the parallel `hf://` metadata resolution that reset on the server. Allow space for all cached shards plus retained audio; keep that cache between retries. Temporary network resets/timeouts/429/5xx errors are retried; authentication and data errors are not silently ignored. No shard is skipped. Persistent network/proxy restrictions still need to be resolved on the server.

Long scans should run in your existing `tmux`/`screen` if available. Rerunning an incomplete scan restarts source iteration while reusing cached shards and verified audio. A pinned local `source.json` is reused instead of refetching the file listing. Completed manifests are checked and reused without redownloading the pool. Existing download caches and output directories should not be deleted for this fix. No new dependencies are needed.

Output:

```text
artifacts/part1_maithili_full/
  baseline_pipeline_manifest.csv
  baseline_pipeline_manifest.summary.json
  baseline_pipeline_manifest.csv.audit.csv
  source.json
  audio/original/...
  dev_review/selection.json
  dev_review/reviewer_A.csv
  baseline_dev_results.csv
  baseline_dev_report.md
```

The CSV contains **all eligible baseline pairs**. By default, only 50 pairs are sampled for one native reviewer to obtain a preliminary dev estimate. This is our editable review budget, not an organiser quota or a cap on the dataset. Until labels are filled, the report has measured dataset statistics and a **pending**, blank precision value.

If your complete manifest already exists, you can prepare the review directly:

```bash
python notebooks/rime_cli.py prepare-dev-review \
  --manifest artifacts/part1_maithili_full/baseline_pipeline_manifest.csv
```

Optional: set `--review-pairs N` and `--reviewers 2` on build/review preparation. Changing an existing review needs a new `--review-name` so old judgements are protected. The old `pair_review` folder, if present, is preserved. It can still be scored using `--review-name pair_review`.

## 3. Fill the native judgements and calculate the score

A native Maithili reviewer listens to each selected recording and fills every row in:

```text
artifacts/part1_maithili_full/dev_review/reviewer_A.csv
```

| Column | Enter 1 when... |
|---|---|
| `audio_clean` | The recording is clean |
| `words_match` | The text matches the spoken words; accepted spellings count |
| `language_maithili` | The sentence is Maithili rather than Hindi |

Otherwise enter 0. Hindi/English words inside otherwise valid Maithili speech are acceptable. Do not change the transcript/audio columns. Audio paths are relative to `artifacts/part1_maithili_full`. If using two reviewers, each completes their own A/B sheet independently. An optional Jupyter playback cell is in notebook 01; the CLI itself needs no Jupyter installation.

After every configured review sheet is complete:

```bash
python notebooks/rime_cli.py score-pairs \
  --manifest artifacts/part1_maithili_full/baseline_pipeline_manifest.csv
```

This calculates the fraction of pairs judged correct. Correct requires all three conditions. With two reviewers, average their correctness votes per pair, then average pairs. Missing labels cause an error, not an invented score. A one-reviewer result is explicitly preliminary.

Read the first results:

```bash
cat artifacts/part1_maithili_full/dev_review/dev_pair_precision.json
cat artifacts/part1_maithili_full/baseline_dev_report.md
```

`baseline_dev_results.csv` and the report include the actual sample size, reviewer count, development seed and manifest hash. Counts, hours and retention are labelled as dataset statistics, not correctness scores. Edited labels invalidate the report's previous precision until rescored. You can refresh this status with `dev-report --manifest ...`.

The current task ends here. The later formal evaluation's 200-position sample, at least two native listeners and enrolled-speaker voice test are separate. This dev result must be labelled honestly; it is not an organiser approval or a claim that all Week-1 deliverables for all four parts are complete.
