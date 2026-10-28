# Download, review and upload the 50 baseline pairs

These are sampled Vaani audio/transcript pairs for dataset precision, not generated TTS audio. The complete 10,031-pair training manifest stays unchanged. A native Maithili reviewer should make the language and transcript judgements.

## 1. Windows PowerShell: upload the export helper

The helper needs no new packages and uses the existing `rime_dev.py` on SSH. This avoids a Git pull or any training-code change.

```powershell
cd D:\projects\HP-4
$RimeHost = Read-Host "SSH hostname or IP you normally use"
$RimeRemote = "iitm150@$RimeHost"
scp .\notebooks\export_precision_review.py "${RimeRemote}:/home/iitm150/HP-4/notebooks/export_precision_review.py"
```

The PowerShell variables are reused below in the same terminal. For a non-default SSH port, add `-P PORT` to each `scp` command.

## 2. SSH terminal: make the small ZIP

```bash
cd ~/HP-4
source notebooks/.venv/bin/activate
python -u notebooks/export_precision_review.py \
  --baseline-dir artifacts/part1_maithili_full \
  --output artifacts/precision_review_50_v1.zip
```

The ZIP contains `review.html`, the unchanged reviewer CSV/selection metadata and only the selected source audio files, at their original relative paths. Audio hashes and sample membership are verified. Existing ZIPs are protected; use a fresh filename if you already exported.

## 3. Windows PowerShell: download and open

```powershell
New-Item -ItemType Directory -Force .\artifacts | Out-Null
scp "${RimeRemote}:/home/iitm150/HP-4/artifacts/precision_review_50_v1.zip" .\artifacts\precision_review_50_v1.zip
Expand-Archive -LiteralPath .\artifacts\precision_review_50_v1.zip -DestinationPath .\artifacts\precision_review_50_v1
Invoke-Item .\artifacts\precision_review_50_v1\review.html
```

Keep the extracted audio directories beside the HTML. Play each clip and choose Yes/No separately for:

- **Clean audio:** the recording is clean enough for the pair to count.
- **Words match:** the transcript matches what is spoken; accepted word spellings count.
- **Maithili:** the sentence is Maithili rather than Hindi. Hindi/English words inside an otherwise valid Maithili sentence are acceptable.

All three must be Yes for a pair to pass. Do not repair the reference text or change source paths. Add an optional note for uncertainty. No score is invented for a blank.

The page can save draft answers in browser local storage when supported; download periodically as a backup. At **50/50 completed**, click **Download completed reviewer CSV**. It writes UTF-8 `reviewer_A.csv` with the original IDs/transcripts/paths. If the browser adds a filename suffix, use that actual downloaded file in the next step.

## 4. Windows PowerShell: upload only the completed CSV

```powershell
$RimeCompletedCsv = (Read-Host "Full path of the reviewer CSV you just downloaded").Trim('"')
scp "$RimeCompletedCsv" "${RimeRemote}:/home/iitm150/HP-4/artifacts/part1_maithili_full/dev_review/reviewer_A.completed.csv"
```

No audio upload is needed: the original recordings remain on SSH.

## 5. SSH terminal: preserve the old sheet and calculate precision

```bash
cd ~/HP-4
source notebooks/.venv/bin/activate
cp -n artifacts/part1_maithili_full/dev_review/reviewer_A.csv artifacts/part1_maithili_full/dev_review/reviewer_A.before_review.csv
cp artifacts/part1_maithili_full/dev_review/reviewer_A.completed.csv artifacts/part1_maithili_full/dev_review/reviewer_A.csv
python -u notebooks/rime_cli.py score-pairs \
  --manifest artifacts/part1_maithili_full/baseline_pipeline_manifest.csv
```

The scorer verifies the manifest and reference fields, rejects incomplete votes, then reports precision. With one reviewer on 50 pairs, precision is passing pairs divided by 50. It updates `baseline_dev_results.csv`, `baseline_dev_report.md` and `dev_review/dev_pair_precision.json`. Report sample size and reviewer count alongside the number. This remains an internal Week-1 development estimate.
