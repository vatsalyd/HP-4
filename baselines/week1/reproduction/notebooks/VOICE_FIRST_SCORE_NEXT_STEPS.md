# After precision: obtain the Part 1 first voice scores

Precision is already reported as **0.58 (29/50), one native reviewer**. The remaining Part 1 first voice measurements are Whisper CER and a small listening check. This workflow uses the existing trained TTS; it does not run another training job or require Seed-VC for the provisional Week-1 number.

The commands assume your completed full run is `artifacts/baseline_tts_3060_minimal_v4`. If training completed in another folder, substitute that folder consistently. It must contain `training_completed.json` and `model/`; a smoke-test receipt is not a trained baseline receipt.

## 1. Windows PowerShell: prepare five native-checked texts

```powershell
cd D:\projects\HP-4
if (-not (Test-Path .\artifacts\maithili_dev_5.csv)) {
    Copy-Item .\notebooks\templates\maithili_dev_5_draft.csv .\artifacts\maithili_dev_5.csv
}
notepad .\artifacts\maithili_dev_5.csv
```

The template is AI-written draft text, not native-verified. Have a native Maithili speaker check/correct each sentence and save the file as UTF-8 CSV. Preserve `sentence_id,text`. Avoid exact training sentences and the 100 official mid-term contributions. Do not continue until the text is checked. Synthetic development text is allowed; this does not add external Maithili source audio.

## 2. Windows PowerShell: upload the texts and new scorers

```powershell
scp .\artifacts\maithili_dev_5.csv iitm150@100.67.227.31:/home/iitm150/HP-4/artifacts/maithili_dev_5.csv
scp .\notebooks\synthesize_dev.py .\notebooks\rime_training_cli.py .\notebooks\rime_dev.py .\notebooks\score_whisper_dev.py .\notebooks\score_voice_listening.py iitm150@100.67.227.31:/home/iitm150/HP-4/notebooks/
```

These updates change generation/measurement code and preserve the trained weights; no retraining or dependency reinstall is needed. Add `-P PORT` to SCP commands if your SSH port differs from 22.

## 3. SSH terminal: synthesize five clips

```bash
cd /home/iitm150/HP-4
source notebooks/.venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/.cache/huggingface"
RIME_RUN=artifacts/baseline_tts_3060_minimal_v4
RIME_EVAL="$RIME_RUN/evaluations/week1_dev5_v2"
python -u notebooks/rime_training_cli.py generate-baseline \
  --run-dir "$RIME_RUN" \
  --sentences artifacts/maithili_dev_5.csv \
  --evaluation-name week1_dev5_v2 \
  --generation-mode checkpoint
```

This reloads the actual trained weights, rejects exact training-text matches and generates the five clips using the checkpoint's saved decoding mode. Raw decoder tokens determine termination. Finite outputs that hit a length limit are saved and flagged; keep them in the five-item denominator and report their count. Do not call a capped output complete or omit it to improve scores. A separate evaluation name preserves earlier listening rounds. Audio is under `$RIME_EVAL/samples/baseline_tts/`. Randomized listening copies are under `$RIME_EVAL/tts_review/audio/`. Do not change the sentence file midway through this round; a different file needs a different evaluation name.

## 4. SSH terminal: run disclosed Whisper development CER

Whisper has no explicit Maithili language token. The automatic language strategy below is therefore an explicitly labelled development proxy, not an organiser-approved Maithili setting. Obtain clarification on the accepted fallback. Do not silently force Hindi or claim `mai` is supported. Native listening remains important because ASR errors can differ from TTS errors.

```bash
python -u notebooks/score_whisper_dev.py \
  --samples "$RIME_EVAL/samples/baseline_tts/samples.csv" \
  --audio-root "$RIME_EVAL" \
  --output "$RIME_EVAL/whisper_dev_proxy_v1" \
  --text-language mai \
  --whisper-language auto \
  --proxy-note "Maithili has no Whisper language token; auto detection is a disclosed development proxy; judge acceptance not recorded" \
  --device cuda
```

The first run downloads the pinned Whisper checkpoint on SSH. The GPU should be free after generation exits. It reports `whisper_cer_mean` as the mean per-item CER using PS text normalization and saves per-item transcripts. Model execution has not been independently tested locally; errors must be fixed from actual server output rather than hidden or replaced with guessed numbers.

You can run this step while the native reviewer does the local listening check below.

## 5. Windows PowerShell: download audio and one listener sheet

```powershell
cd D:\projects\HP-4
$RimeVoiceRemote = "iitm150@100.67.227.31:/home/iitm150/HP-4/artifacts/baseline_tts_3060_minimal_v4/evaluations/week1_dev5_v2/tts_review"
New-Item -ItemType Directory -Force .\artifacts\voice_review_5 | Out-Null
scp -r "${RimeVoiceRemote}/audio" .\artifacts\voice_review_5
scp "${RimeVoiceRemote}/reviewer_A.csv" .\artifacts\voice_review_5\reviewer_A.csv
Invoke-Item .\artifacts\voice_review_5
```

Keep `private_key.csv` on SSH. A native Maithili reviewer listens without seeing the reference text and fills the existing CSV:

- `intelligible`: 1 if understandable, 0 if not.
- `natural`: 1 if fluent/human-like, 0 if clearly robotic or awkward.
- `heard_transcript`: optionally write exactly what was heard for auditing.
- `notes`: optional explanation.

Preserve sample IDs and audio paths; fill both required flags on all five rows. Save as CSV, not XLSX. The new one-reviewer scorer accepts UTF-8 with or without a BOM. This is a preliminary binary listening check, not official CMOS, word accuracy or speaker similarity.

## 6. Windows PowerShell: upload the filled sheet

```powershell
scp .\artifacts\voice_review_5\reviewer_A.csv "${RimeVoiceRemote}/reviewer_A.csv"
```

## 7. SSH terminal: calculate the listening numbers

If this is a new SSH shell, repeat `cd /home/iitm150/HP-4`, environment activation and the `RIME_RUN`/`RIME_EVAL` definitions from step 3 first.

```bash
python -u notebooks/score_voice_listening.py \
  --review-dir "$RIME_EVAL/tts_review" \
  --reviewer A
cat "$RIME_EVAL/whisper_dev_proxy_v1/whisper_dev_results.json"
```

The listening output reports the actual number passing intelligibility/naturalness out of five, with one reviewer, and verifies the audio hashes. The separate existing `score-tts` command expects two reviewers; use the standalone command above for this one-reviewer quick check rather than duplicating somebody's votes.

Return both scoring outputs for the submission update. State sample size, reviewer count and Whisper language-proxy limitation. These first scores do not complete the later matched voice-gain experiment or the other three Track-1 parts.
