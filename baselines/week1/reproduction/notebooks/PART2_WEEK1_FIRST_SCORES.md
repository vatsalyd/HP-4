# Part 2: small Week-1 baseline run

**Current run:** `artifacts/part2_week1_pretrained`, using original public `ai4bharat/indic-parler-tts-pretrained@faa38664b5cd23884dfa2a80ecd36a8c10f606e1`. All commands below use this directory. Keep the previous `artifacts/part2_week1` run intact; its saved TTS protocol conflicts with the changed model/settings.

## Scope

Show that the proposed public baseline runs and report its first numbers. **No Part 2 training or fine-tuning is needed for this run.** These helpers run the original public `ai4bharat/indic-parler-tts-pretrained` checkpoint already downloaded for Part 1, then public Seed-VC. Judge approval of this baseline composition remains pending. The newly trained Part 1 weights are not used as public-baseline weights.

Our small sample is three public enrollment recordings, one each in Hindi, Tamil and English, and one independent text in each language. Each reference speaks each text: **nine outputs, three per target language**. This is our development budget, not an organiser quota. FLEURS does not provide stable speaker identities, so these are three reference recordings, not three verified distinct people.

Report WavLM similarity and Whisper CER per language, plus a quick naturalness/pronunciation listening check. Report the dataset, counts and limitations. Stop after these first scores; improvement experiments come later.

## 1. Copy helpers from Windows PowerShell

These commands only copy code. Run them on your Windows PC:

```powershell
cd D:\projects\HP-4
$RimeFiles = @(
  'part2_common.py', 'prepare_part2_dev.py', 'part2_tts_sources.py',
  'part2_convert.py', 'score_part2_speaker.py', 'part2_listening.py',
  'requirements-seedvc-inference.txt', 'setup_seedvc.sh',
  'synthesize_dev.py', 'score_whisper_dev.py', 'rime_dev.py', 'vaani_source.py'
)
$RimePaths = $RimeFiles | ForEach-Object { Join-Path '.\notebooks' $_ }
scp $RimePaths 'iitm150@100.67.227.31:/home/iitm150/HP-4/notebooks/'
```

## 2. Prepare public development references on SSH

Run all following Linux commands on your SSH server:

```bash
cd /home/iitm150/HP-4
source notebooks/.venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=60

python -u notebooks/prepare_part2_dev.py --output artifacts/part2_week1_pretrained
```

The script downloads the pinned FLEURS development archives for Hindi, Tamil and English, then keeps one 10–20-second reference per language. Archive downloads are larger than the three selected clips. It writes `enrollments.csv`, three `text_*.csv` files and `dev_sources.json`. Audition all three references before proceeding: confirm clear, single-speaker speech. Do not claim this check happened until someone does it. Existing completed selection is protected against replacement; reuse it on subsequent stages.

Source: [FLEURS](https://huggingface.co/datasets/google/fleurs), CC-BY-4.0. English enrollment uses `en_us`; this is public development material, not the final contributed Indian-English test set. Record this limitation in the report.

## 3. Generate three stock public TTS sources

Use the same `HF_HOME="$PWD/.cache/huggingface"` as Part 1 to reuse the downloaded [ai4bharat/indic-parler-tts-pretrained](https://huggingface.co/ai4bharat/indic-parler-tts-pretrained) snapshot. There is no separate TTS repository to accept. Only if your existing Hugging Face account/token is unavailable, authenticate without putting the token in a command:

```bash
huggingface-cli login
```

Then:

```bash
python -u notebooks/part2_tts_sources.py --root artifacts/part2_week1_pretrained
```

This uses original public TTS revision `faa38664b5cd23884dfa2a80ecd36a8c10f606e1`, with no team adaptation. Cached files are reused; missing files may download. It renders one text each in Hindi, Tamil and English. It does not retrain Part 1 or load the team's fine-tuned output.

## 4. Run public Seed-VC inference

Create a separate inference environment, preserving the working Part 1 environment:

```bash
# Make the copied shell script safe if Windows supplied CRLF line endings.
python -c 'from pathlib import Path; p=Path("notebooks/setup_seedvc.sh"); p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))'
bash notebooks/setup_seedvc.sh

notebooks/.venv-seedvc/bin/python -u notebooks/part2_convert.py \
  --root artifacts/part2_week1_pretrained
```

One-time setup downloads CUDA PyTorch and inference dependencies. Conversion downloads the pinned Seed-VC and auxiliary weights; it performs no training. Nine outputs and `samples_hi.csv`, `samples_ta.csv`, `samples_en.csv`, `samples_all.csv` are written under `artifacts/part2_week1_pretrained`.

Pinned Seed-VC offline v1 uses 25 diffusion steps, no F0 conditioning, length multiplier 1.0, CFG 0.7 and FP16. Reference clips fit within its internal 25-second handling. Settings and source/model pins are recorded. The wrapper preserves flagged source outputs; failures must be disclosed, not removed to improve the score.

## 5. Compute the first automatic scores

Use the original environment for metrics; each command exits and releases its GPU memory:

```bash
notebooks/.venv/bin/python -u notebooks/score_part2_speaker.py \
  --root artifacts/part2_week1_pretrained

for RIME_LANG in hi ta en; do
  notebooks/.venv/bin/python -u notebooks/score_whisper_dev.py \
    --samples "artifacts/part2_week1_pretrained/samples_${RIME_LANG}.csv" \
    --audio-root artifacts/part2_week1_pretrained \
    --output "artifacts/part2_week1_pretrained/whisper_${RIME_LANG}" \
    --text-language "$RIME_LANG" --whisper-language "$RIME_LANG" \
    --device cuda || break
done
```

Whisper-large-v3 uses matching forced languages here. Report mean per-item CER separately for each language. WavLM uses `microsoft/wavlm-base-plus-sv` at 16 kHz and reports raw enrollment/output embedding cosine. These are measured values, not converted competition points. Matched multilingual real recordings of the enrolled people are unavailable, so real-reference comparison/normalization is unavailable; do not invent it. The short-dev Whisper scorer refuses clips over 30 seconds rather than silently cutting them.

### Resume after the Tamil ASR token-limit exception

**Recovery completed:** Hindi, Tamil and English CER summaries have now been reported. Keep all three output directories. Tamil remains provisional with one ASR token cap. Continue to section 6 for listening; the recovery commands below are retained only for an unfinished older run.

Hindi completed at CER **0.1642512077294686 (16.43%)**, three items. Preserve `whisper_hi`; do not rerun it. The previous scorer stopped during Tamil and the loop did not reach English. The displayed Tamil item `0.1351` is not Tamil's aggregate.

Upload the updated scorer from Windows PowerShell:

```powershell
cd D:\projects\HP-4
scp .\notebooks\score_whisper_dev.py 'iitm150@100.67.227.31:/home/iitm150/HP-4/notebooks/'
```

Then run only Tamil and English on SSH:

```bash
cd /home/iitm150/HP-4
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/.cache/huggingface"
for RIME_LANG in ta en; do
  notebooks/.venv/bin/python -u notebooks/score_whisper_dev.py \
    --samples "artifacts/part2_week1_pretrained/samples_${RIME_LANG}.csv" \
    --audio-root artifacts/part2_week1_pretrained \
    --output "artifacts/part2_week1_pretrained/whisper_${RIME_LANG}" \
    --text-language "$RIME_LANG" --whisper-language "$RIME_LANG" \
    --device cuda || break
done
```

The updated scorer keeps the same model, forced language, greedy decoding and 440-new-token budget. It clears legacy forced decoder IDs that were already ignored, and checks the actual generated-step count instead of counting prompt tokens toward the budget. If ASR still hits the cap, it saves the returned transcript unchanged, includes that clip in CER, and reports `asr_length_capped_items` with `metric_status=provisional_asr_length_capped`. Inspect `whisper_items.csv`; do not discard the difficult clip or claim an uncapped transcription. CER remains unclamped and may exceed 1. `length_capped_items` separately refers to the source TTS output, not ASR.

## 6. Quick listening check

On SSH:

```bash
notebooks/.venv/bin/python notebooks/part2_listening.py prepare \
  --root artifacts/part2_week1_pretrained
```

On Windows PowerShell, download just the nine clips and three sheets:

```powershell
cd D:\projects\HP-4
New-Item -ItemType Directory -Force artifacts\part2_week1_pretrained_listening | Out-Null
scp -r 'iitm150@100.67.227.31:/home/iitm150/HP-4/artifacts/part2_week1_pretrained/listening/audio' '.\artifacts\part2_week1_pretrained_listening\'
foreach ($RimeLang in @('hi', 'ta', 'en')) {
  scp "iitm150@100.67.227.31:/home/iitm150/HP-4/artifacts/part2_week1_pretrained/listening/reviewer_${RimeLang}.csv" '.\artifacts\part2_week1_pretrained_listening\'
}
```

Use a language-qualified listener for each language. For each clip, enter only `1` or `0`:

- `natural`: does it sound like natural human speech, without obvious synthesis artifacts?
- `pronunciation_native`: does pronunciation sound native to the target language? For English, assess the PS's Indian-English target and disclose the US-English enrollment limitation.

Keep IDs, language, paths and all rows intact. Listen to the file named in `audio_path`, not the apparent row number. Optional notes may describe errors. These are preliminary binary checks, not official CMOS or calibrated pronunciation ratings. Record reviewer qualifications/counts in the submission; the helper only knows one sheet per language.

Upload the completed sheets from Windows:

```powershell
foreach ($RimeLang in @('hi', 'ta', 'en')) {
  scp ".\artifacts\part2_week1_pretrained_listening\reviewer_${RimeLang}.csv" 'iitm150@100.67.227.31:/home/iitm150/HP-4/artifacts/part2_week1_pretrained/listening/'
}
```

Then on SSH:

```bash
cd /home/iitm150/HP-4
notebooks/.venv/bin/python notebooks/part2_listening.py score \
  --root artifacts/part2_week1_pretrained
```

## 7. Report and stop

| Target language | Outputs | WavLM cosine | Mean Whisper CER | Natural passes | Native-pronunciation passes |
|---|---:|---|---|---|---|
| Hindi | 3 | 0.867754 | 0.164251 (16.43%) | 2/3 | 1/3 |
| Tamil | 3 | 0.873448 | 1.072072 (107.21%), provisional; 1 ASR cap | 2/3 | 2/3 |
| English | 3 | 0.823403 | 0.037383 (3.74%); no ASR caps | 2/3 | 3/3 |

**Recorded status:** automatic and listening first results have been supplied by the team. One binary listening sheet per language; distinct human reviewer count and language qualifications were not supplied. These are preliminary rates, not CMOS or proof of broad language coverage. Baseline approval is still unrecorded. Do not rerun completed stages merely to follow the guide from the top. Continue to Part 4 in [the remaining-scores guide](WEEK1_REMAINING_FIRST_SCORES.md#3-run-part-4-predictors-on-the-same-hinditamil-clips-ssh).

Read values from `wavlm_dev_results.json`, `whisper_hi/whisper_dev_results.json` (and Tamil/English equivalents), and `part2_listening_results.json`. Cite FLEURS/revision, three reference recordings, three texts, nine outputs, reviewer details and unavailable real-reference scores. One text per language is a very rough functionality check; do not claim stable general performance.

**Validation:** helper metadata/protocol tests pass locally. Actual downloads, dependency resolution and GPU inference are to be checked on the SSH server; they have not been executed locally. No elapsed-time estimate is asserted before timing the first conversion.
