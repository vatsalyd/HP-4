# Quick remaining Week-1 checks: Parts 2 and 4, Part 3 deferred

**Current run:** `artifacts/part2_week1_pretrained`, using original public `ai4bharat/indic-parler-tts-pretrained@faa38664b5cd23884dfa2a80ecd36a8c10f606e1`. All commands below use this directory. Keep the previous `artifacts/part2_week1` run intact; its saved TTS protocol conflicts with the changed model/settings.

**Recorded progress:** Parts 1, 2 and 4 first development scores are recorded. Part 3 remains deferred for hardware. Preserve completed outputs; the commands below document reproduction, not a request to repeat successful stages. Baseline/proxy approvals and reviewer details are still unrecorded.

## What we are doing

- **Part 2:** original public `ai4bharat/indic-parler-tts-pretrained` + public Seed-VC, nine development outputs. Reuse the checkpoint downloaded for Part 1, without the team's fine-tuning. No training.
- **Part 3:** declare the PS-fixed `sarvamai/sarvam-m` 24B baseline at revision `01534a53c46f2788e392dbb3d994e0fa8f04d3fd`. **Run deferred at the team's request until more VRAM is available; no measured score.** Do not substitute a smaller LLM or a commercial API and call it the fixed baseline. Later use exact Appendix C, sole user message, thinking off, greedy, one beam, no repetition penalty, at most 1,024 new tokens, 4-bit or higher. Its rewritten text goes through the same pre-Part-3 voice backend.
- **Part 4:** reuse the six Hindi/Tamil Part 2 outputs. UTMOS22 strong naturalness through the public SpeechMOS implementation; WavLM identity; temporary Whisper CER pronunciation proxy. Calculate correlations against separate human 1–5 ratings. No evaluator training. Word-identification and pairwise-ranking scores remain unavailable in this tiny sample.

**Baseline approval remains pending.** Week-1 scores are development measurements, not official competition points. Part 3 naming alone does not fulfil its requested first scores. State that it is pending rather than showing a number.

The newly trained Part 1 checkpoint is a team-created adaptation. It may be used in the developed system, but it did not exist publicly before the PS. Part 2's public comparison uses pre-PS public weights. This restriction does not invalidate our prescribed trained Part 1 baseline.

## 1. Copy helpers: Windows PowerShell

```powershell
cd D:\projects\HP-4
$RimeFiles = @(
  'part2_common.py', 'prepare_part2_dev.py', 'part2_tts_sources.py',
  'part2_convert.py', 'score_part2_speaker.py', 'part2_listening.py',
  'requirements-seedvc-inference.txt', 'setup_seedvc.sh',
  'synthesize_dev.py', 'score_whisper_dev.py', 'rime_dev.py', 'vaani_source.py',
  'part4_first_scores.py'
)
$RimePaths = $RimeFiles | ForEach-Object { Join-Path '.\notebooks' $_ }
scp $RimePaths 'iitm150@100.67.227.31:/home/iitm150/HP-4/notebooks/'
```

## 2. Run Part 2: SSH terminal

Reuse the original [public Indic Parler Pretrained model](https://huggingface.co/ai4bharat/indic-parler-tts-pretrained), revision `faa38664b5cd23884dfa2a80ecd36a8c10f606e1`, already downloaded for Part 1. Keep `HF_HOME` identical to Part 1 so its cached files are found. No separate TTS model access agreement is needed. Use `huggingface-cli login` only if the server no longer has the necessary account authentication.

Run each stage in order; stop if it fails:

```bash
cd /home/iitm150/HP-4
source notebooks/.venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=60

python -u notebooks/prepare_part2_dev.py --output artifacts/part2_week1_pretrained
```

If `enrollments.csv` already exists from a successful preparation, reuse it and skip preparation. Audition the selected three clear single-speaker references before continuing. These are public licensed FLEURS clips; no new recordings are required. The English source is US-English development data, which is disclosed rather than called Indian-English ground truth.

```bash
python -u notebooks/part2_tts_sources.py --root artifacts/part2_week1_pretrained

python -c 'from pathlib import Path; p=Path("notebooks/setup_seedvc.sh"); p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))'
bash notebooks/setup_seedvc.sh

notebooks/.venv-seedvc/bin/python -u notebooks/part2_convert.py \
  --root artifacts/part2_week1_pretrained

notebooks/.venv/bin/python -u notebooks/score_part2_speaker.py \
  --root artifacts/part2_week1_pretrained
```

Seed-VC has an isolated inference environment. All weights/dependencies download on the SSH server; no Part 1 training rerun or Part 2 fine-tuning is performed. Each model stage exits before the next one loads.

```bash
for RIME_LANG in hi ta en; do
  notebooks/.venv/bin/python -u notebooks/score_whisper_dev.py \
    --samples "artifacts/part2_week1_pretrained/samples_${RIME_LANG}.csv" \
    --audio-root artifacts/part2_week1_pretrained \
    --output "artifacts/part2_week1_pretrained/whisper_${RIME_LANG}" \
    --text-language "$RIME_LANG" --whisper-language "$RIME_LANG" \
    --device cuda || break
done

notebooks/.venv/bin/python notebooks/part2_listening.py prepare \
  --root artifacts/part2_week1_pretrained
```

Existing Whisper output directories are protected: skip completed runs rather than overwrite them. If a run fails, inspect it before proceeding. Nine outputs are three reference recordings crossed with three texts; they are not nine independent sentences or verified distinct speaker identities.

**Current ASR status:** all three summaries are recorded: Hindi **16.43%**, Tamil **107.21% provisional (1 ASR cap)**, English **3.74% (0 ASR caps)**. Preserve the completed outputs and continue with listening. The [recovery instructions](PART2_WEEK1_FIRST_SCORES.md#resume-after-the-tamil-asr-token-limit-exception) are only for an unfinished older run. All three Tamil clips remain in its unclamped CER. A source TTS length-cap flag and an ASR token-cap flag are separate fields; native listening is needed to assess the speech itself.

For downloading, filling and returning the three short Part 2 listening sheets, follow **section 6** of [the Part 2 runbook](PART2_WEEK1_FIRST_SCORES.md). Then run:

```bash
notebooks/.venv/bin/python notebooks/part2_listening.py score --root artifacts/part2_week1_pretrained
```

Part 2 result files: `wavlm_dev_results.json`, each `whisper_<language>/whisper_dev_results.json`, and `part2_listening_results.json` under `artifacts/part2_week1_pretrained`. Report raw metrics; matched multilingual real-speaker reference recordings are unavailable, so normalized PS points are not calculated.

## 3. Run Part 4 predictors on the same Hindi/Tamil clips: SSH

**Part 2 first-score collection is complete:** automatic scores plus preliminary binary listening are recorded, with Tamil CER provisional. Hindi/Tamil/English naturalness passes are 2/3 each; pronunciation passes are 1/3, 2/3 and 3/3 respectively. Distinct reviewer count and qualifications remain unrecorded. Preserve these results; no Part 2 rerun is needed to start Part 4.

Run:

```bash
cd /home/iitm150/HP-4
notebooks/.venv/bin/python notebooks/part4_first_scores.py prepare \
  --part2 artifacts/part2_week1_pretrained
notebooks/.venv/bin/python -u notebooks/part4_first_scores.py predict --device cuda
```

The predictor clones pinned public SpeechMOS v1.2.0 code and downloads its approximately 411 MB UTMOS22 strong weight file. It uses existing Torch/Torchaudio, without installing the old official fairseq environment. This is the **public SpeechMOS reimplementation**, with UTMOS-derived transferred weights, not a locally verified bit-identical run of the original official implementation. Exact source commit, actual weight hash and settings are saved.

WavLM identity scores are reused from Part 2. Pronunciation's temporary automatic score is `1 - min(1, Whisper CER)`, so higher means closer transcript recognition. It is **a disclosed ASR proxy**, not evidence of sound-level accuracy. This quick candidate does not constitute the later proposed IndicConformer pronunciation evaluator; get judge acceptance before treating it as an approved baseline.

## 4. Download six clips and fill Part 4 labels: Windows PowerShell

```powershell
cd D:\projects\HP-4
New-Item -ItemType Directory -Force artifacts\part4_week1 | Out-Null
scp -r 'iitm150@100.67.227.31:/home/iitm150/HP-4/artifacts/part4_week1/review' '.\artifacts\part4_week1\'
```

In `artifacts\part4_week1\review`, give `ratings_hi.csv` to a Hindi-qualified listener and `ratings_ta.csv` to a Tamil-qualified listener. Each sheet has three clips. The same person may cover both if qualified; record this accurately.

Listen to each `audio_path`, and separately rate each field from **1 (very poor) to 5 (very good)**:

- `naturalness`: how much the speech sounds human and fluent.
- `pronunciation`: whether the sounds/words match the intended `text` in that language.
- `speaker_similarity`: how much it sounds like the person in `reference_audio_path`; play that reference too.

Do not copy a naturalness rating into the other criteria. These are independent criterion judgements. Keep IDs, text, paths and all rows intact. Do not look at automatic predictions while rating. No scores are prefilled, inferred from the model or generated by another model. Binary Part 2 checks are a different scale; do not silently turn them into 1–5 labels.

Upload only completed rating sheets:

```powershell
foreach ($RimeLang in @('hi', 'ta')) {
  scp ".\artifacts\part4_week1\review\ratings_${RimeLang}.csv" 'iitm150@100.67.227.31:/home/iitm150/HP-4/artifacts/part4_week1/review/'
}
```

Then on SSH:

```bash
cd /home/iitm150/HP-4
notebooks/.venv/bin/python notebooks/part4_first_scores.py score
```

Read `artifacts/part4_week1/part4_dev_results.json`. It gives Spearman correlation for each of the three criteria in each language. Constant vectors yield zero, as specified by the PS; do not change genuine ratings merely to create variation. With three clips per language these are extremely rough first numbers. This is not the later 30-clip qualifying evaluation coverage, and one listener provides no inter-listener reference correlation. Word/ranking measures are explicitly unmeasured, not zero-valued successes.

**Reported Part 4 first results:**

| Criterion | Hindi Spearman | Tamil Spearman |
|---|---:|---:|
| Naturalness | 0.50 | 1.00 |
| Pronunciation, Whisper CER proxy | 0.50 | -0.50 |
| Speaker similarity | -0.866025 | 0.866025 |

Equal mean **0.25** across six combinations. Three clips per language, one human rating per criterion per clip, one inherited ASR token cap. Negative values indicate opposite rankings in this sample, not negative accuracy. This small result does not establish general performance or official PS points. Word identification and pairwise ranking remain unmeasured. No further run is needed to obtain these initial numbers.

## Submission status after these commands

| Part | What to enter |
|---|---|
| 1 | Existing measured scores; no rerun |
| 2 | Measured Hindi/Tamil/English WavLM cosine, Whisper CER and quick listening pass rates; disclose counts and absent matched real references |
| 3 | Exact Sarvam baseline named; **first scores pending, run deferred for hardware** |
| 4 | Measured six-clip evaluator correlations; disclose pronunciation proxy and missing word/ranking coverage |

No local GPU/model inference was performed by the assistant. Offline checks validate data matching/scoring logic; the actual server run establishes that the models execute. Do not claim a score or judge approval until obtained.
