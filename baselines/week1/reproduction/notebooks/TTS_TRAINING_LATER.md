# Part 1 baseline TTS: current remote workflow

Run these steps on the Linux RTX 3060 12 GB server after publishing/pulling the updated `notebooks` directory. No new dependencies are required for the compatibility fixes if training setup already succeeded.

## Model and minimal recipe

- Checkpoint: `ai4bharat/indic-parler-tts-pretrained`.
- Revision: `faa38664b5cd23884dfa2a80ecd36a8c10f606e1`.
- Complete baseline: **10,031 pairs, 18.437197 hours, 927 speakers**.
- Train the final **one decoder layer**, final normalization and output heads. Freeze the other parameters.
- Microbatch 1, accumulation 8, one-pass budget: **1,254 optimizer updates**.
- SDPA, BF16 autocast where supported, non-reentrant gradient checkpointing.
- One pass is our recipe choice, not a minimum imposed by the PS. Match this recipe and actual update budget in the later improved-data control.

The complete baseline manifest and original recordings are retained. No ASR corrections, extra filters, silent truncation or external Maithili speech are introduced. The 32-example validation split overlaps training and is only a training-loss monitor.

## 1. Activate the existing environment

```bash
cd ~/HP-4
git pull --ff-only origin main
source notebooks/.venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/.cache/huggingface"
nvidia-smi
```

If training dependencies were never installed, run `PYTHON_BIN="$(command -v python)" bash notebooks/setup_server.sh train` first. Accept access to the gated model on Hugging Face. The CLI asks for a hidden HF token if `HF_TOKEN` is absent; GitHub credentials are separate.

Keep the same `HF_HOME` to reuse downloaded weights. Use an existing `tmux`/`screen` session for long commands if available.

## 2. Run the end-to-end GPU smoke test first

```bash
python -u notebooks/rime_training_cli.py smoke-test \
  --manifest artifacts/part1_maithili_full/baseline_pipeline_manifest.csv \
  --run-dir artifacts/baseline_tts_smoke_v4 \
  --train-last-layers 1
```

This selects at most five diagnostic clips, including the shortest/longest recordings and longest transcript. It uses real audio decoding, codec labels, the pinned trainer, forward/backward updates, checkpoint saving, a fresh-process checkpoint reload and short waveform generation. Every selected training case receives an update. The generation is capped at 128 tokens to test the machinery, not pronunciation or quality.

Continue only after `END-TO-END SMOKE TEST PASSED`. Its receipt is `artifacts/baseline_tts_smoke_v4/smoke_completed.json`. Diagnostic files are explicitly labelled and are **not baseline scores or held-out evaluation**. The real baseline run starts again from the public checkpoint, not the smoke-trained weights.

This test is designed to expose compatibility, memory and context failures early. It cannot guarantee that every subsequent clip or hardware state will succeed. Local contract tests do not establish GPU success; the receipt comes only from the actual server run.

## 3. Train the complete-data baseline

```bash
python -u notebooks/rime_training_cli.py train-baseline \
  --manifest artifacts/part1_maithili_full/baseline_pipeline_manifest.csv \
  --run-dir artifacts/baseline_tts_3060_minimal_v4 \
  --epochs 1 \
  --train-last-layers 1
```

The command checks the original audio hashes and exact population, prepares full-data codec labels and trains. All 10,031 pairs remain in the training population. The full run also checks actual decoder context requirements; it fails explicitly rather than dropping an eligible pair. Audio encoding and training are separate runtime stages: use their measured throughput for ETA, not the number of unfrozen parameters alone.

A new directory is required because the recorded helper/wrapper hashes changed. Preserve failed `v1`/`v2`/`v3` runs and their timing records. Reuse an unchanged command for a failed stage. Completed codec data is reused; interrupted codec batches have upstream checkpoints. A non-empty but incomplete final encoded dataset requires inspection, rather than automatic deletion.

The pinned upstream trainer may reshuffle data when resuming optimizer checkpoints with a positive `max_steps`; that resume is not guaranteed to reproduce an uninterrupted sample order. Record any training interruption. If exact sample-order matching is needed for the final controlled comparison, use uninterrupted runs or validate an explicit resume procedure for both arms.

## 4. Check the actual completion artifacts

```bash
cat artifacts/baseline_tts_3060_minimal_v4/training_completed.json
cat artifacts/baseline_tts_3060_minimal_v4/gradient_check.json
ls -lh artifacts/baseline_tts_3060_minimal_v4/model/
```

Success requires saved weight hashes and a finite, nonzero backward gradient. A preparation receipt, printed loss or existing output directory alone is not completion. Training loss is not a PS voice score.

## 5. Generate the five separate development sentences

```bash
python notebooks/rime_training_cli.py dev-text-template \
  --output artifacts/maithili_dev_5.csv --count 5
```

Fill the five text rows with native-checked Maithili development sentences. Public research-permitted text is allowed; avoid exact training transcripts and keep these separate from the 100 original mid-term sentence contributions. Write native words in Devanagari and English words in Latin.

```bash
python -u notebooks/rime_training_cli.py generate-baseline \
  --run-dir artifacts/baseline_tts_3060_minimal_v4 \
  --sentences artifacts/maithili_dev_5.csv
```

Generation reloads the saved model strictly, uses SDPA and checkpoint decoding settings, rejects invalid waveforms and saves hash-verified progress after each sentence. Raw decoder termination is recorded; finite capped outputs are retained with flags and included in development scoring, rather than silently dropped. An interrupted generation can resume unchanged without rerunning training. A changed model, sentence file or decoding setting requires a new output system/run; existing verified audio is not silently reused across changed settings.

To evaluate a new sentence file later without retraining, add `--evaluation-name dev_round_2` to both `generate-baseline` and `score-tts`. That round's audio and listener sheets are saved under `evaluations/dev_round_2/` within the training run. Existing review rounds remain protected.

For the current TTS diagnostic, fill both `tts_review/reviewer_A.csv` and `reviewer_B.csv`. Keep the private reference key hidden while listeners write what they heard. Then run:

```bash
python notebooks/rime_training_cli.py score-tts \
  --run-dir artifacts/baseline_tts_3060_minimal_v4
```

These scripts expect two TTS reviewers as an implementation choice; the organisers allow a small disclosed listening check or proxy for Week 1 without setting a reviewer quota. The report contains raw native-transcription CER and binary intelligibility/naturalness checks. These are not prescribed Whisper CER, official CMOS or enrolled-speaker identity points. Seed-VC enrollment/conversion and the complete voice-gain comparison are separate stages and are not implemented here.

## Compatibility fixes and evidence

- Optional metadata: aligned absent-metadata entries instead of indexing `None`.
- Local data: construct the `audio` path column explicitly, avoiding JSON-only folder discovery. Both splits are decoded before model preparation.
- Native Transformers DAC: `bandwidth=null`; select the decoder's quantizer count and adapt `[batch, books, time]` to the trainer's `[frames, batch, books, time]`. Codec weights/code values are unchanged.
- Checkpoint reload, finite waveform checks, resumable hash-verified generation, and review-audio hash checks.
- The pinned vendor source remains clean. Our versioned wrapper is recorded in `source_pins.json`.

Reference APIs: [Datasets 2.21 audio loading](https://huggingface.co/docs/datasets/v2.21.0/en/audio_load), [Transformers 4.46.1 native DAC](https://github.com/huggingface/transformers/blob/v4.46.1/src/transformers/models/dac/modeling_dac.py).
