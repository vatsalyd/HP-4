# Part 1 second baseline: TTS training

This is the training stage of the **Part 1 voice-gain control**. It uses the complete prescribed baseline manifest already built: **10,031 pairs, 18.437197 hours and 927 speakers**. The data-only `rime_cli.py` remains separate. Training can begin without enrollment recordings or development-sentence inputs.

The preserved model is `ai4bharat/indic-parler-tts-pretrained`, adapted on the complete baseline manifest using the final two decoder layers, final normalization and output heads. Batch size 1, accumulation 8, SDPA and non-reentrant checkpointing are intended to reduce memory for the RTX 3060 12 GB; actual GPU execution and quality remain to be verified. This is partial fine-tuning, not LoRA or full-model fine-tuning.

## 1. Prepare the remote environment

Publish the changed notebook/scripts from your Windows copy, then pull on SSH. The commands below run only on the remote server, from `~/HP-4`. Existing environments and caches are reused.

```bash
git pull --ff-only origin main
source notebooks/.venv/bin/activate
bash notebooks/setup_server.sh train
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/.cache/huggingface"
python -c "import torch; print(torch.__version__); print(torch.cuda.get_device_name(0))"
```

Accept access to [Indic Parler-TTS Pretrained](https://huggingface.co/ai4bharat/indic-parler-tts-pretrained) using the same account as your token. That is separate from Vaani access. Fine-grained tokens need access to public gated repositories. The training CLI prompts for a hidden token when `HF_TOKEN` is absent; do not put token values in source or shell history.

The starting checkpoint is exactly the script pin: `ai4bharat/indic-parler-tts-pretrained` at `faa38664b5cd23884dfa2a80ecd36a8c10f606e1`. Model/tokenizer downloads use one worker and retries for temporary connection failures. Download and configuration preparation do not establish that GPU training fits.

## 2. Optional preparation check before the long run

```bash
python -u notebooks/rime_training_cli.py train-baseline \
  --manifest artifacts/part1_maithili_full/baseline_pipeline_manifest.csv \
  --run-dir artifacts/baseline_tts_3060_v1 \
  --epochs 1 \
  --train-last-layers 2 \
  --prepare-only
```

This verifies the complete input manifest and audio hashes, downloads the pinned model/tokenizers, creates the exact full-data population and writes `preparation.json`, `train_config.json`, `training_policy.json`, `source_pins.json` and hardware/package records. Check that `training_pairs` is **10031**, `training_speakers` is **927** and `optimizer_steps` is **1254**. It stops before codec encoding and model training. It does not load the full model for a forward/backward pass or prove GPU fit.

## 3. Start training

Use your existing `tmux`/`screen` if available so an SSH disconnect does not end the process. Run the same configuration without the preparation-only flag:

```bash

python -u notebooks/rime_training_cli.py train-baseline \
  --manifest artifacts/part1_maithili_full/baseline_pipeline_manifest.csv \
  --run-dir artifacts/baseline_tts_3060_v1 \
  --epochs 1 \
  --train-last-layers 2
```

The command encodes all original recordings through the frozen audio codec and partially fine-tunes the TTS. Its exact source pins, data membership, parameter selection, hardware, loss, retry times, finite nonzero gradient check and final weight hashes are saved. Reuse an unchanged command to resume; changed source/data/recipe pins require a new run directory. Full training includes every pair in the complete baseline. A small overlapping training-monitor split exists for upstream preprocessing and is not held-out quality.

On success, the trained checkpoint is `artifacts/baseline_tts_3060_v1/model/`, with `training_completed.json`, `trainable_parameters.json`, `gradient_check.json` and logs beside it. No success is claimed until the actual run produces these. No training-time estimate or guaranteed fit on 12 GB is assumed.

### Retry after the optional-metadata loader error

If preprocessing failed with `TypeError: 'NoneType' object is not subscriptable` at
`metadata_dataset_names[i]`, pull the updated scripts. The pinned upstream loader
does not handle its own absent-metadata default. Our wrapper now passes one absent
metadata entry per dataset, using the transcripts/descriptions already in the audio
folder. The pinned vendor checkout and baseline population are not modified.

Because the wrapper hash changed, preserve the failed run and use a new directory:

```bash
python -u notebooks/rime_training_cli.py train-baseline \
  --manifest artifacts/part1_maithili_full/baseline_pipeline_manifest.csv \
  --run-dir artifacts/baseline_tts_3060_v2 \
  --epochs 1 \
  --train-last-layers 2
```

Keep the same `HF_HOME` as the first attempt to reuse downloaded model weights.
Read completion records and model files under `baseline_tts_3060_v2` for this retry.
The failed attempt and its elapsed time remain part of the compute record.

### Retry after a missing-audio-column CastError

Folder auto-discovery can load `metadata.jsonl` as an ordinary JSON dataset,
leaving only `file_name`, `text`, `text_description` and `id`. The trainer then
fails while casting a nonexistent `audio` column. Both the CLI and trainer now
build an explicit path column and cast that existing column to `datasets.Audio`,
without folder discovery. Original audio files, transcripts and membership remain
the same. No additional packages are needed.

After publishing/pulling this fix, check the already prepared failed run on CPU:

```bash
python -u notebooks/rime_training_cli.py check-training-data \
  --run-dir artifacts/baseline_tts_3060_v2
```

Expect `Audio data preflight passed`, 10,031 train pairs, 32 validation pairs,
and `first_clip_decoded: true` at 44,100 Hz for both splits. This does not load model
weights, use CUDA, or prove GPU training fit. Do not proceed if this check fails.

For the user's minimal complete-data recipe, use one trainable decoder layer and
a new run directory because the helper/wrapper hashes changed:

```bash
python -u notebooks/rime_training_cli.py train-baseline \
  --manifest artifacts/part1_maithili_full/baseline_pipeline_manifest.csv \
  --run-dir artifacts/baseline_tts_3060_minimal_v3 \
  --epochs 1 \
  --train-last-layers 1
```

This still encodes the complete data and budgets 1,254 optimizer updates with
microbatch 1 / accumulation 8. A one-layer configuration reduces trainable work;
it does not establish a particular run duration. Match the selected recipe in the
later improved-data control. Keep the same `HF_HOME` to reuse model downloads.

## Later evaluation

Development speech generation remains available through `rime_training_cli.py dev-text-template`, `generate-baseline` and `score-tts`; notebook 02 shows the workflow. Use separate native-checked dev text, never your 100 official held-out contributions. These listening diagnostics are not official CMOS/identity points.

For the formal voice-gain control, apply the same Part 2 enrollment/conversion backend and matched later training as the improved-data system. Match actual optimizer steps across the data controls; one epoch on differently sized datasets would not match steps. The separate conversion backend and official voice evaluation are not implemented here.
