# Optional later TTS workflow

This is preserved for later and is **not part of the current baseline-data/first-precision task**. The main `rime_cli.py` has no training or voice-generation commands.

The preserved model is `ai4bharat/indic-parler-tts-pretrained`, adapted on the complete baseline manifest using the final two decoder layers, final normalization and output heads. Batch size 1, accumulation 8, SDPA and non-reentrant checkpointing are intended to reduce memory for the RTX 3060 12 GB; actual GPU execution and quality remain to be verified. This is partial fine-tuning, not LoRA or full-model fine-tuning.

When you explicitly return to training, on the remote server:

```bash
bash notebooks/setup_server.sh train
source notebooks/.venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/.cache/huggingface"

python -u notebooks/rime_training_cli.py train-baseline \
  --manifest artifacts/part1_maithili_full/baseline_pipeline_manifest.csv \
  --run-dir artifacts/baseline_tts_3060_v1 \
  --epochs 1 \
  --train-last-layers 2
```

The checkpoint requires access to the model repository in addition to Vaani. Its exact source pins, data membership, parameter selection, hardware, loss, retry times, finite nonzero gradient check and final weight hashes are saved. Reuse an unchanged command to resume; changed source/data/recipe pins require a new run directory. Full training includes every pair in the complete baseline. A small overlapping training-monitor split exists for upstream preprocessing and is not held-out quality.

Development speech generation remains available through `rime_training_cli.py dev-text-template`, `generate-baseline` and `score-tts`; notebook 02 shows the workflow. Use separate native-checked dev text, never your 100 official held-out contributions. These listening diagnostics are not official CMOS/identity points.

For the formal voice-gain control, apply the same Part 2 enrollment/conversion backend and matched later training as the improved-data system. Match actual optimizer steps across the data controls; one epoch on differently sized datasets would not match steps. The separate conversion backend and official voice evaluation are not implemented here.
