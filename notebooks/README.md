# Rime Part 1: CSV baseline and baseline-data TTS control

**Start with [REMOTE_RUNBOOK.md](REMOTE_RUNBOOK.md).** It gives the ordered Git, SSH, installation, data, training and scoring commands for your **RTX 3060 12 GB** server. Jupyter is optional.

## The two outputs

1. **Precision baseline:** the complete `baseline_pipeline_manifest.csv`, original audio, hashes, prescribed cleaning and two native-review sheets. No ASR changes the transcripts.
2. **Baseline-data TTS control:** Indic Parler-TTS Pretrained adapted on every pair in that complete manifest. This is the TTS stage of the voice-gain baseline. The formal voice-gain comparison additionally requires the same Part 2 enrollment/conversion backend as the improved system, with all other training and inference choices matched. Seed-VC and official CMOS evaluation are not implemented here.

The default commands no longer stop at 300 pairs or hold out 20% of the complete baseline training population. Explicit pilot/development commands remain available in the runbook.

## Files

| File | Purpose |
|---|---|
| `rime_cli.py` | SSH commands for building, training, generation and native-review scoring |
| `setup_server.sh` | Installs dependencies only when you run it on the remote Linux server |
| `train_12gb.py` | Wraps the pinned official trainer with a small trainable parameter set |
| `rime_dev.py` | Prescribed cleaning, manifests, data membership and scoring helpers |
| `synthesize_dev.py` | Generates the TTS development recordings |
| `requirements-data.txt`, `requirements-train.txt` | Pinned core data/audio/training dependencies |
| `01_Maithili_Baseline_CSV_and_Dev_Score.ipynb` | Notebook frontend for the same CSV/scoring commands |
| `02_Indic_Parler_Training_and_Dev_Scores.ipynb` | Notebook frontend for the same 12 GB training recipe |
| `test_contracts.py` | Dependency-free tests; no model/data download or training |
| `build_notebooks.py` | Maintainer utility to regenerate notebook files |

Keep the whole folder together when cloning. Generated data, weights, environments, cache, vendor source and credentials are excluded from Git.

## Training choices for 12 GB

Only the final **two decoder layers, final decoder layer norm and audio-output heads** are trainable. The text encoder, codec, prompt embeddings and other decoder layers are frozen. It uses microbatch 1, accumulation 8, SDPA attention and non-reentrant gradient checkpointing. It saves an ordinary complete Parler checkpoint, not a separate LoRA adapter. This reduces training memory but also limits which weights can adapt; quality must be measured. It is not claimed to be the best-performing recipe or guaranteed to fit every sequence on the card before the actual GPU run.

The full-data command defaults to one complete pass worth of optimizer steps. No fixed 100-step limit is silently applied. You can explicitly set `--max-steps`; that budget is recorded and must match the improved-data control. More training is an experiment, not an assumed improvement.

## What the scores mean

- **Native pair precision:** actual audio/text/language judgements from two native listeners. It does not require training. The internal dev sample uses its actual reviewed count; the official later precision test uses the organisers' seed and a fixed denominator of 200.
- **TTS development listening:** independently supplied unseen text, raw native transcription CER, exact-transcript rate and binary intelligibility/naturalness judgements. These are internal diagnostics, not the official enrolled-speaker voice score or comparative CMOS.
- **Loss:** in full-baseline mode, this is a training-monitor loss with deliberate train overlap, not a held-out score. In separate `train-dev` mode, it uses held-out speakers. Neither is PS voice points.

No native labels or measured scores are prefilled. The default complete baseline includes every eligible pair after the PS's fixed exclusions; uncertainty is not silently turned into a new filter. Ambiguous annotation, conflicting duplicate text or invalid audio causes an explicit failure for inspection.

## Verification and limits

The dependency-free tests cover prescribed cleaning, original-byte preservation, deduplication, full-scan checks, listener averaging/missing labels, complete training membership, speaker-disjoint pilot splits, CLI defaults and trainable-layer selection. Python/notebook syntax and shell syntax are checked separately. No dependencies remain installed locally for this task. Gated Vaani/model access, CUDA execution, gradients on the actual model, GPU memory and end-to-end training must be verified on your server. The training wrapper records an actual finite nonzero gradient check when it runs.

Main rule authority: local `InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf`, Part 1, pp. 4–6. The frozen submission draft remains unchanged.

Primary technical references:

- [Pinned Vaani Maithili pool](https://huggingface.co/datasets/ARTPARK-IISc/Vaani/tree/9e6ed4f94f7060e633cbc500480623ae7521522c/audio/Maithili).
- [Indic Parler-TTS Pretrained](https://huggingface.co/ai4bharat/indic-parler-tts-pretrained) and [pinned checkpoint](https://huggingface.co/ai4bharat/indic-parler-tts-pretrained/tree/faa38664b5cd23884dfa2a80ecd36a8c10f606e1).
- [Official pinned Parler-TTS training code](https://github.com/huggingface/parler-tts/tree/d108732cd57788ec86bc857d99a6cabd66663d68/training) and [decoder structure used by the wrapper](https://github.com/huggingface/parler-tts/blob/d108732cd57788ec86bc857d99a6cabd66663d68/parler_tts/modeling_parler_tts.py).
- [PyTorch CUDA installation commands](https://pytorch.org/get-started/previous-versions/).
