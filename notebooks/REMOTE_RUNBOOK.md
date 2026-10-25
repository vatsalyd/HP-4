# Ordered commands: clone and run Part 1 baselines on RTX 3060 12 GB

The two artifacts are the **complete prescribed precision-baseline CSV** and the **baseline-data TTS checkpoint**. The TTS checkpoint is the training stage of the voice-gain baseline; the formal voice result also needs your identical Part 2 enrollment/conversion backend. These commands do not implement that converter or claim official CMOS scores.

Default: **full eligible pool**, not 300 pairs. For the full-data control no training pairs are held out. The optional 300-pair development path is listed separately at the end.

## 0. Publish this prepared code from your CURRENT Windows PC

The configured remote is `https://github.com/vatsalyd/HP-4.git`, branch `main`. The remote had no refs when checked during preparation. The files are staged, but the automated commit could not finish because your existing `commit.gpgsign=true` setting requires local signing access. That setting was preserved and the waiting attempt was stopped. Run these on your Windows PC, complete your normal GPG unlock if prompted, then clone on SSH:

```powershell
cd D:\projects\HP-4
git status --short
git add -- .gitignore .gitattributes notebooks
git commit -m "Add SSH workflows for Maithili baseline data and 12GB TTS training"
git push -u origin main
```

Only the runnable code and instructions are selected here. Existing PDFs/specs remain untouched. There is no need to upload datasets, checkpoints, tokens or environments to Git. Do not force-push to resolve an unexpected remote-history conflict.

## 1. SSH into the GPU PC and clone

Replace `USER` and `HOST` with your actual SSH login; those details are unknown here.

```bash
ssh USER@HOST
git clone https://github.com/vatsalyd/HP-4.git
cd HP-4
git rev-parse HEAD
nvidia-smi
df -h .
free -h
```

If you already cloned it, use `cd HP-4` and `git pull --ff-only origin main` instead of a second clone. If the GitHub repository is private, authenticate Git using your existing approved method.

The server needs Python 3.10 or 3.11 with `venv`, Git and an NVIDIA driver compatible with the CUDA 12.1 PyTorch wheels. The RTX 3060 supports this wheel architecture. The setup script does not replace the NVIDIA driver or system Python. WAV reading needs a working SoundFile/libsndfile installation; `ffmpeg` is useful for the wider audio stack. Ask the administrator for missing system tools if needed.

The full pinned source is approximately **53.1 GB compressed**. Retained original audio, download caches, base weights and saved checkpoints take additional space. Prefer roughly **100 GB free** for the workflow; this is a capacity estimate, not an exact measured disk requirement. Host RAM and actual audio lengths also affect whether the run succeeds.

For a long run, use your server's existing `tmux`/`screen` if available. For example `tmux new -s rime-baselines`, then `cd ~/HP-4` inside it. Detach with Ctrl-B then D; reconnect with `tmux attach -t rime-baselines`. Do not assume closing an ordinary SSH terminal leaves training running.

## 2. Install ON THE REMOTE SERVER

From the cloned `HP-4` root:

```bash
bash notebooks/setup_server.sh
source notebooks/.venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/.cache/huggingface"
mkdir -p artifacts
python -c "import torch; print(torch.__version__); print(torch.cuda.get_device_name(0))"
python -B -m unittest discover -s notebooks -p test_contracts.py -v
```

The script finds Python 3.10 or 3.11. If yours is installed at a custom path, the equivalent first command is:

```bash
PYTHON_BIN=/absolute/path/to/python3.11 bash notebooks/setup_server.sh
```

The GPU index must match your allocation. This workflow deliberately exposes exactly one GPU. No Jupyter session is needed for the commands below.

## 3. Approve dataset/model access and authenticate

In your browser, accept access to both repositories under the account your read token belongs to:

- https://huggingface.co/datasets/ARTPARK-IISc/Vaani
- https://huggingface.co/ai4bharat/indic-parler-tts-pretrained

In the **remote Bash terminal**, read the token without putting its value in shell history:

```bash
read -rsp 'Hugging Face read token: ' HF_TOKEN
export HF_TOKEN
printf '\n'
```

Never paste the token into a script or configuration file. It is inherited by the training/generation subprocesses but is not written to their configuration JSON. If you skip this step, data/training commands ask through a hidden prompt. Re-enter it after starting a fresh shell if needed.

## 4. Generate baseline 1: complete prescribed CSV

```bash
python -u notebooks/rime_cli.py build-baseline \
  --output artifacts/part1_maithili_full \
  --review-pairs 200
```

This scans the exact pinned Maithili shards, starts from non-empty transcripts, applies the prescribed exclusions/cleaning and keeps each remaining original audio once. It does not add ASR corrections, language filtering, spelling normalization or duration trimming.

Outputs:

```text
artifacts/part1_maithili_full/
  baseline_pipeline_manifest.csv
  baseline_pipeline_manifest.summary.json
  baseline_pipeline_manifest.csv.audit.csv
  source.json
  audio/original/...
  pair_review/reviewer_A.csv
  pair_review/reviewer_B.csv
  pair_review/selection.json
```

Inspect completion:

```bash
python -c "import json; p='artifacts/part1_maithili_full/baseline_pipeline_manifest.summary.json'; s=json.load(open(p)); print({k:s[k] for k in ['usable_as_complete_baseline_manifest','scanned_source_rows','retained_pairs','retained_hours','speakers','manifest_sha256']}); assert s['usable_as_complete_baseline_manifest']"
```

If interrupted, rerun the same build command. A completed manifest is hash-checked and reused. An incomplete scan restarts source iteration and reuses verified original-audio files already written; it is not a resume from a saved source-row offset. Errors are not quietly counted as discarded examples.

## 5. Generate baseline 2's TTS checkpoint: all baseline pairs

```bash
python -u notebooks/rime_cli.py train-baseline \
  --manifest artifacts/part1_maithili_full/baseline_pipeline_manifest.csv \
  --run-dir artifacts/baseline_tts_3060_v1 \
  --epochs 1 \
  --train-last-layers 2
```

The command downloads/installs the pinned official Parler implementation on the server. It verifies that the manifest is complete and unmodified. All its eligible pairs are in `train_population.csv`; none are removed for a development split.

The RTX 3060 recipe trains only the final two decoder layers, final decoder normalization and audio-output heads. Other parameters are frozen. It uses batch 1, accumulation 8, SDPA and non-reentrant gradient checkpointing. It records the exact trainable parameters and verifies an actual finite nonzero gradient during training. This is a memory-conscious initial recipe, not a promise of best quality or a completed 12 GB runtime validation.

`--epochs 1` computes enough optimizer steps for one pass through the training population. It is not a fixed 100-step cap. The small validation split overlaps training and is explicitly labelled **training monitor, not held-out performance**; the upstream codec-saving procedure expects an evaluation split. Do not report that loss as a development voice score.

Important outputs:

```text
artifacts/baseline_tts_3060_v1/
  model/                       # trained ordinary Parler model/tokenizer
  train_population.csv
  validation_population.csv   # training-monitor subset, not held-out
  data_recipe.json
  source_pins.json
  train_config.json
  training_policy.json
  trainable_parameters.json
  gradient_check.json
  training_completed.json     # final weight hashes and actual step budget
  loss_diagnostic.json
  hardware.json
  installed_packages.txt
  preprocess.log
  train.log
  *.timing.json               # includes failed/retried subprocess invocations
```

Verify completion:

```bash
python -c "import json; p='artifacts/baseline_tts_3060_v1/training_completed.json'; s=json.load(open(p)); print(s); assert s['full_baseline_data']"
```

If interrupted, activate the same environment, restore `HF_TOKEN`/`CUDA_VISIBLE_DEVICES`/`HF_HOME`, and rerun the **unchanged** training command. It reuses checked codec labels and resumes official training checkpoints. A partial codec-dataset save without `dataset_dict.json` produces an explicit error for inspection rather than trusting a broken cache.

Change `RUN_DIR` for a different seed, learning rate, layer count, data population or step budget. If 12 GB still runs out of memory, inspect the failing phase. Do not silently remove long clips from the complete baseline. A new run with `--train-last-layers 1` can reduce training-state memory further, but changes the recipe and must be matched in the improved-data comparison; it may not solve an OOM during codec encoding or an individual long sequence.

**Matched comparison later:** save the actual `steps` from `training_completed.json` and use exactly that many steps in the improved-data recipe, along with all other settings. Independently using one epoch on two differently sized datasets would give different numbers of steps and would violate the controlled-comparison requirement. The current `train-baseline` entry point intentionally accepts only the complete prescribed baseline; adding the improved-data system is separate work.

## 6. Get the first real baseline-pair development score

Training can finish before or after this independent review. Two native Maithili listeners each inspect the same sampled pairs once, independently, and fill their own sheet under:

```text
artifacts/part1_maithili_full/pair_review/reviewer_A.csv
artifacts/part1_maithili_full/pair_review/reviewer_B.csv
```

For every row enter 1/0 in `audio_clean`, `words_match`, `language_maithili`. Paths are relative to `artifacts/part1_maithili_full`. Ignore tags and accept documented spellings. Hindi/English words inside valid Maithili speech are allowed. Do not edit the reference text/audio columns or the baseline manifest. Use the notebook's playback cell or an audio player to listen.

After **both sheets are fully filled**, run:

```bash
python notebooks/rime_cli.py score-pairs \
  --manifest artifacts/part1_maithili_full/baseline_pipeline_manifest.csv
```

Result:

```text
artifacts/part1_maithili_full/pair_review/dev_pair_precision.json
```

This is a real first development precision score, with sample size and manifest hash. Blanks are rejected. It is not the official later seed/sample; official scoring has its fixed denominator of 200.

## 7. Generate TTS development audio on separate unseen text

Create a blank eight-sentence template:

```bash
python notebooks/rime_cli.py dev-text-template \
  --output artifacts/dev_sentences.csv \
  --count 8
nano artifacts/dev_sentences.csv
```

In the editor, fill each `text` cell with a native-checked Maithili sentence; preserve the header and IDs. Quote a CSV field if the sentence contains commas. Use native words in Devanagari and English words in Latin. Use fresh development text, **not exact training transcripts and not your team's 100 contributed official held-out sentences**. `nano` can be replaced with your preferred editor.

Generate:

```bash
python -u notebooks/rime_cli.py generate-baseline \
  --run-dir artifacts/baseline_tts_3060_v1 \
  --sentences artifacts/dev_sentences.csv
```

Outputs are the baseline's spoken audio under `samples/baseline_tts/` and blinded listening files under `tts_review/`.

## 8. Get the first native TTS listening diagnostics

Give each of two independent native listeners only their `reviewer_A.csv` / `reviewer_B.csv` and `tts_review/audio/` from:

```text
artifacts/baseline_tts_3060_v1/tts_review/
```

Keep `private_key.csv` and the expected sentences hidden. They type the words they actually heard in `heard_transcript`, or `[UNINTELLIGIBLE]` when nothing can be recovered, then fill `intelligible` and `natural` with 1/0. Every row must be completed.

After both sheets are filled:

```bash
python notebooks/rime_cli.py score-tts \
  --run-dir artifacts/baseline_tts_3060_v1
```

Result:

```text
artifacts/baseline_tts_3060_v1/tts_review/dev_tts_scores.json
```

This reports raw native transcription CER, exact-transcript rate, intelligibility and binary naturalness rates. Spelling variants affect raw CER, which can exceed 1. These are internal first diagnostics, not official voice CMOS or identity points. Formal voice-gain evaluation additionally needs the exact same Part 2 converter/enrollment backend as your final system and matched subsequent training.

## Optional: fast pilot instead of the complete baseline

Run these only if you intentionally want a separately labelled early development experiment:

```bash
python -u notebooks/rime_cli.py build-baseline \
  --output artifacts/part1_maithili_pilot \
  --dev-pairs 300

python -u notebooks/rime_cli.py train-dev \
  --manifest artifacts/part1_maithili_pilot/dev_baseline_pipeline_manifest.csv \
  --run-dir artifacts/tts_pilot_3060_v1 \
  --max-steps 100 \
  --train-last-layers 2
```

The 300 pairs are an explicitly biased prefix pilot; `train-dev` holds out speakers. Report subset selection, actual counts and steps honestly. This does not replace the complete prescribed baseline. If too few speakers appear, increase the pilot size in a new data directory.

## Optional: notebooks over SSH

The notebooks call the same command-line implementation; do not launch a second training job while the CLI job is running.

On the server, with the same activated environment and environment variables:

```bash
python -m jupyterlab --no-browser --ip=127.0.0.1 --port=8888
```

From a second local terminal:

```bash
ssh -N -L 8888:127.0.0.1:8888 USER@HOST
```

Open the localhost URL printed by Jupyter, using the environment's Python kernel. No notebook installation or execution is needed on your Windows PC.

## If something fails

- **401/403:** confirm access to both gated repositories on the token's account.
- **No Python 3.10/3.11 or `venv`:** provide a supported interpreter through `PYTHON_BIN`; do not replace system Python.
- **No CUDA:** inspect the driver, GPU allocation and matching PyTorch environment before training.
- **Annotation/conflicting duplicate/context-length failure:** inspect the exact flagged item; do not silently change the prescribed baseline population.
- **No finite nonzero gradient or missing final weights:** the command fails; do not report a successful trained baseline.
- **Native labels missing:** scoring waits for real review. There is no honest automatic substitute in this workflow.

The local preparation checked source/contract/syntax behavior without installing dependencies or running GPU training. The first actual server run is still required to validate access, CUDA memory, runtime and output quality.
