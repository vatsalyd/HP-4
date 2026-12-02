# Part 3 Labeller_v4 on the cluster (2 × V100 32 GB)

Task: P3-03 / P3-05, hypothesis H3b. Code: [src/rime/part3_reader/labeller/](../src/rime/part3_reader/labeller/) (faithful port of the HP4 workspace; the step-by-step method is in its [TRAINING_GUIDE.md](../src/rime/part3_reader/labeller/TRAINING_GUIDE.md)). Config: [configs/part3_reader/labeller_v4.json](../configs/part3_reader/labeller_v4.json). The user runs every SSH step.

Labeller_v4 (MuRIL + char-CNN + CRF, 11 labels) replaces the fine-tuned MixLID of the mid-term plan as the H3b token tagger (user approval, 2 December 2026). Off-the-shelf MixLID stays the comparison arm.

## What runs where

| Step | Work | Hardware | Parallel |
|---|---|---|---|
| 1 | Qwen3-14B writes 10,000 Hindi + 10,000 Tamil replies | Ollama, one server per GPU | 16 shards (2 languages × 4 sectors × 2 parts), 4 requests at once per server |
| 3, 8 | Ambiguous-word and English-sense sentences | Ollama | step 3 on GPU 0 and step 8 on GPU 1 at the same time |
| 2, 2b, 4, 5, 7, 10 | First labels, auto-fix, relabel, crops, formats, final file | CPU, minutes | - |
| 6, 9, 11 | Labeller_v2, label esense, Labeller_v4 | one GPU (`TRAIN_GPU`), Qwen unloaded first | single-GPU trainer |

Step 1 merges its shards deterministically, renumbers ids per sector (the old serial trial file had repeated ids), drops cross-shard duplicates and **drops any reply equal to a contributed Part 3 test reply**. It writes `data/messy_v5_manifest.json` with the model, the Ollama digest of the server actually used, seeds and per-shard counts. Record that digest in the report (Part 3 rule: freeze and report every LLM that generates training data).

## Time estimate (not measured on the cluster)

The only measurements are from the RTX 5060 laptop: Qwen at ~8 tokens/s (35 % CPU) ≈ 200 replies/hour; training 0.14–0.15 s per step. The V100 figures below are estimates from V100 bandwidth and typical Ollama throughput for a 14B Q4 model run entirely on the GPU. **Replace them with the rows/hour the shard logs show in the first 15 minutes.**

| Phase | Both GPUs free | GPUs shared with the jobs now on them |
|---|---|---|
| Step 1, 20,000 replies (≈ 2,500–3,000 replies/h per GPU) | ≈ 3.5–4.5 h | ≈ 6–10 h |
| Step 1, 2,500 per language (the mid-term plan size) | ≈ 1 h | ≈ 1.5–2.5 h |
| Steps 3 + 8 (side by side) | ≈ 20–40 min | ≈ 40–60 min |
| CPU steps | ≈ 5–10 min | same |
| Labeller_v2 (24k rows, 5 epochs) | ≈ 15–25 min | ≈ 30–45 min |
| Labeller_v4 (35k rows, 5 epochs) | ≈ 25–35 min | ≈ 45–60 min |
| **Total, full size** | **≈ 5–6.5 h** | **≈ 8–13 h** |

Qwen is the bottleneck; training is not. On 2 December both V100s already held 11.6 GB and 13.6 GB for `hp4_build/ft/venv/bin/python` processes, with GPU 0 at 100 % use. Qwen (~12 GB with 4 parallel requests) fits beside them, but shares compute.

## Before you start

1. **Disk.** `df -h` on 2 December showed `/` at 100 % (0 bytes free) and `/dev/shm` at 98 %. Ollama needs ≈ 10 GB for `qwen3:14b`, and the run folder needs ≈ 3 GB (data + two 1 GB labeller folders). The launcher refuses to start with less than 2 GB free. Free space first, or point `OLLAMA_MODELS` and `WORK` to a disk that has it.
2. **GPUs.** Decide whether the `hp4_build/ft` jobs keep running. Stopping them roughly halves the time.
3. **Ollama + model.** `ollama --version` and `ollama list` must show `qwen3:14b`. Installing Ollama or pulling the model is a download and needs authorisation. Use the same digest as the original data (`bdbd181c33f2`) where possible.
4. **Python env** with CUDA torch, transformers, pytorch-crf and english-words ([environments/reader/labeller_v4_requirements.txt](../environments/reader/labeller_v4_requirements.txt)). MuRIL must be in the Hugging Face cache, or the run needs network for it once.

## Run

```bash
cd ~/HP-4 && git pull
tmux new -s p3lab
GPUS=0,1 PARALLEL=4 N_PER_LANG=10000 TRAIN=1 TRAIN_GPU=1 \
  bash scripts/training/part3_labeller_cluster.sh 2>&1 | tee runs/p3_labeller.log
```

The run folder is `runs/part3_reader/labeller_v4/`. Every step skips work that is already done, so if the run stops, the same command resumes it. Progress:

```bash
wc -l runs/part3_reader/labeller_v4/data/shards/*.jsonl | tail -1     # replies so far (both languages)
tail -f runs/part3_reader/labeller_v4/data/shards/logs/hi_banking_p0.log
watch -n 5 nvidia-smi
```

Quick check run (about 1 h): `N_PER_LANG=500 AMBIG_ROUNDS=1 ESENSE_PER_WORD=10 TRAIN=1`, with `WORK=$PWD/runs/part3_reader/labeller_v4_smoke` so that the full run starts clean.

## Send back

- `data/messy_v5_manifest.json`, `data_sha256.txt`, `review_v5_hi.txt`, `review_v5_ta.txt`
- `Labeller_v4/train.log` and `Labeller_v4/config.json` (not the weights), `gpus_at_start.csv`
- wall-clock time per step from the `=== step (time)` lines and the GPU type, for the GPU-hours report

## Not covered yet

- The gold pairs (`create_gold_labels_finetuned_v4.py`) need the fine-tuned IndicXlit CT2 model and the newest `reranker/` (with `FINAL_VOWEL_GUARD`). Neither is in the repo. Without them, Hindi words stay Roman.
- `dev_ambig.jsonl` (the ambiguous-word dev set) is not in the repo. Step 4 then filters nothing against it, and `eval_labeller.py` has no default data.
- The labeller's 0.9982 validation accuracy is from the original server run, on a 5 % split of its own synthetic data. It is not an H3b result.
