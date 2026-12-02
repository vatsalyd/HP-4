#!/bin/bash
# Master training orchestrator for OmniVoice:
#   1. Runs Stage 0 Tokenization (train_37h.jsonl -> tokens/train)
#   2. Launches GPU 0 (LoRA) and GPU 1 (Full FT) concurrently in tmux
#   3. Monitors completion and automatically exports all 3 standalone models
set -euo pipefail

HP4_DIR="/home/techmeet/HP-4"
cd "${HP4_DIR}"

echo "=========================================================="
echo " OmniVoice Fine-Tuning Orchestrator (Team 9984)"
echo " Started at: $(date)"
echo "=========================================================="

# Check prerequisites
if [ ! -f "data/omnivoice_37h/train_37h.jsonl" ]; then
    echo "ERROR: data/omnivoice_37h/train_37h.jsonl not found!"
    exit 1
fi
if [ ! -f "data/omnivoice_37h/tokens/dev/data.lst" ]; then
    echo "ERROR: dev tokens not found! Run dev tokenization first."
    exit 1
fi

# Step 1: Tokenize train dataset if data.lst does not exist
if [ ! -f "data/omnivoice_37h/tokens/train/data.lst" ]; then
    echo ">>> Step 1: Tokenizing 36.7h train dataset (22,355 clips)..."
    bash scripts/training/run_stage0_tokenize_train.sh
else
    echo ">>> Step 1: Train tokens already exist at data/omnivoice_37h/tokens/train/data.lst. Skipping tokenization."
fi

# Step 2: Launch Dual GPU Fine-Tuning
echo ">>> Step 2: Launching Dual GPU Fine-Tuning (GPU 0: LoRA, GPU 1: Full FT)..."
bash scripts/training/launch_dual_training.sh

# Step 3: Wait for both tmux sessions to finish
echo ">>> Step 3: Waiting for training runs to complete 5000 steps..."
sleep 15
while tmux has-session -t ft_lora_gpu0 2>/dev/null || tmux has-session -t ft_full_gpu1 2>/dev/null; do
    sleep 10
done

echo ">>> Step 4: Both training runs finished! Automatically exporting 3 standalone models..."
bash scripts/training/export_standalone_models.sh

echo "=========================================================="
echo ">>> ALL WORK COMPLETED SUCCESSFULLY AT $(date)!"
echo "=========================================================="
