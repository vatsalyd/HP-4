#!/bin/bash
# Launch Dual OmniVoice Fine-Tuning:
#   GPU 0 -> LoRA fine-tuning (r=16, alpha=32, lr=1e-4) -> exp/omnivoice_lora
#   GPU 1 -> Full fine-tuning (lr=1e-5) -> exp/omnivoice_full

set -euo pipefail

HP4_DIR="/home/techmeet/HP-4"
VENV="/home/techmeet/omnivoice_cand/.venv"
SRC="/home/techmeet/omnivoice_cand/src"

DATA_CFG="${HP4_DIR}/configs/omnivoice/data_config_37h.json"
LORA_CFG="${HP4_DIR}/configs/omnivoice/cfg_lora_gpu0.json"
FULL_CFG="${HP4_DIR}/configs/omnivoice/cfg_full_gpu1.json"

LORA_OUT="${HP4_DIR}/exp/omnivoice_lora"
FULL_OUT="${HP4_DIR}/exp/omnivoice_full"

mkdir -p "${LORA_OUT}" "${FULL_OUT}"

export PYTHONPATH="${SRC}:${PYTHONPATH:-}"

echo "=========================================================="
echo "Starting OmniVoice Dual Fine-Tuning on 2x Tesla V100 32GB"
echo "  GPU 0: LoRA fine-tuning (r=16, alpha=32, lr=1e-4)"
echo "  GPU 1: Full fine-tuning (lr=1e-5)"
echo "  Dataset: 22,355 train clips (36.7h), 200 dev clips (0.35h)"
echo "=========================================================="

# Check if tmux sessions already exist
tmux kill-session -t ft_lora_gpu0 2>/dev/null || true
tmux kill-session -t ft_full_gpu1 2>/dev/null || true

# 1. Launch GPU 0 LoRA
echo "[$(date)] Launching LoRA fine-tuning on GPU 0 (tmux: ft_lora_gpu0)..."
tmux new-session -d -s ft_lora_gpu0 \
    "bash -c 'export PYTHONPATH=\"${SRC}:${PYTHONPATH:-}\"; \
     CUDA_VISIBLE_DEVICES=0 \"${VENV}/bin/python\" -m accelerate.commands.launch --num_processes 1 \
     -m omnivoice.cli.train \
     --train_config \"${LORA_CFG}\" \
     --data_config \"${DATA_CFG}\" \
     --output_dir \"${LORA_OUT}\" 2>&1 | tee \"${LORA_OUT}/training.log\"'"

# 2. Launch GPU 1 Full Fine-Tuning
echo "[$(date)] Launching Full fine-tuning on GPU 1 (tmux: ft_full_gpu1)..."
tmux new-session -d -s ft_full_gpu1 \
    "bash -c 'export PYTHONPATH=\"${SRC}:${PYTHONPATH:-}\"; \
     CUDA_VISIBLE_DEVICES=1 \"${VENV}/bin/python\" -m accelerate.commands.launch --num_processes 1 \
     -m omnivoice.cli.train \
     --train_config \"${FULL_CFG}\" \
     --data_config \"${DATA_CFG}\" \
     --output_dir \"${FULL_OUT}\" 2>&1 | tee \"${FULL_OUT}/training.log\"'"

echo "Dual training launched successfully!"
echo "  Monitor GPU 0 (LoRA): tmux attach -t ft_lora_gpu0  (or tail -f ${LORA_OUT}/training.log)"
echo "  Monitor GPU 1 (Full): tmux attach -t ft_full_gpu1  (or tail -f ${FULL_OUT}/training.log)"
