#!/bin/bash
# Export 3 Standalone, Independently Usable Models:
#   1. Base OmniVoice (frozen pretrained)
#   2. LoRA Merged OmniVoice (LoRA merged into base safetensors -> no PEFT required at inference)
#   3. Full Fine-Tuned OmniVoice (direct fine-tuned safetensors)

set -euo pipefail

HP4_DIR="/home/techmeet/HP-4"
VENV="/home/techmeet/omnivoice_cand/.venv"
SRC="/home/techmeet/omnivoice_cand/src"

BASE_MODEL="${HP4_DIR}/.cache/models/OmniVoice"
OUT_ROOT="${HP4_DIR}/models_standalone"

LORA_EXP="/dev/shm/HP-4_exp/omnivoice_lora"
FULL_EXP="/dev/shm/HP-4_exp/omnivoice_full"

mkdir -p "${OUT_ROOT}"

export PYTHONPATH="${SRC}:${PYTHONPATH:-}"

echo "=========================================================="
echo "Exporting 3 Standalone OmniVoice Models"
echo "=========================================================="

# 1. Model 1: Base OmniVoice
MODEL1_DIR="${OUT_ROOT}/1_base_omnivoice"
echo "[1/3] Preparing Model 1: Base OmniVoice -> ${MODEL1_DIR}..."
mkdir -p "${MODEL1_DIR}"
cp -rn "${BASE_MODEL}"/* "${MODEL1_DIR}/" 2>/dev/null || true
echo "  Model 1 ready: $(ls -lh "${MODEL1_DIR}")"

# Find latest/best checkpoints
LORA_CKPT="${1:-${LORA_EXP}/checkpoint-4000}"
FULL_CKPT="${2:-${FULL_EXP}/checkpoint-4000}"

echo "Using checkpoints:"
echo "  LoRA Checkpoint: ${LORA_CKPT}"
echo "  Full FT Checkpoint: ${FULL_CKPT}"

# 2. Model 2: LoRA Merged OmniVoice
MODEL2_DIR="${OUT_ROOT}/2_omnivoice_lora_merged"
echo "[2/3] Merging LoRA adapter (${LORA_CKPT}) into Base -> ${MODEL2_DIR}..."
mkdir -p "${MODEL2_DIR}"
"${VENV}/bin/python" -m omnivoice.cli.merge_lora \
    --base_model "${BASE_MODEL}" \
    --lora_adapter "${LORA_CKPT}" \
    --output_dir "${MODEL2_DIR}"
echo "  Model 2 ready: $(ls -lh "${MODEL2_DIR}")"

# 3. Model 3: Full Fine-Tuned OmniVoice
MODEL3_DIR="${OUT_ROOT}/3_omnivoice_full"
echo "[3/3] Exporting Full Fine-Tuned OmniVoice (${FULL_CKPT}) -> ${MODEL3_DIR}..."
mkdir -p "${MODEL3_DIR}"
rsync -av --exclude='optimizer.bin' --exclude='scheduler.bin' --exclude='random_states*' "${FULL_CKPT}/" "${MODEL3_DIR}/"
# Ensure deployment extras (audio_tokenizer, chat_template) are present
if [ -d "${BASE_MODEL}/audio_tokenizer" ] && [ ! -d "${MODEL3_DIR}/audio_tokenizer" ]; then
    cp -r "${BASE_MODEL}/audio_tokenizer" "${MODEL3_DIR}/"
fi
if [ -f "${BASE_MODEL}/chat_template.jinja" ] && [ ! -f "${MODEL3_DIR}/chat_template.jinja" ]; then
    cp "${BASE_MODEL}/chat_template.jinja" "${MODEL3_DIR}/"
fi
echo "  Model 3 ready: $(ls -lh "${MODEL3_DIR}")"

echo "=========================================================="
echo "ALL 3 MODELS EXPORTED AND INDEPENDENTLY LOADABLE!"
echo "  1. ${MODEL1_DIR}"
echo "  2. ${MODEL2_DIR}"
echo "  3. ${MODEL3_DIR}"
echo "=========================================================="
