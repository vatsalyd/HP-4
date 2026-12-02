#!/bin/bash
# Stage 0: Tokenize 22,355 train audio clips into WebDataset shards using Higgs Audio v2 tokenizer.
set -euo pipefail

HP4_DIR="/home/techmeet/HP-4"
VENV="/home/techmeet/omnivoice_cand/.venv"
SRC="/home/techmeet/omnivoice_cand/src"
TOKENIZER="/home/techmeet/HP-4/.cache/models/OmniVoice/audio_tokenizer"

TRAIN_JSONL="${HP4_DIR}/data/omnivoice_37h/train_37h.jsonl"
OUT_TAR="${HP4_DIR}/data/omnivoice_37h/tokens/train/audios/shard-%06d.tar"
OUT_JSONL="${HP4_DIR}/data/omnivoice_37h/tokens/train/txts/shard-%06d.jsonl"
DATA_LST="${HP4_DIR}/data/omnivoice_37h/tokens/train/data.lst"

echo "[$(date)] Starting Stage 0: Tokenizing 36.7h train dataset..."
mkdir -p "${HP4_DIR}/data/omnivoice_37h/tokens/train"

export PYTHONPATH="${SRC}:${PYTHONPATH:-}"

CUDA_VISIBLE_DEVICES="0,1" "${VENV}/bin/python" -m omnivoice.scripts.extract_audio_tokens \
    --input_jsonl "${TRAIN_JSONL}" \
    --tar_output_pattern "${OUT_TAR}" \
    --jsonl_output_pattern "${OUT_JSONL}" \
    --tokenizer_path "${TOKENIZER}" \
    --nj_per_gpu 2 \
    --shuffle True \
    --shuffle-seed 42

echo "[$(date)] Stage 0 complete! Manifest written to ${DATA_LST}"
cat "${DATA_LST}" | awk '{n+=$3; d+=$4} END{print "Total shards:", NR, "| Samples:", n, "| Hours:", d/3600}'
