#!/usr/bin/env bash
# Part 3 SYSTEM voice step (post-freeze entry point; the voice and runner are the frozen Part 2 ones, commit 21acb7e).
# Reads the frozen reader's output (pairs_finetuned_v4_{hi,ta}.jsonl: id, lang, clean) and speaks each "clean" text
# in the voice of the Part 3 speaker with the frozen Part 2 system. One output per reply, seed 20261203.
#
#   bash scripts/reproduce/part3_voice_system.sh <reader_hi.jsonl> <reader_ta.jsonl>
#
# Environment: P3_IN (released part3 folder with replies.csv and speaker/; default inputs/part3),
#              SPEAKER (default 5709_spk2.wav), MODEL (default models/omnivoice_lora_merged),
#              OV_PY (omnivoice env python), OUT (default outputs/part3_system), SEED (default 20261203).
# Writes $OUT/<team>__<reply>.wav and $OUT/receipts.csv; the run is logged by gpu_log.sh as part3_system_voice.
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 <reader_hi.jsonl> <reader_ta.jsonl>" >&2; exit 2; }
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
P3_IN="${P3_IN:-inputs/part3}"; SPEAKER="${SPEAKER:-5709_spk2.wav}"; MODEL="${MODEL:-models/omnivoice_lora_merged}"
OV_PY="${OV_PY:-python}"; OUT="${OUT:-outputs/part3_system}"; SEED="${SEED:-20261203}"
mkdir -p "$OUT"
"$OV_PY" -B "$CODE/scripts/inference/part3_voice_inputs.py" --jsonl "$1" "$2" --speaker "$SPEAKER" \
  --replies "$P3_IN/replies.csv" --out "$OUT/inputs.csv"
bash "$CODE/scripts/reproduce/gpu_log.sh" part3_system_voice "$OV_PY" -B "$CODE/scripts/inference/part2_generate.py" \
  --inputs "$OUT/inputs.csv" --enr-root "$P3_IN/speaker" --model "$MODEL" --seed "$SEED" --out "$OUT"
