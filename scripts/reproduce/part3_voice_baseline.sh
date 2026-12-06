#!/usr/bin/env bash
# Part 3 BASELINE voice step (post-freeze entry point; the voice and runner are the frozen Part 2 ones, commit 21acb7e).
# Reads the Appendix C sarvam-m rewrites (replies_part3.jsonl: id, lang hi-en|ta-en, clean) and speaks each text with
# the SAME frozen voice, speaker, seed rule and settings as the system, so only the front end differs.
#
#   bash scripts/reproduce/part3_voice_baseline.sh <sarvam_rewrites.jsonl>
#
# Environment: as part3_voice_system.sh, with OUT defaulting to outputs/part3_baseline.
# Writes $OUT/<team>__<reply>.wav and $OUT/receipts.csv; the run is logged by gpu_log.sh as part3_baseline_voice.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 <sarvam_rewrites.jsonl>" >&2; exit 2; }
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
P3_IN="${P3_IN:-inputs/part3}"; SPEAKER="${SPEAKER:-5709_spk2.wav}"; MODEL="${MODEL:-models/omnivoice_lora_merged}"
OV_PY="${OV_PY:-python}"; OUT="${OUT:-outputs/part3_baseline}"; SEED="${SEED:-20261203}"
mkdir -p "$OUT"
"$OV_PY" -B "$CODE/scripts/inference/part3_voice_inputs.py" --jsonl "$1" --speaker "$SPEAKER" \
  --replies "$P3_IN/replies.csv" --out "$OUT/inputs.csv"
bash "$CODE/scripts/reproduce/gpu_log.sh" part3_baseline_voice "$OV_PY" -B "$CODE/scripts/inference/part2_generate.py" \
  --inputs "$OUT/inputs.csv" --enr-root "$P3_IN/speaker" --model "$MODEL" --seed "$SEED" --out "$OUT"
