#!/usr/bin/env bash
# Indian English training pool from Vaani audio/English (configs/part2_voice/english_pool_v1.json), on one GPU server.
#
#   bash scripts/reproduce/part2_english_pool.sh <stage>
#   stage = download | lid | extract | vad | asr | select | gate | all      DRY_RUN=1 ... prints commands only
#
#   download  pinned Vaani shards ($SHARDS) into $RAW               (needs HF_TOKEN in the shell; never stored)
#   lid       MMS-LID per clip                                       -> $POOL/lid_clips.csv
#   extract   clips with p(eng) >= 0.5 as 16 kHz WAV                 -> $POOL/items.csv, audio/
#   vad       pyannote trim + clipping share                         -> $POOL/vad.csv, segments/
#   asr       Whisper large-v3 + SraVaani-1.0                        -> $POOL/asr.csv
#   select    filters + tiers H+/H/A/B/C                             -> $POOL/selection/manifest_final.csv
#   gate      Part 1 audio quality gate (policy v1) on the manifest  -> $POOL/quality_gated/
# Every GPU stage is wrapped in scripts/reproduce/gpu_log.sh (ledger $GPU_LOG, default ~/gpu_log.csv). Every stage
# resumes from its CSV, so rerunning the same command continues.
#
# Environment: CODE (this checkout), SHARDS (space-separated shard numbers), RAW, POOL, VAD_MODEL_DIR,
#              PY_DATA (pyarrow venv), PY_VAD (pyannote venv), PY_ASR (transformers + sentencepiece venv),
#              PY_GATE (numpy/scipy/torchaudio venv), HF_HOME, GATE_GPUS (default 0).
set -euo pipefail

CODE="${CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
CONFIG="${CONFIG:-$CODE/configs/part2_voice/english_pool_v1.json}"
SHARDS="${SHARDS:-0 4 25 30 101 118}"
RAW="${RAW:-$HOME/p1_english/raw}"
POOL="${POOL:-$HOME/p1_english/pool_v1}"
VENVS="${VENVS:-$HOME/HP-4/.cache/venvs}"
PY_DATA="${PY_DATA:-$VENVS/p1-asr/bin/python}"
PY_VAD="${PY_VAD:-$VENVS/p1-pyannote/bin/python}"
PY_ASR="${PY_ASR:-$VENVS/omnivoice/bin/python}"
PY_GATE="${PY_GATE:-$VENVS/omnivoice/bin/python}"
VAD_MODEL_DIR="${VAD_MODEL_DIR:-$HOME/HP-4/.cache/models/pyannote/segmentation-3.0}"
export HF_HOME="${HF_HOME:-$HOME/HP-4/.cache/huggingface}" GATE_GPUS="${GATE_GPUS:-0}" PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DRY_RUN="${DRY_RUN:-0}"
LOGGED=(bash "$CODE/scripts/reproduce/gpu_log.sh")

log() { echo "[$(date '+%F %T')] $*"; }
run() { echo "+ $*"; [ "$DRY_RUN" = "1" ] || "$@"; }
shard_files() { for i in $SHARDS; do printf "%s/audio/English/train-%05d-of-00150.parquet " "$RAW" "$i"; done; }

stage_download() {
  [ "$DRY_RUN" = "1" ] || [ -n "${HF_TOKEN:-}" ] || { echo "STOP: set HF_TOKEN first (read -rs HF_TOKEN && export HF_TOKEN)" >&2; exit 1; }
  run "$PY_ASR" -c "
import json, sys
from huggingface_hub import hf_hub_download
src = json.load(open('$CONFIG'))['source']
for i in map(int, '$SHARDS'.split()):
    hf_hub_download(src['repo'], src['prefix'] + '/' + src['shard_pattern'].format(i=i), repo_type='dataset',
                    revision=src['revision'], local_dir='$RAW')
    print('downloaded', i, flush=True)"
}
stage_lid() {
  # shellcheck disable=SC2046
  run env HF_HUB_OFFLINE=1 "${LOGGED[@]}" english_pool_lid "$PY_DATA" -B "$CODE/scripts/data/vaani_lid_check.py" \
      --lang eng --n-shards 150 --out "$POOL/lid_clips.csv" $(shard_files)
}
stage_extract() {
  # shellcheck disable=SC2086
  run "$PY_DATA" -B "$CODE/scripts/data/part2_english_pool.py" extract --config "$CONFIG" --out "$POOL" \
      --raw-dir "$RAW" --lid-csv "$POOL/lid_clips.csv" --shards $SHARDS
}
stage_vad() {
  run env HF_HUB_OFFLINE=1 "${LOGGED[@]}" english_pool_vad "$PY_VAD" -B "$CODE/scripts/data/part2_english_pool.py" vad \
      --config "$CONFIG" --out "$POOL" --vad-model-dir "$VAD_MODEL_DIR"
}
stage_asr() {
  run env HF_HUB_OFFLINE=1 "${LOGGED[@]}" english_pool_asr "$PY_ASR" -B "$CODE/scripts/data/part2_english_pool.py" asr \
      --config "$CONFIG" --out "$POOL"
}
stage_select() {
  run python3 -B "$CODE/scripts/data/part2_english_pool.py" select --config "$CONFIG" --out "$POOL"
}
stage_gate() {
  run env HF_HUB_OFFLINE=1 "${LOGGED[@]}" english_pool_gate "$PY_GATE" -B "$CODE/scripts/data/run_quality_gate_manifest.py" \
      --manifest "$POOL/selection/manifest_final.csv" --clip-table "$POOL/selection/clip_table.csv" \
      --policy "$CODE/configs/part1_data/quality_gate_policy.v1.json" --out-dir "$POOL/quality_gated" --audio-root "$POOL"
}

STAGES=(lid extract vad asr select gate)
stage="${1:-}"
case "$stage" in
  all) for s in "${STAGES[@]}"; do log "== stage $s"; "stage_$s"; done ;;
  download|lid|extract|vad|asr|select|gate) log "== stage $stage"; "stage_$stage" ;;
  *) echo "usage: [DRY_RUN=1] $0 {download|lid|extract|vad|asr|select|gate|all}" >&2; exit 2 ;;
esac
log "done: $stage"
