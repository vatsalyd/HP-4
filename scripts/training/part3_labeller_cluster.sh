#!/usr/bin/env bash
# part3_labeller_cluster.sh - run the Labeller_v4 data build + training on a multi-GPU server.
#
# Starts one Ollama server per GPU (ports 11434, 11435, ...), each serving PARALLEL requests at once, then runs
# src/rime/part3_reader/labeller/make_labeller_v4.sh with step 1 sharded over all servers. Qwen is unloaded before
# training; training uses TRAIN_GPU only (the trainer is single-GPU).
#
#   GPUS=0,1 N_PER_LANG=10000 TRAIN=1 bash scripts/training/part3_labeller_cluster.sh 2>&1 | tee p3_labeller.log
#
# Env: GPUS (default 0,1)  PARALLEL (requests per server, default 4)  QWEN (qwen3:14b)
#      OLLAMA_MODELS (where model blobs live; must be on a disk with >= 12 GB free)  OLLAMA_BIN (default ollama)
#      plus every make_labeller_v4.sh knob (N_PER_LANG, PARTS, TRAIN, TRAIN_GPU, EPOCHS, WORK, PY ...).
# Does not install or download anything: Ollama and the qwen3 model must already be present.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
GPUS=${GPUS:-0,1}
PARALLEL=${PARALLEL:-4}
QWEN=${QWEN:-qwen3:14b}
OLLAMA_BIN=${OLLAMA_BIN:-ollama}
WORK=${WORK:-$REPO/runs/part3_reader/labeller_v4}
mkdir -p "$WORK/ollama_logs"

command -v "$OLLAMA_BIN" >/dev/null || { echo "ollama not found (set OLLAMA_BIN)"; exit 1; }
avail_gb=$(df -P --block-size=1G "${OLLAMA_MODELS:-$HOME/.ollama/models}" "$WORK" 2>/dev/null | awk 'NR>1{print $4}' | sort -n | head -1)
if [ "${avail_gb:-0}" -lt 2 ]; then
  echo "Less than 2 GB free for the model store or $WORK (df shows ${avail_gb:-0} GB). Free space or set OLLAMA_MODELS/WORK."; exit 1
fi

URLS=(); PIDS=()
i=0
for g in ${GPUS//,/ }; do
  port=$((11434 + i))
  url="http://127.0.0.1:$port"
  if curl -s "$url/api/tags" >/dev/null 2>&1; then
    echo "[ollama] reusing server on $url"
  else
    echo "[ollama] GPU $g -> $url (parallel $PARALLEL)"
    CUDA_VISIBLE_DEVICES=$g OLLAMA_HOST=127.0.0.1:$port OLLAMA_NUM_PARALLEL=$PARALLEL OLLAMA_MAX_LOADED_MODELS=1 \
      OLLAMA_KEEP_ALIVE=30m nohup "$OLLAMA_BIN" serve > "$WORK/ollama_logs/gpu$g.log" 2>&1 &
    PIDS+=($!)
  fi
  URLS+=("$url"); i=$((i + 1))
done
cleanup() { for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

for u in "${URLS[@]}"; do
  for _ in $(seq 60); do curl -s "$u/api/tags" >/dev/null 2>&1 && break; sleep 1; done
  curl -s "$u/api/tags" | grep -q "\"$QWEN\"" || { echo "$QWEN is not in the model store of $u (ollama pull $QWEN first)"; exit 1; }
  # warm up: load the model on this GPU once, so the shards do not all wait on the first load
  curl -s "$u/api/generate" -d "{\"model\":\"$QWEN\",\"prompt\":\"ok\",\"stream\":false,\"options\":{\"num_predict\":1}}" >/dev/null
done
echo "[ollama] ready: ${URLS[*]}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv | tee "$WORK/gpus_at_start.csv"

OLLAMA_URLS=$(IFS=,; echo "${URLS[*]}") QWEN=$QWEN WORK=$WORK \
  bash "$REPO/src/rime/part3_reader/labeller/make_labeller_v4.sh"
