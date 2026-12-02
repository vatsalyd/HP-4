#!/usr/bin/env bash
# FINAL Run 2, fresh, on the final Run 1 output (run1_pool_v1). Uses nothing from earlier Run 2 attempts.
#   Step 1  second speech recognition model (Maithili wav2vec-BERT, greedy + RESPIN Maithili language model)
#           + audio measurements, on every clip with language score >= 0.4; 4 workers on 2 graphics processors
#   Step 2  selection: filters (language >= 0.4, 2.5-15 s, 6-20 characters/s, clipping <= 0.1%),
#           agreement exception, grades H+/H/A/B/C; FINAL manifest = grades H, A, B
# Output:  ~/HP-4/runs/part1_data/run2_final/        (second-model results, run record)
#          ~/HP-4/runs/part1_data/run2_final/selection/  (manifest_final.csv, clip_table.csv, summary.json, ...)
# Logs:    ~/HP-4/logs/run2_final/
# Usage (inside tmux):  bash ~/run_run2_final.sh        Rerun the same command to resume after any interruption.
set -euo pipefail
cd ~/HP-4
R1=run1_pool_v1
R2=run2_final
LOG=logs/$R2
mkdir -p "$LOG"
export HF_HOME="$HOME/HP-4/.cache/huggingface" OMP_NUM_THREADS=12
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/run2_final.log"; }

log "Run 2 final: input $R1 -> output runs/part1_data/$R2"
log "Free disk: $(df -h / | tail -1 | awk '{print $4}')"
sha256sum runs/part1_data/$R1/merged/candidates_all.csv scripts/data/part1_run2_w2v.py scripts/data/part1_run2_select.py | tee -a "$LOG/run2_final.log"

log "Step 1: second model on 4 workers (GPU 0,1,0,1)"
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((i % 2)) .cache/venvs/asrtest/bin/python -B scripts/data/part1_run2_w2v.py \
      --run1-tag "$R1" --out-tag "$R2" --min-lid 0.4 --shard $i --of 4 > "$LOG/w2v_shard$i.log" 2>&1 &
  sleep 20
done
while pgrep -f "part1_run2_w2v.py --run1-tag $R1 --out-tag $R2" > /dev/null; do
  sleep 300
  log "progress: $(for i in 0 1 2 3; do tail -n 1 $LOG/w2v_shard$i.log | grep -oE '[0-9]+/[0-9]+|done' | tail -1; done | tr '\n' ' ')"
done
for i in 0 1 2 3; do
  tail -n 1 "$LOG/w2v_shard$i.log" | grep -q "done" || { log "STOP: shard $i did not finish; see $LOG/w2v_shard$i.log, then rerun this script"; exit 1; }
done
log "Step 1 finished"

log "Step 2: selection (final = grades H, A, B)"
.cache/venvs/p1-asr/bin/python -B scripts/data/part1_run2_select.py --run1-tag "$R1" --w2v-tag "$R2" \
    --pairs RW --third-tag none --min-lid 0.4 --min-sec 2.5 --max-sec 15 --abs-min-sec 1.5 \
    --min-cps 6 --max-cps 20 --max-clip-frac 0.001 --near 0.05 --out-name selection 2>&1 | tee -a "$LOG/selection.log"
sha256sum runs/part1_data/$R2/selection/manifest_*.csv | tee -a "$LOG/run2_final.log"
log "DONE -> runs/part1_data/$R2/selection/manifest_final.csv"
