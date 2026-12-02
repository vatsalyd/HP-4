#!/usr/bin/env bash
# Run any command and append one row to the GPU-time ledger (default ~/gpu_log.csv; override with GPU_LOG).
#   bash scripts/reproduce/gpu_log.sh <run_name> <command> [args...]
# Row: run,host,gpu,start,end,hours,exit_code,command. The command's exit code is passed through unchanged.
set -u
[ $# -ge 2 ] || { echo "usage: $0 <run_name> <command> [args...]" >&2; exit 2; }
log="${GPU_LOG:-$HOME/gpu_log.csv}"; name="$1"; shift
start=$(date '+%F %T'); s=$(date +%s); child=""; gpu=""
cmd=$(printf '%s ' "$@" | tr '"' "'")
row() {
  local e; e=$(date +%s)
  printf '%s,%s,%s,%s,%s,%s,%s,"%s"\n' "$name" "$(hostname)" "${gpu:-none}" "$start" "$(date '+%F %T')" \
    "$(awk -v d=$((e - s)) 'BEGIN { printf "%.3f", d / 3600 }')" "$1" "${cmd% }" >> "$log"
}
# traps first (nvidia-smi can take seconds), so a TERM/INT/HUP at any point still writes the row
on_signal() { [ -n "$child" ] && { kill -"$1" "$child" 2>/dev/null; wait "$child" 2>/dev/null; }; row "$2"; exit "$2"; }
trap 'on_signal TERM 143' TERM; trap 'on_signal INT 130' INT; trap 'on_signal HUP 129' HUP
[ -s "$log" ] || echo "run,host,gpu,start,end,hours,exit_code,command" > "$log"
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 | tr ',' ' ')
# run in the background and wait, so a TERM/INT/HUP sent to this wrapper (e.g. pkill) still writes the row
"$@" & child=$!
wait "$child"; rc=$?
row "$rc"
exit $rc
