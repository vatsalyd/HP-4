#!/usr/bin/env bash
# Part 2 development probe: native-anchor prompt scheduling in OmniVoice (configs/part2_voice/anchor_probe.json).
#
#   bash scripts/reproduce/part2_anchor_probe.sh <stage>
#   stage = check | anchors | selfcheck | generate | verify_raw | score | report | all
#   DRY_RUN=1 ... all     print every command, run nothing
#
#   anchors     nearest native speaker per (speaker, target language), WavLM cosine        -> $PROBE/anchors.csv
#   selfcheck   our scheduled loop with the switch off == OmniVoice.generate() on 3 items (byte-identical audio)
#   generate    160 hi/ta/en devtest items x 7 arms on 2 GPUs (seeded, resumable, one receipt per clip)
#   verify_raw  the "raw" arm must equal the 17 Nov devtest arm A audio (SHA-256) for all 160 items
#   score       CER, similarity to enrollment, UTMOS, MMS-LID leakage, syllables/s           -> $PROBE/items.csv
#   report      summary, paired deltas vs raw (Appendix A bootstrap), pre-registered GO/NO-GO -> $PROBE/decision.json
#
# Environment: CODE (this checkout), DATA_ROOT (cluster HP-4 with devtest_v2, dev set, models; default ~/HP-4),
#              PROBE (output folder), GPUS (default 0,1), DRY_RUN=1.
set -euo pipefail

CODE="${CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DATA_ROOT="${DATA_ROOT:-$HOME/HP-4}"
DT_DIR="${DT_DIR:-$DATA_ROOT/omnivoice_ft/devtest_v2}"
ENR_DIR="${ENR_DIR:-$DATA_ROOT/part2_devopen/part2_dev_open_v1}"
PROBE="${PROBE:-$DATA_ROOT/omnivoice_ft/anchor_probe}"
MODEL="${MODEL:-$DATA_ROOT/.cache/models/OmniVoice}"
OV_PY="${OV_PY:-$DATA_ROOT/.cache/venvs/omnivoice/bin/python}"
SC_PY="${SC_PY:-$DATA_ROOT/.cache/venvs/p2-train/bin/python}"
SPEECHMOS="${SPEECHMOS:-$DATA_ROOT/notebooks/vendor/speechmos}"
UTMOS_W="${UTMOS_W:-$HOME/.cache/torch/hub/checkpoints/utmos22_strong_step7459_v1.pt}"
GPUS="${GPUS:-0,1}"
DRY_RUN="${DRY_RUN:-0}"
CONFIG="${CONFIG:-$CODE/configs/part2_voice/anchor_probe.json}"
export HF_HOME="${HF_HOME:-$DATA_ROOT/.cache/huggingface}" PYTHONDONTWRITEBYTECODE=1

log() { echo "[$(date '+%F %T')] $*"; }
die() { echo "STOP: $*" >&2; exit 1; }
run() { echo "+ $*"; [ "$DRY_RUN" = "1" ] || "$@"; }

stage_check() {
  for f in "$CONFIG" "$DT_DIR/devtest_manifest.csv" "$DT_DIR/enrollment_ref_text.json" "$DT_DIR/out/A" \
           "$ENR_DIR/speakers.csv" "$MODEL" "$OV_PY" "$SC_PY" "$SPEECHMOS" "$UTMOS_W"; do
    if [ -e "$f" ]; then echo "  ok      $f"; elif [ "$DRY_RUN" = "1" ]; then echo "  MISSING $f"; else die "missing $f"; fi
  done
  run nvidia-smi -L
  run df -h "$DATA_ROOT"
}

stage_anchors() {
  run "$SC_PY" -B "$CODE/scripts/evaluation/select_native_anchors.py" --config "$CONFIG" --dt-dir "$DT_DIR" \
      --enr-dir "$ENR_DIR" --out "$PROBE/anchors.csv"
}

gen_args() {  # rank world -> GEN array (paths may contain spaces)
  GEN=("$OV_PY" -B "$CODE/scripts/inference/omnivoice_anchor_probe.py" --config "$CONFIG" --dt-dir "$DT_DIR"
       --enr-dir "$ENR_DIR" --anchors "$PROBE/anchors.csv" --model "$MODEL" --out "$PROBE/out" --rank "$1" --world "$2")
}

stage_selfcheck() {
  gen_args 0 1
  echo "+ CUDA_VISIBLE_DEVICES=${GPUS%%,*} ${GEN[*]} --self-check 3"
  [ "$DRY_RUN" = "1" ] || CUDA_VISIBLE_DEVICES="${GPUS%%,*}" "${GEN[@]}" --self-check 3
}

stage_generate() {
  local gpu_list world pids=() i
  IFS=',' read -r -a gpu_list <<< "$GPUS"
  world=${#gpu_list[@]}
  [ "$DRY_RUN" = "1" ] || mkdir -p "$PROBE/logs"
  for i in $(seq 0 $((world - 1))); do
    gen_args "$i" "$world"
    echo "+ CUDA_VISIBLE_DEVICES=${gpu_list[$i]} ${GEN[*]} > $PROBE/logs/gen_rank$i.log"
    if [ "$DRY_RUN" != "1" ]; then
      CUDA_VISIBLE_DEVICES="${gpu_list[$i]}" "${GEN[@]}" > "$PROBE/logs/gen_rank$i.log" 2>&1 &
      pids+=($!)
    fi
  done
  local failed=0
  for p in "${pids[@]+"${pids[@]}"}"; do wait "$p" || failed=1; done
  [ "$failed" = "0" ] || die "a generation worker failed; see $PROBE/logs/gen_rank*.log, then rerun (it resumes)"
}

stage_verify_raw() {
  run python3 -B - "$PROBE/out/raw" "$DT_DIR/out/A" "$CONFIG" <<'PY'
import json, sys
from pathlib import Path
raw, ref = Path(sys.argv[1]), Path(sys.argv[2])
n = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))["items"]["n_expected"]
recs = sorted(raw.glob("*.json"))
bad = [r.name for r in recs if json.loads(r.read_text(encoding="utf-8")).get("audio_sha256")
       != json.loads((ref / r.name).read_text(encoding="utf-8")).get("audio_sha256")]
print(f"raw arm vs devtest A: {len(recs) - len(bad)}/{len(recs)} identical")
if len(recs) != n or bad:
    sys.exit(f"STOP: expected {n} identical clips; differing: {bad[:5]}")
print("RAW_MATCHES_DEVTEST_A")
PY
}

stage_score() {
  run "$SC_PY" -B "$CODE/scripts/evaluation/score_anchor_probe.py" --config "$CONFIG" --probe-dir "$PROBE" \
      --enr-dir "$ENR_DIR" --speechmos "$SPEECHMOS" --utmos-weights "$UTMOS_W"
}

stage_report() {
  run python3 -B "$CODE/scripts/evaluation/report_anchor_probe.py" --config "$CONFIG" --probe-dir "$PROBE"
}

STAGES=(check anchors selfcheck generate verify_raw score report)
stage="${1:-}"
case "$stage" in
  all) for s in "${STAGES[@]}"; do log "== stage $s"; "stage_$s"; done ;;
  check|anchors|selfcheck|generate|verify_raw|score|report) log "== stage $stage"; "stage_$stage" ;;
  *) echo "usage: [DRY_RUN=1] $0 {check|anchors|selfcheck|generate|verify_raw|score|report|all}" >&2; exit 2 ;;
esac
log "done: $stage"
