#!/usr/bin/env bash
# Train and test one Part 2 LoRA arm end to end on one GPU (configs/part2_voice/arm_<A|B>.json).
#
#   bash scripts/reproduce/part2_arm.sh <A|B> <stage>        DRY_RUN=1 ... prints the commands only
#   stage = en_jsonl | en_tokens | mai_tokens | configs | train | score | pick | merge | eval | all
#
#   en_jsonl    quality-gated English pool -> data/en_{train,dev}.jsonl (dev = held-out speakers)
#   en_tokens   OmniVoice audio tokens for English                     -> tokens/en_{train,dev}/data.lst
#   mai_tokens  existing Maithili token set kept to the gated ids        -> tokens/mai_{train,dev}/data.lst
#   configs     effective train_config.json + data_config.json
#   train       LoRA on the arm's init model (resumes from the newest checkpoint); old checkpoints pruned to adapters
#   score       fixed-seed dev loss of init + every checkpoint          -> eval/devloss_fixed_seed.csv
#   pick        lowest dev loss                                        -> eval/best.json
#   merge       best adapter merged into a standalone model            -> merged/
#   eval        160 hi/ta/en dev items, plain + native_shrink, scored; Maithili last-20 generated for listening
# All GPU stages run through scripts/reproduce/gpu_log.sh with run names arm<X>_<stage>. Every stage skips work
# that is already complete, so rerunning the same command resumes.
set -euo pipefail

ARM="${1:-}"; STAGE="${2:-}"
CODE="${CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
CFG="$CODE/configs/part2_voice/arm_${ARM}.json"
[ -f "$CFG" ] || { echo "usage: $0 <A|B> <stage>  (no $CFG)" >&2; exit 2; }
PY="${PY:-$HOME/HP-4/.cache/venvs/omnivoice/bin/python}"
BIN="$(dirname "$PY")"
TOKENIZER="${TOKENIZER:-$HOME/models_standalone/1_base_omnivoice/audio_tokenizer}"
export HF_HOME="${HF_HOME:-$HOME/HP-4/.cache/huggingface}" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
DRY_RUN="${DRY_RUN:-0}"
PCFG="$CFG"; command -v cygpath >/dev/null 2>&1 && PCFG="$(cygpath -m "$CFG")"   # Windows python on Git Bash (tests)
jq_() { python3 -c "import json,os,sys; v=json.load(open('$PCFG'))$1; print(os.path.expanduser(v) if isinstance(v,str) else v)"; }
D="$(jq_ "['arm_dir']")"; INIT="$(jq_ "['init_model']")"
LOG=(bash "$CODE/scripts/reproduce/gpu_log.sh")
run() { echo "+ $*"; [ "$DRY_RUN" = "1" ] || "$@"; }
log() { echo "[$(date '+%F %T')] arm $ARM: $*"; }

stage_en_jsonl() { run python3 -B "$CODE/scripts/training/part2_arm.py" en-jsonl --arm "$CFG"; }
stage_en_tokens() {
  for s in train dev; do
    if [ -f "$D/tokens/en_$s/data.lst" ]; then echo "en_$s tokens exist"; continue; fi
    run "${LOG[@]}" "arm${ARM}_en_tokens_$s" "$PY" -m omnivoice.scripts.extract_audio_tokens \
      --input_jsonl "$D/data/en_$s.jsonl" --tar_output_pattern "$D/tokens/en_$s/audios/shard-%06d.tar" \
      --jsonl_output_pattern "$D/tokens/en_$s/txts/shard-%06d.jsonl" --tokenizer_path "$TOKENIZER" \
      --nj_per_gpu 1 --min_num_shards 2 --shuffle True --shuffle-seed 42
  done
}
stage_mai_tokens() {
  for s in train dev; do
    if [ -f "$D/tokens/mai_$s/data.lst" ]; then echo "mai_$s tokens exist"; continue; fi
    run python3 -B "$CODE/scripts/training/part2_arm.py" filter-tokens --arm "$CFG" --source mai --split "$s"
  done
}
stage_configs() { run python3 -B "$CODE/scripts/training/part2_arm.py" configs --arm "$CFG"; }
stage_train() {
  [ -f "$D/exp/TRAIN_DONE" ] && { echo "training already done"; return; }
  local last; last=$(ls -d "$D"/exp/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -n 1 || true)
  if [ -n "$last" ] && [ -f "$last/optimizer.bin" ]; then   # resume from the newest full checkpoint
    run python3 -c "import json; p='$D/train_config.json'; c=json.load(open(p)); c['resume_from_checkpoint']='$last'; json.dump(c, open(p,'w'), indent=1)"
  fi
  [ "$DRY_RUN" = "1" ] || ( while true; do   # keep the newest checkpoint resumable, the rest adapter-only (disk)
      ls -d "$D"/exp/checkpoint-* 2>/dev/null | sort -t- -k2 -n | head -n -1 | while read -r c; do
        rm -f "$c"/model.safetensors "$c"/optimizer.bin "$c"/scheduler.bin "$c"/random_states_*.pkl; done
      sleep 60; done ) & local pruner=$!
  run "${LOG[@]}" "arm${ARM}_train" "$PY" -m accelerate.commands.launch --gpu_ids 0 --num_processes 1 \
    --mixed_precision bf16 -m omnivoice.cli.train --train_config "$D/train_config.json" \
    --data_config "$D/data_config.json" --output_dir "$D/exp"
  [ "$DRY_RUN" = "1" ] || { kill "$pruner" 2>/dev/null || true; touch "$D/exp/TRAIN_DONE"; }
}
stage_score() { run "${LOG[@]}" "arm${ARM}_score" "$PY" -B "$CODE/scripts/training/score_checkpoints.py" --arm "$CFG"; }
stage_pick() { run python3 -B "$CODE/scripts/training/part2_arm.py" pick --arm "$CFG"; }
stage_merge() {
  [ -f "$D/merged/model.safetensors" ] && { echo "merged model exists"; return; }
  local best; best=$([ "$DRY_RUN" = "1" ] && echo checkpoint-BEST || python3 -c "import json; print(json.load(open('$D/eval/best.json'))['checkpoint'])")
  run "${LOG[@]}" "arm${ARM}_merge" "$BIN/omnivoice-merge-lora" --base_model "$INIT" --lora_adapter "$D/exp/$best" --output_dir "$D/merged"
  [ "$DRY_RUN" = "1" ] || [ -d "$D/merged/audio_tokenizer" ] || cp -r "$INIT/audio_tokenizer" "$D/merged/"
  [ "$DRY_RUN" = "1" ] || sha256sum "$D/merged/model.safetensors" | tee "$D/merged/model.sha256"
}
stage_eval() {
  run env CONFIG="$CODE/configs/part2_voice/native_tempo_v3.json" MODEL="$D/merged" PROBE="$D/eval_hte" GPUS=0 \
      OV_PY="$PY" SC_PY="$PY" "${LOG[@]}" "arm${ARM}_eval_hte" bash -c \
      "for s in check anchors selfcheck generate score report; do bash '$CODE/scripts/reproduce/part2_anchor_probe.sh' \$s; done"
  run "$PY" -B "$CODE/scripts/evaluation/tempo_check.py" --dt-dir "$HOME/HP-4/omnivoice_ft/devtest_v2" \
      --enr-dir "$HOME/HP-4/part2_devopen/part2_dev_open_v1" --arm raw="$D/eval_hte/out/raw" \
      --arm native_shrink="$D/eval_hte/out/native_shrink" --out "$D/eval_hte/tempo_check.csv"
  run "${LOG[@]}" "arm${ARM}_eval_mai" "$PY" -B "$CODE/scripts/inference/omnivoice_anchor_probe.py" \
      --config "$CODE/configs/part2_voice/native_tempo_mai.json" --dt-dir "$HOME/omnivoice_probe_runs/mai_last20" \
      --enr-dir "$HOME/HP-4/part2_devopen/part2_dev_open_v1" --model "$D/merged" --out "$D/eval_mai/out"
}

STAGES=(en_jsonl en_tokens mai_tokens configs train score pick merge eval)
[ "$DRY_RUN" = "1" ] || mkdir -p "$D"
case "$STAGE" in
  all) for s in "${STAGES[@]}"; do log "== stage $s"; "stage_$s"; done ;;
  en_jsonl|en_tokens|mai_tokens|configs|train|score|pick|merge|eval) log "== stage $STAGE"; "stage_$STAGE" ;;
  *) echo "usage: [DRY_RUN=1] $0 <A|B> {${STAGES[*]}|all}" >&2; exit 2 ;;
esac
log "done: $STAGE"
