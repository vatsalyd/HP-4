#!/usr/bin/env bash
# Part 1 (Maithili data pipeline), team 9984: one entry point for every Part 1 command.
#
#   bash scripts/run_part1.sh verify                 Hash both final manifests and every frozen file they were built
#                                                    from (configs/part1_data/reproduce_part1.json). Changes nothing.
#   bash scripts/run_part1.sh full <tag> [clips.csv] The pipeline, into new folders named after <tag>:
#                                                    Run 1  items -> pyannote VAD -> IndicConformer RNN-T -> text cleanup
#                                                           -> RESPIN language scores
#                                                    Run 2  second recogniser (Maithili w2v-BERT 2.0 + RESPIN LM)
#                                                    selection  language >= 0.4, 2.5-15 s, 6-20 chars/s, clipping <= 0.1%,
#                                                           tiers H+/H/A/B
#                                                    quality gate  acoustic features + SQUIM -> policy v1
#                                                    Without clips.csv: the whole Vaani pool (2 GPUs, about 30 hours).
#                                                    With clips.csv (a list of audio_sha256): only those clips.
#                                                    Rerun the same command to resume.
#   bash scripts/run_part1.sh baseline <new_dir>     Rebuild the PS seven-step baseline manifest with the frozen Week-1
#                                                    code (needs HF_TOKEN and room for the 146 Vaani shards).
#   bash scripts/run_part1.sh setup                  Create the Python environments from environments/data/.
#
# Final manifests:
#   ours      runs/part1_data/quality_gated/manifest_quality_gated.csv   22,555 pairs, 37.05 h, sha256 582b22a2...
#   baseline  artifacts/part1_maithili_full/baseline_pipeline_manifest.csv 10,031 pairs, 18.44 h, sha256 271fdc8a...
#
# Settings (environment variables): GPUS (default "0,1"), PER_GPU (2), VENVS (.cache/venvs), DRY_RUN=1 prints the
# commands without running them. Run from the repository checkout that holds data/ and runs/ (the team server).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
export REPO                       # the Run 2 scripts read their data root from $REPO (their default is ~/HP-4)
export PYTHONDONTWRITEBYTECODE=1
# As in scripts/data/run_run2_final.sh: models are read from the repo's Hugging Face cache, 12 CPU threads per worker.
export HF_HOME="${HF_HOME:-$REPO/.cache/huggingface}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
VENVS="${VENVS:-$REPO/.cache/venvs}"
GPUS="${GPUS:-0,1}"
PER_GPU="${PER_GPU:-2}"
PY_ASR="${PY_ASR:-$VENVS/p1-asr/bin/python}"
PY_W2V="${PY_W2V:-$VENVS/asrtest/bin/python}"   # the environment Run 2 ran in (scripts/data/run_run2_final.sh)
PY3="${PY3:-python3}"           # stdlib-only launchers (Python 3.9+)
FROZEN_TAGS=" run1_pool_v1 run2_final quality_gated selection "   # folder names of the frozen run

say() { echo "[$(date '+%F %T')] $*"; }
run() { echo "+ $*"; [ "${DRY_RUN:-0}" = "1" ] || "$@"; }
die() { echo "ERROR: $*" >&2; exit 1; }
usage() { sed -n '2,27p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

need_python() {
  [ "${DRY_RUN:-0}" = "1" ] && return 0
  [ -x "$1" ] || die "missing environment $1 (run: bash scripts/run_part1.sh setup)"
}

check_tag() {
  [ -n "${1:-}" ] || die "a tag is required, e.g. repro_$(date +%Y%m%d)"
  [[ "$1" =~ ^[A-Za-z0-9_-]+$ ]] || die "tag may only hold letters, digits, '_' and '-'"
  for t in "$1" "${1}_run1" "${1}_run2" "${1}_quality_gated"; do
    [[ "$FROZEN_TAGS" == *" $t "* ]] && die "tag $t belongs to the frozen run; choose a new one"
  done
  return 0
}

cmd_verify() {
  run "$PY3" -B scripts/data/reproduce_part1.py verify
}

cmd_full() {
  check_tag "${1:-}"
  local clips="${2:-}" r1="${1}_run1" r2="${1}_run2" gate="runs/part1_data/${1}_quality_gated"
  [ -z "$clips" ] || [ -f "$clips" ] || [ "${DRY_RUN:-0}" = "1" ] || die "clip list $clips not found"
  need_python "$PY_ASR"; need_python "$PY_W2V"; need_python "$VENVS/p1-vad/bin/python"
  mkdir -p "logs/$r2"

  say "Run 1: items -> pyannote VAD -> IndicConformer RNN-T -> text cleanup -> RESPIN scores ($r1)"
  run "$PY3" -B scripts/data/part1_run1.py fetch-respin
  if [ ! -f "runs/part1_data/$r1/plan.json" ]; then
    if [ -n "$clips" ]; then
      run "$PY3" -B scripts/data/part1_run1.py prepare --tag "$r1" --source baseline --manifest "$clips" --chunks 4
    else
      run "$PY3" -B scripts/data/part1_run1.py prepare --tag "$r1" --source pool --chunks 64
    fi
  fi
  run "$PY3" -B scripts/data/part1_run1.py run --tag "$r1" --gpus "$GPUS" --per-gpu "$PER_GPU" --venvs "$VENVS"
  run "$PY3" -B scripts/data/part1_run1.py merge --tag "$r1"

  # Run 2 and selection: the same commands and settings as scripts/data/run_run2_final.sh, with new tags.
  say "Run 2: second recogniser on every clip with language score >= 0.4, 4 workers ($r2)"
  IFS=, read -r -a gpu_list <<< "$GPUS"
  local pids=() i
  for i in 0 1 2 3; do
    echo "+ CUDA_VISIBLE_DEVICES=${gpu_list[$((i % ${#gpu_list[@]}))]} $PY_W2V -B scripts/data/part1_run2_w2v.py --run1-tag $r1 --out-tag $r2 --min-lid 0.4 --shard $i --of 4"
    if [ "${DRY_RUN:-0}" != "1" ]; then
      CUDA_VISIBLE_DEVICES="${gpu_list[$((i % ${#gpu_list[@]}))]}" "$PY_W2V" -B scripts/data/part1_run2_w2v.py \
        --run1-tag "$r1" --out-tag "$r2" --min-lid 0.4 --shard "$i" --of 4 > "logs/$r2/w2v_shard$i.log" 2>&1 &
      pids+=("$!")
      sleep 20
    fi
  done
  # Completion check as in run_run2_final.sh: every shard's log must end with "done".
  for i in "${!pids[@]}"; do wait "${pids[$i]}" || true; done
  if [ "${DRY_RUN:-0}" != "1" ]; then
    for i in 0 1 2 3; do
      tail -n 1 "logs/$r2/w2v_shard$i.log" | grep -q "done" \
        || die "Run 2 shard $i did not finish; see logs/$r2/w2v_shard$i.log, then rerun this command to resume"
    done
  fi

  say "Selection: filters and tiers -> runs/part1_data/$r2/selection/manifest_final.csv"
  if [ ! -f "runs/part1_data/$r2/selection/summary.json" ]; then
    run "$PY_ASR" -B scripts/data/part1_run2_select.py --run1-tag "$r1" --w2v-tag "$r2" \
      --pairs RW --third-tag none --min-lid 0.4 --min-sec 2.5 --max-sec 15 --abs-min-sec 1.5 \
      --min-cps 6 --max-cps 20 --max-clip-frac 0.001 --near 0.05 --out-name selection
  fi

  say "Quality gate: acoustic features + SQUIM -> calibrated policy v1 -> $gate"
  if [ ! -f "$gate/quality_filter_summary.json" ]; then
    run "$PY_ASR" -B scripts/data/run_quality_gate_manifest.py \
      --manifest "runs/part1_data/$r2/selection/manifest_final.csv" \
      --clip-table "runs/part1_data/$r2/selection/clip_table.csv" \
      --policy configs/part1_data/quality_gate_policy.v1.json --audio-root "$REPO" --out-dir "$gate"
  fi
  say "DONE  manifest: $gate/manifest_quality_gated.csv"
}

cmd_baseline() {
  local out="${1:-}"
  [ -n "$out" ] || die "an output folder is required, e.g. runs/part1_data/baseline_rebuild"
  [ -e "$out" ] && die "$out exists; the baseline builder never overwrites (choose a new folder)"
  # The working directory is $REPO, so the relative "baselines" resolves in the same form as "$out".
  case "$(realpath -m "$out")/" in "$(realpath -m baselines)/"*) die "never write into baselines/";; esac
  [ -n "${HF_TOKEN:-}" ] || [ "${DRY_RUN:-0}" = "1" ] || die "set HF_TOKEN (a Hugging Face read token with Vaani access)"
  need_python "$PY_ASR"
  say "Baseline: frozen Week-1 builder, pinned Vaani revision, every eligible pair, original audio"
  run "$PY_ASR" -B baselines/week1/reproduction/notebooks/rime_cli.py build-baseline --output "$out"
}

cmd_setup() {
  local py="${PYTHON311:-python3.11}"
  command -v "$py" >/dev/null || die "Python 3.11 is required (set PYTHON311=/path/to/python3.11)"
  local env req
  for env in p1-asr:requirements-p1-asr.txt p1-vad:requirements-p1-vad.txt; do
    req="environments/data/${env#*:}"; env="$VENVS/${env%%:*}"
    if [ -x "$env/bin/python" ]; then say "exists: $env"; continue; fi
    run "$py" -m venv "$env"
    run "$env/bin/python" -m pip install -r "$req"
  done
}

case "${1:-}" in
  verify)   cmd_verify ;;
  full)     cmd_full "${2:-}" "${3:-}" ;;
  baseline) cmd_baseline "${2:-}" ;;
  setup)    cmd_setup ;;
  -h|--help|help) usage 0 ;;
  *) usage 2 ;;
esac
