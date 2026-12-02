#!/usr/bin/env bash
# make_labeller_v4.sh - rebuild mappings_v9_hi_ta.jsonl and train Labeller_v4, in the order it was originally done.
# Ported from the HP4 workspace: same steps and outputs, but run from a run folder (WORK) with the code in the repo.
#
# Env knobs: N_PER_LANG AMBIG_ROUNDS ESENSE_PER_WORD EPOCHS(5) SKIP_ESENSE(0) QWEN(qwen3:14b) PY
#            WORK (run folder, default <repo>/runs/part3_reader/labeller_v4)
#            OLLAMA_URLS (comma list, one Ollama server per GPU; enables the parallel step 1)  PARTS (shards per
#            language x sector, default 2)  TRAIN_GPU (default 0)  TRAIN (1 = also train Labeller_v4, step 11)
#   step                                   module                              output (in WORK)
#   1  Qwen3 messy replies (hi + ta)       generate_messy_diverse_v4_fast      data/messy_{hi,ta}_v5.jsonl
#                                          (parallel_generate with OLLAMA_URLS) + data/messy_v5_manifest.json
#   2  first token labels (offline)        generate_mappings_v5                mappings_v5_{hi,ta}.jsonl
#   3  ambiguous-word sentences (Qwen3)    generate_ambig_data + clean         ambig_final.jsonl
#   4  rule relabel + junk/dev removal     build_labeller_data_1_relabel       train_fixed.jsonl
#   5  short 4-8 token crops               build_labeller_data_2_short         mappings_v6_hi.jsonl
#   6  Labeller_v2 (needed to label 9)     train_labeller_v2                   Labeller_v2/
#   7  format augmentation                 build_aug_formats                   mappings_v7_fmt.jsonl
#   8  English-sense sentences (Qwen3)     gen_esense                          esense_raw.jsonl
#   9  label them with Labeller_v2         label_esense                        esense_rows.jsonl
#  10  v8 = v7 + esense x3 ; v9 = v8 + mappings_v5_ta                         mappings_v9_hi_ta.jsonl
#  11  Labeller_v4 (TRAIN=1)               train_labeller_v2                   Labeller_v4/
#
# Steps 1, 3 and 8 need Ollama with qwen3:14b. Qwen (~9 GB) and training (~5 GB) may not fit on one GPU together:
# the script unloads qwen on every server before each training step. Every step is skipped if its output exists,
# so the script can be re-run after an interruption.
#   N_PER_LANG=10000 bash make_labeller_v4.sh
#   OLLAMA_URLS=http://localhost:11434,http://localhost:11435 N_PER_LANG=10000 TRAIN=1 bash make_labeller_v4.sh
#   trial: N_PER_LANG=200 AMBIG_ROUNDS=1 ESENSE_PER_WORD=10 bash make_labeller_v4.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
WORK=${WORK:-$REPO/runs/part3_reader/labeller_v4}
mkdir -p "$WORK/data" "$WORK/lookup_tables"
cd "$WORK"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 RIME_P3_WORK="$WORK"
PYBIN=${PY:-python}
M="$PYBIN -B -m rime.part3_reader.labeller"
N_PER_LANG=${N_PER_LANG:-10000}          # v5 size: 10k Hindi + 10k Tamil
AMBIG_ROUNDS=${AMBIG_ROUNDS:-2}          # Qwen calls per ambiguous word (15 sentences each)
ESENSE_PER_WORD=${ESENSE_PER_WORD:-40}   # English-sense sentences per ambiguous word (11 words)
EPOCHS=${EPOCHS:-5}
QWEN=${QWEN:-qwen3:14b}
OLLAMA_URLS=${OLLAMA_URLS:-}
URL1=${OLLAMA_URLS%%,*}; URL1=${URL1:-http://localhost:11434}
URL2=${OLLAMA_URLS#*,};  URL2=${URL2%%,*}; [ -n "$URL2" ] && [ "$URL2" != "$OLLAMA_URLS" ] || URL2=$URL1
unload_qwen() { for u in ${OLLAMA_URLS//,/ } $URL1; do
                  curl -s "$u/api/generate" -d "{\"model\":\"$QWEN\",\"keep_alive\":0}" >/dev/null || true; done; }
train_gpu() { CUDA_VISIBLE_DEVICES=${TRAIN_GPU:-0} "$@"; }
step() { echo; echo "=== $*  ($(date '+%F %T'))"; }
echo "WORK=$WORK QWEN=$QWEN N_PER_LANG=$N_PER_LANG OLLAMA_URLS=${OLLAMA_URLS:-$URL1}"

step "0 english word list";     [ -s lookup_tables/english_words.txt ] || $M.build_english_words
step "1 messy replies";         if [ -n "$OLLAMA_URLS" ]; then
                                  $M.parallel_generate --records "$N_PER_LANG" --parts "${PARTS:-2}" --seed 42 \
                                    --model "$QWEN" --ollama-urls "$OLLAMA_URLS"
                                else
                                  [ "$(wc -l < data/messy_hi_v5.jsonl 2>/dev/null || echo 0)" -ge "$N_PER_LANG" ] && \
                                  [ "$(wc -l < data/messy_ta_v5.jsonl 2>/dev/null || echo 0)" -ge "$N_PER_LANG" ] || \
                                  $M.generate_messy_diverse_v4_fast --lang both --all --records "$N_PER_LANG" --seed 42 --model "$QWEN"
                                fi
# Steps 3 and 8 are independent: with two servers they run at the same time, one per server.
step "3 + 8 ambiguous and English-sense sentences"
( if [ ! -s ambig_final.jsonl ]; then
    [ -s ambig_raw.jsonl ] || OLLAMA_URL=$URL1 $M.generate_ambig_data --out ambig_raw.jsonl --rounds "$AMBIG_ROUNDS" --model "$QWEN"
    $M.clean_ambig_data ambig_raw.jsonl ambig_gen_clean.jsonl
    cat "$HERE/seed_data/ambig_clean.jsonl" ambig_gen_clean.jsonl > ambig_final.jsonl
  fi ) > step3.out 2>&1 & P3=$!
( [ "${SKIP_ESENSE:-0}" = 1 ] || [ "$(wc -l < esense_raw.jsonl 2>/dev/null || echo 0)" -ge $((ESENSE_PER_WORD * 11)) ] || \
    OLLAMA_URL=$URL2 $M.gen_esense --out esense_raw.jsonl --per-word "$ESENSE_PER_WORD" --model "$QWEN" ) > step8.out 2>&1 & P8=$!
wait $P3 || { tail -20 step3.out; exit 1; }; wait $P8 || { tail -20 step8.out; exit 1; }
tail -3 step3.out step8.out || true
unload_qwen
step "2 first labels";          [ -s mappings_v5_hi.jsonl ] && [ -s mappings_v5_ta.jsonl ] || $M.generate_mappings_v5 --n "$N_PER_LANG"
step "2b auto-fix labels";      if [ ! -s mappings_v5_hi.reviewed ]; then
                                  for L in hi ta; do $M.review_labels mappings_v5_$L.jsonl --show 5 --fix mappings_v5_$L.fixed.jsonl \
                                    > review_v5_$L.txt && mv mappings_v5_$L.fixed.jsonl mappings_v5_$L.jsonl; done
                                  echo reviewed > mappings_v5_hi.reviewed; head -3 review_v5_hi.txt review_v5_ta.txt
                                fi
step "4 relabel";               [ -s train_fixed.jsonl ] || $M.build_labeller_data_1_relabel
step "5 crops";                 [ -s mappings_v6_hi.jsonl ] || $M.build_labeller_data_2_short train_fixed.jsonl mappings_v6_hi.jsonl
if [ "${SKIP_ESENSE:-0}" = 1 ]; then : > esense_rows.jsonl; fi   # quick mode: no English-sense rows, no Labeller_v2
step "6 Labeller_v2";           [ "${SKIP_ESENSE:-0}" = 1 ] || [ -s Labeller_v2/head.pt ] || \
                                  train_gpu $M.train_labeller_v2 --train "$WORK/mappings_v6_hi.jsonl" --out "$WORK/Labeller_v2" --epochs "$EPOCHS" 2>&1 | tee train_v2.log
step "7 formats";               [ -s mappings_v7_fmt.jsonl ] || $M.build_aug_formats mappings_v6_hi.jsonl mappings_v7_fmt.jsonl
step "9 label esense";          [ "${SKIP_ESENSE:-0}" = 1 ] || [ -s esense_rows.jsonl ] || \
                                  train_gpu $M.label_esense esense_raw.jsonl esense_rows.jsonl "$WORK/Labeller_v2"
step "10 v8 / v9";              cat mappings_v7_fmt.jsonl esense_rows.jsonl esense_rows.jsonl esense_rows.jsonl > mappings_v8_hi.jsonl
                                cat mappings_v8_hi.jsonl mappings_v5_ta.jsonl > mappings_v9_hi_ta.jsonl
                                wc -l mappings_v8_hi.jsonl mappings_v9_hi_ta.jsonl
                                sha256sum mappings_v9_hi_ta.jsonl data/messy_hi_v5.jsonl data/messy_ta_v5.jsonl | tee data_sha256.txt
if [ "${TRAIN:-0}" = 1 ]; then
step "11 Labeller_v4";          [ -s Labeller_v4/head.pt ] || \
                                  train_gpu $M.train_labeller_v2 --train "$WORK/mappings_v9_hi_ta.jsonl" --out "$WORK/Labeller_v4" --epochs "$EPOCHS" 2>&1 | tee train_v4.log
fi
step "done"
