# Labeller_v4: generate training data, fix it, train it

> **Repository note (2 December 2026).** This guide was written for the HP4 workspace (`~/HP4`, scripts next to the
> data). In this repository the scripts are modules: run `python -m rime.part3_reader.labeller.<script>` with
> `PYTHONPATH=<repo>/src` from a run folder (default `runs/part3_reader/labeller_v4`), or use `make_labeller_v4.sh`,
> which does that. `trial/` and `hp4_bundle/` are not in the repo; the 128 seed rows are in `seed_data/`.
> Cluster run with both GPUs: [docs/Part_3_Labeller_Cluster_SSH.md](../../../../docs/Part_3_Labeller_Cluster_SSH.md).

Labeller_v4 is the token labeller used by `create_gold_labels_finetuned_v4.py`:
MuRIL-base-cased encoder (first sub-word of each word) + character CNN (kernels 3, 5) + script embeddings → MLP → CRF.
11 labels: `Abbrev Amount Date E Email H ID Name Num T Time`.

No other labelling model is used anywhere. The first labels of the training data come from **regex rules + Qwen3's
own word tags**; after that only our own MuRIL Labeller (v2, then v4) labels anything.

---

## 0. One-time setup

```bash
cd ~/HP4
conda activate DeepfakeBench            # any env with torch (CUDA) + transformers
pip install pytorch-crf english-words   # torchcrf + the English word list
ollama serve &                          # if not already running
ollama pull qwen3:14b                   # already done on this machine (digest bdbd181c33f2)
```

MuRIL (`google/muril-base-cased`) is already in `~/.cache/huggingface`. The trainer uses it automatically.

Check the code works (≈1 minute, uses the 15 test replies in `trial/`):

```bash
cd ~/HP4/trial
python train_labeller_v2.py --train $PWD/mappings_v9_hi_ta.jsonl --out $PWD/Labeller_v4_test --epochs 3 --val_frac 0.15
```

Verified on 2026-12-02: trains on the GPU (peak 4.45 GiB of 8 GiB), accuracy rises every epoch, the saved model loads
in `create_gold_labels_finetuned_v4.py --labeller trial/Labeller_v4_test`.

---

## 1. Time budget (read this first if you have ~2 hours)

### Training time for the full-size model (measured on this laptop, RTX 5060 8 GB)

Measured 2026-12-02: **0.14–0.15 s per training step** (batch 16, MuRIL-base, fp16), GPU 76 % busy, peak 4.46 GiB.
The original Labeller_v4 run on the 12 GB machine had the same speed (2,090 steps in 294 s per epoch).

| Model | Rows | Steps / epoch | Per epoch | 5 epochs (default) |
|---|---|---|---|---|
| Labeller_v4 (`mappings_v9_hi_ta.jsonl`) | 35,200 | 2,090 | ≈ 5–6 min | **≈ 25–35 min** |
| Labeller_v2 (`mappings_v6_hi.jsonl`, interim) | 24,100 | 1,430 | ≈ 3.5–4 min | ≈ 18–22 min |

(The upper end allows for longer sentences than the 14-word test rows.) Rule of thumb:
`minutes ≈ rows / 16 × 0.15 s × epochs / 60`. Training is not the bottleneck; **generating the data with Qwen is**:
20,000 replies at ~200 per hour is ~100 hours on this GPU with qwen3:14b.

### If you have only ~2 hours

Measured on this laptop (RTX 5060, 8 GB): `qwen3:14b` does not fit in 8 GB, so Ollama runs it 35 % CPU / 65 % GPU at
**~8 tokens/s ≈ 15–20 s per accepted Hinglish reply ≈ 200 replies per hour**. The original v5 set was 10,000 replies
per language. You cannot reach that in 2 hours with this model on this GPU.

| Phase | Time | What you get |
|---|---|---|
| Generate (Qwen) | ~70 min | ≈ 120 Hindi + 120 Tamil replies at qwen3:14b speed |
| Label + fix + augment | ~5 min | rows × ~2.3 after crops and format augmentation |
| Train Labeller_v4 | ~5–10 min | 5 epochs on a few thousand rows |
| Check | ~10 min | `review_labels.py`, a few `--text` probes |

Ways to get more data in the same time (pick before you start):

* **Smaller Qwen that fits fully on the GPU**, e.g. `ollama pull qwen3:8b` (~5 GB). Not measured here; it should be
  several times faster because nothing runs on the CPU. Pass `QWEN=qwen3:8b`. Record the model and digest in
  `data_manifest.csv` (Part 3 rule: freeze and report every LLM that generates training data).
* **`SKIP_ESENSE=1`** skips the English-sense sentences and the interim Labeller_v2 training (saves ~20–40 min).
  Cost: English-sense ambiguous words (`call me`, `do not`, `yoga mat`) will be weaker.
* **`AMBIG_ROUNDS=1`** (10 Qwen calls, ~15 sentences each).
* Run the generator on a bigger GPU machine if you have one; everything else is fast.

Quick 2-hour run (Hindi + Tamil, no English-sense step):

```bash
cd ~/HP4
N_PER_LANG=120 AMBIG_ROUNDS=1 SKIP_ESENSE=1 EPOCHS=5 bash make_labeller_v4.sh 2>&1 | tee run.log
```

Every step is skipped when its output file already exists, so you can stop it (Ctrl-C) and re-run; it continues.
To stop generation early and train on what you have: Ctrl-C, then lower `N_PER_LANG` to the number of lines in
`data/messy_hi_v5.jsonl` / `data/messy_ta_v5.jsonl` (`wc -l data/*.jsonl`) and re-run the same command.

Full-size run (as originally done, many hours):

```bash
N_PER_LANG=10000 bash make_labeller_v4.sh 2>&1 | tee run.log
```

---

## 2. Generating the training data, step by step

`make_labeller_v4.sh` runs these in order. You can also run them by hand.

| # | Command | Output | Notes |
|---|---|---|---|
| 0 | `python build_english_words.py` | `lookup_tables/english_words.txt` | word list for the abbreviation and label checks |
| 1 | `python generate_messy_diverse_v4_fast.py --lang both --all --records N --seed 42` | `data/messy_hi_v5.jsonl`, `data/messy_ta_v5.jsonl` | Qwen3 writes agent replies in 4 sectors. The facts (name, ID, ₹ amount, date, time, count) are fixed by the script and must appear verbatim. Hinglish replies come back **tagged** (`aapka\|H refund\|E`); tags are stored in `qwen_tags`. |
| 3 | `python generate_ambig_data.py --out ambig_raw.jsonl --rounds 1` then `python clean_ambig_data.py ambig_raw.jsonl ambig_gen_clean.jsonl` | `ambig_final.jsonl` (= old 128 cleaned rows + new) | Hindi-sense and English-sense sentences for `me to do hi par mat tab jab din lag ban`, labelled by Qwen, cleaned by script |
| 8 | `python gen_esense.py --out esense_raw.jsonl --per-word 40` | `esense_raw.jsonl` | English-sense sentences with a required cue (`call me`, `yoga mat`, `flu jab` ...) |
| 2 | `python generate_mappings_v5.py --n N` | `mappings_v5_hi.jsonl`, `mappings_v5_ta.jsonl` | **first labels, no model**: regex rules for entities, Tamil script → T, Hindi H/E from Qwen's tag |
| 2b | `python review_labels.py mappings_v5_hi.jsonl --fix ...` | corrected `mappings_v5_*.jsonl`, `review_v5_*.txt` | automatic fixes, see section 3 |
| 4 | `python build_labeller_data_1_relabel.py` | `train_fixed.jsonl` | ambiguous-word context rules (`gold_rules.apply_ambig_rules`), junk rows dropped, rows equal to `dev_ambig.jsonl` dropped |
| 5 | `python build_labeller_data_2_short.py train_fixed.jsonl mappings_v6_hi.jsonl` | `mappings_v6_hi.jsonl` | + two 4–8 word crops per row |
| 6 | `python train_labeller_v2.py --train mappings_v6_hi.jsonl --out Labeller_v2` | `Labeller_v2/` | only needed to label step 9 |
| 7 | `python build_aug_formats.py mappings_v6_hi.jsonl mappings_v7_fmt.jsonl` | `mappings_v7_fmt.jsonl` | Rs., dd-mm-yyyy / dd.mm.yyyy, 20 extra abbreviations, decimals, ordinals, `500mg`, unit words, emails (label `Email`). `$`, ISO dates and GB/MB are held out on purpose |
| 9 | `python label_esense.py esense_raw.jsonl esense_rows.jsonl Labeller_v2` | `esense_rows.jsonl` | Labeller_v2 labels the words, the ambiguous word is forced to E, pseudo-English rows dropped |
| 10 | `cat mappings_v7_fmt.jsonl esense_rows.jsonl esense_rows.jsonl esense_rows.jsonl > mappings_v8_hi.jsonl`<br>`cat mappings_v8_hi.jsonl mappings_v5_ta.jsonl > mappings_v9_hi_ta.jsonl` | `mappings_v9_hi_ta.jsonl` | the final training file |

Training-file format (one JSON per line). Every whitespace token needs a label; rows with an unlabelled token are skipped by the trainer:

```json
{"id": "hi_banking_000010", "lang": "hi",
 "text": "Janani ji, aapka ₹1,25,000 REF343098 refund 5 din baad ho jayega.",
 "mapping": {"Janani": "Name", "ji,": "H", "aapka": "H", "₹1,25,000": "Amount", "REF343098": "ID",
             "refund": "E", "5": "Num", "din": "H", "baad": "H", "ho": "H", "jayega.": "H"}}
```

Label conventions (keep them consistent, the model learns exactly these):

| Label | Use for | Examples |
|---|---|---|
| H | Hindi word in Roman script | `aapka hai karo mil naye` |
| T | Tamil-script word (Tamil names in Tamil script are T in the original data) | `உங்கள் பூஜா,` |
| E | English word, also English stem + Tamil suffix | `refund check process-ல` |
| Name | person / place name in Latin script | `Rahul Chennai` |
| Abbrev | abbreviations, AM/PM, unit words after a number | `OTP KYC ID PM cm kg` |
| ID | reference numbers, OTPs, phone numbers, any digit string ≥ 1000 | `UPI494330 482913 1800-123-4567` |
| Amount | currency amounts | `₹1,250 Rs.450 ₹2.5lakh` |
| Date / Time | `07/12/2026` / `10:30` (the following AM/PM is Abbrev) | |
| Num | numbers < 1000, ranges, decimals, ordinals, glued units | `3 2-3 8.5 3rd 500mg` |
| Email | an email / UPI ID as one token | `priya123@okaxis` |

---

## 3. Correcting the wrong parts of the data

Do this after step 2 (first labels) and again on `mappings_v9_hi_ta.jsonl` before training.

### 3.1 Automatic report + fixes

```bash
python review_labels.py mappings_v5_hi.jsonl                      # report only
python review_labels.py mappings_v5_hi.jsonl --only H>E --show 50  # look at one error type
python review_labels.py mappings_v5_hi.jsonl --fix fixed.jsonl && mv fixed.jsonl mappings_v5_hi.jsonl
```

| Code | Problem | Fix applied by `--fix` |
|---|---|---|
| `ENT` | token has an entity shape (₹ amount, date, time, email, ID, small number) but another label | the shape's label |
| `H>E` | Qwen tagged an English word as Hindi (`months`, `lock`, `add` in the test run) | → E |
| `E>H` | known romanised-Hindi word labelled E | → H |
| `NAME` | `Name` on a lowercase word | report only, fix by hand |

The ambiguous words `me to do hi par mat tab jab din lag ban` are never changed here. Step 4 decides them from
context (in the test run it turned 5 wrong `me`=E into H: `account me` = में).

`make_labeller_v4.sh` runs `--fix` on both languages automatically (step 2b) and saves the report in `review_v5_*.txt`.
**Read the report**: if a "fix" is wrong for some word (e.g. a Hindi word that is also an English dictionary word,
such as `kal`, `bas`, `log`), add that word to `_HINDI_ROMAN` in `generate_mappings_v5.py` and re-run steps 2–2b.

### 3.2 Fix a specific word everywhere (by hand)

```bash
python - <<'EOF'
import json
FIX = {"months": "E", "naye": "H"}            # word (without punctuation, lowercase) -> correct label
P = ",.;:!?\"'()"
rows = [json.loads(l) for l in open("mappings_v5_hi.jsonl", encoding="utf-8")]
for r in rows:
    for tok in list(r["mapping"]):
        if tok.strip(P).lower() in FIX:
            r["mapping"][tok] = FIX[tok.strip(P).lower()]
with open("mappings_v5_hi.jsonl", "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
EOF
```

### 3.3 Remove bad rows

* Rows where Qwen repeated words (`jab jab jab ...`) are removed by step 4.
* Rows where one token string needs two labels in the same sentence (e.g. `to` once Hindi, once English) cannot be
  stored in the `mapping` dict; drop them: `grep -v '"id": "hi_banking_000123"' file > new`.
* Rows with Devanagari or broken script were already rejected by the generator.

### 3.4 Known systematic errors to look for

| Seen in | Error | What to do |
|---|---|---|
| Qwen tags | English word tagged H (`months lock add`) | `review_labels.py --fix` |
| first labels | `me` labelled E because `me` is in the English list | step 4 (relabel) fixes it |
| `gold_rules._LAG_H` | misses `skta sake sakte jaye`; step 4 blocks lag H→E flips for this reason | leave as is or extend `_LAG_H` |
| old Labeller_v4 | Hindi words next to English words labelled E (`mil naye gaadi`) | Qwen's own tags (now used) help; check `E>H` in the report |
| Tamil | English stem + suffix is E (`process-ல`), entity + suffix keeps the entity label (`ID-ல` = Abbrev) | keep |

---

## 4. Training

```bash
cd ~/HP4
curl -s localhost:11434/api/generate -d '{"model":"qwen3:14b","keep_alive":0}'   # free the GPU from Qwen first
python train_labeller_v2.py --train $PWD/mappings_v9_hi_ta.jsonl --out $PWD/Labeller_v4 2>&1 | tee train_v4.log
```

Defaults are the original Labeller_v4 settings: 5 epochs, batch 16, lr 3e-5 (encoder) / 1e-3 (head), 5 % of rows
held out for validation, casing augmentation 0.5, seed 42. Useful flags: `--epochs`, `--bs` (lower to 8 if you run
out of GPU memory), `--muril` (local folder or `google/muril-base-cased`).

What the log shows:

```
rows=35200 used=35193 skipped(unlabelled tokens)=7 labels={'Abbrev': 0, ..., 'Time': 10}   <- 11 labels expected
ep1 step100/2090 loss=27.4677 ...          <- loss falls fast in the first few hundred steps
== epoch 1 val_token_acc=0.9970 ...
saved best -> Labeller_v4 (val acc ...)    <- the best epoch is saved
DONE best_val=0.9982 ...                   <- original full-size result
```

Check `labels=` lists all 11 labels; a missing `T` means no Tamil rows, a missing `Email` means step 7 did not run.
With a small dataset expect a lower validation accuracy; it is measured on a 5 % split of your own data, so it is an
optimistic number.

Output folder: `Labeller_v4/config.json` (label and character maps), `head.pt` (CNN + MLP + CRF), `encoder/`
(fine-tuned MuRIL + tokenizer), `train.log`.

### After training

```bash
python eval_labeller.py --model Labeller_v4 --data dev_ambig.jsonl        # if you still have a dev file
python create_gold_labels_finetuned_v4.py --text "Rahul ji, aapka OTP 482913 hai, share mat karo." --lang hi
python create_gold_labels_finetuned_v4.py --n 50 --seed 42 --out-dir gold_v4
```

`--text` prints every token with its label, so you can see labelling mistakes directly. Hindi words (H) stay in Roman
script until IndicXlit is plugged in (section 5).

---

## 5. Plug in the fine-tuned IndicXlit + reranker, then create the final file

`create_gold_labels_finetuned_v4.py` loads the Hindi transliteration stage **automatically** when the files below
exist in `~/HP4` (same stage as v3 and the report: fine-tuned IndicXlit in CTranslate2, beam 10 → unigram rerank →
variant fallback → bigram context stage). Nothing to edit in the script.

### 5.1 Find the latest files (old machine `/home/cse/hp4`, a backup disk, or a teammate's copy)

```bash
find / -type d -name "finetuned_ct2_v2" 2>/dev/null                       # the fine-tuned IndicXlit (CT2)
find / \( -name "hi_bigram_mix30.pkl" -o -name "hi_unigram.pkl" \) 2>/dev/null   # unigram + bigram count tables
find / -path "*reranker/hi_xlit.py" 2>/dev/null                            # the reranker code
ls -la --time-style=long-iso <found>/reranker/                             # take the NEWEST copy
```

What each piece is and what it must contain:

| Piece | Must contain | Notes |
|---|---|---|
| fine-tuned IndicXlit | `finetuned_ct2_v2/model.bin`, `config.json`, source/target vocabularies | fine-tuned on sk-community/romanized_hindi (369,190 pairs), exported to CTranslate2. Use `finetuned_ct2_v2`, not the older `finetuned_ct2` |
| reranker code | `reranker/__init__.py hi_xlit.py unigram_rerank.py bigram_rerank.py xlit_variants.py` | take the newest `hi_xlit.py` (the last one had `FINAL_VOWEL_GUARD`). The copies in `hp4_bundle/hp4/reranker/` are older but work |
| bigram (+ unigram) table | `reranker/hi_bigram_mix30.pkl` (Wikipedia + subtitles ×30; 772,975 words, 2,055,473 bigrams) | the single table for both stages. `hi_unigram.pkl` is only a fallback |

If the `.pkl` tables are lost, rebuild them (slow, one time) with the bundle scripts:

```bash
wget -P /tmp https://dumps.wikimedia.org/hiwiki/latest/hiwiki-latest-pages-articles.xml.bz2
pip install wikiextractor && python -m wikiextractor.WikiExtractor /tmp/hiwiki-latest-pages-articles.xml.bz2 -o /tmp/wiki_out --no-templates -q
cat /tmp/wiki_out/*/* > /tmp/hi_wiki.txt
wget -O /tmp/hi.txt.gz https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/mono/hi.txt.gz && gunzip -f /tmp/hi.txt.gz && mv /tmp/hi.txt /tmp/hi_subs.txt
python hp4_bundle/hp4/build_hi_bigram.py /tmp/hi_wiki.txt reranker/hi_bigram_mix30.pkl --extra /tmp/hi_subs.txt:30
```

If the fine-tuned CT2 model is lost, it has to be re-fine-tuned (Fairseq, Python 3.8) and re-exported; that
bundle (`indicxlit_ct2_finetune/`) is not in `hp4_bundle`.

### 5.2 Put them in place

```bash
cd ~/HP4
mkdir -p indicxlit_ct2_finetune reranker
cp -r <found>/finetuned_ct2_v2 indicxlit_ct2_finetune/
cp <found>/reranker/{__init__.py,hi_xlit.py,unigram_rerank.py,bigram_rerank.py,xlit_variants.py} reranker/
cp <found>/reranker/hi_bigram_mix30.pkl reranker/          # + hi_unigram.pkl if you have it
pip install ctranslate2
```

Final layout:

```
~/HP4/
  create_gold_labels_finetuned_v4.py  utils.py  gold_rules.py  labeller_model.py
  Labeller_v4/                         <- your trained labeller (section 4)
  indicxlit_ct2_finetune/finetuned_ct2_v2/
  reranker/  __init__.py hi_xlit.py unigram_rerank.py bigram_rerank.py xlit_variants.py hi_bigram_mix30.pkl
  data/messy_hi_v5.jsonl  data/messy_ta_v5.jsonl   <- or pass --hi / --ta
```

### 5.3 Check and create the final file

```bash
python create_gold_labels_finetuned_v4.py --text "Aapka refund kal tak mil jayega, tension mat lijiye." --lang hi
```

The log must say `[xlit] fine-tuned IndicXlit (CT2) ready` and the Hindi words must come out in Devanagari
(`आपका refund कल तक मिल जाएगा ...`). If it says `not found — H tokens stay Roman`, a path in 5.2 is wrong.
Other locations: `--xlit-ct2 /path/to/finetuned_ct2_v2`. The `reranker/` folder must sit next to the script.

Then the final gold file (Hindi + Tamil):

```bash
python create_gold_labels_finetuned_v4.py --n 50 --seed 42 --out-dir gold_v4 2>&1 | tee gold_v4_run.log
```

The run log's first line shows `rules=on  IndicXlit=on  context=on  variants=on`. Outputs:
`gold_v4/pairs_finetuned_v4_hi.jsonl` and `gold_v4/pairs_finetuned_v4_ta.jsonl`, rows `{id, lang, messy, clean, notes}`.
Use `--n` with the number of rows you want (all rows: a number ≥ the file size), `--hi/--ta` for other inputs.
Flags from v3 are back: `--no-ctx`, `--no-variants`, `--beam 10`, `--ctx-margin`, plus `--no-xlit` and `--no-rules`
for the ablations.

Verified on 2026-12-02 with the bundle's `reranker/` code, a stand-in translator and a tiny count table: Hindi words
were converted and the context stage ran (`share mat karo` → `शेयर मत करो`). Not yet run with the real CT2 model and
`hi_bigram_mix30.pkl`, because those files are not on this machine.

---

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `CUDA out of memory` while training | Qwen is still loaded: run the `keep_alive:0` curl above, or `--bs 8` |
| `No module named 'torchcrf'` | `pip install pytorch-crf` |
| Hugging Face connection errors | MuRIL is cached; run with `HF_HUB_OFFLINE=1` |
| generator prints many `rejected scenario (bad tags)` | Qwen broke the `word\|H` format; normal at a low rate, the script retries |
| `skipped(unlabelled tokens)` is large | rows whose `mapping` misses a token; run `review_labels.py` and fix the generator step that wrote them |
| `ollama: could not connect` | `ollama serve &` |
| `[xlit] ... not found — H tokens stay Roman` | IndicXlit or reranker files missing, see section 5 |
| `No module named ctranslate2` | `pip install ctranslate2` |
