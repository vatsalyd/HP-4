# Track 1 - Week 1 handoff

**Team ID:** IIT_9984 | **Language:** Maithili | **Lead:** Part 3 | **Date:** 26 October 2026

## Short proposal

We will build a connected multilingual voice system using permitted Vaani Maithili data, adapted Indic Parler-TTS Pretrained and Seed-VC to speak Hindi, Tamil, Indian English and Maithili in an enrolled speaker's voice. Our lead contribution will fine-tune Qwen3-1.7B for Hindi-English and Tamil-English text preparation, testing character-stream input, limited lookahead and buffering of incomplete words, names, numbers and IDs. We will measure heard fact accuracy, mixed-language correctness and complete-system time to first audio against the fixed Sarvam-m baseline on matched hardware, with a validated Part 4 evaluator supporting development where feasible.

## Part 1 - Data and voice controls

**Precision baseline:** complete pinned Vaani Maithili pool, existing non-empty transcripts and the prescribed exclusions/tag/braces/whitespace cleaning; unchanged original audio, each clip once. Review a retained dev sample to measure precision; the sample does not reduce the full baseline.

**Completed data result:** 259,081 clips scanned; **10,031 pairs, 18.437197 hours, 927 speakers** retained. Manifest SHA-256: `271fdc8a630b9fd8b3a90a30622ab00ff51279d68cdee39ce5224909b6629c36`. These are dataset statistics, not quality scores.

**First precision score:** **0.58 (29/50 pairs)**, from **one native reviewer** checking clean audio, matching spoken words and Maithili language. This is a preliminary development estimate on a sample, not a claim about every retained pair or the official 200-pair test. Server scoring output supplied by the team is recorded in the baseline register.

**Voice baseline:** provisional Indic Parler TTS trained on the baseline manifest. On **5 development clips**, mean Whisper CER is **0.927993**, native intelligibility **3/5**, and binary naturalness **5/5**, with one reviewer and zero detected length caps. Whisper used auto-detection because it has no Maithili token: this is a **disclosed language proxy; judge acceptance pending**. The final voice-gain control must match the final system's recipe and all remaining conditions, including later training, changing only Part 1 data.

**Improvement:** IndicConformer-600M (`mai`) proposes transcripts and helps automatic selection, validated on native-reviewed dev data. Train **ai4bharat/indic-parler-tts-pretrained**, revision `faa38664b5cd23884dfa2a80ecd36a8c10f606e1`, exactly as selected in our scripts. **bodhan-ai/indic-speak** is an optional alternative backbone; Maithili is preview and needs testing. Any backbone switch requires matched baseline/improved-data reruns.

## Part 2 - Voice cloning

**System:** Part 1-adapted Parler TTS + **Plachta/Seed-VC**, offline `seed-uvit-whisper-small-wavenet`, enrollment at most 30 seconds. **Public baseline candidate:** original public `ai4bharat/indic-parler-tts-pretrained` at `faa38664b5cd23884dfa2a80ecd36a8c10f606e1` + public Seed-VC, reusing the downloaded starting weights. Eligibility of this composition awaits judge acceptance. Newly adapted Part 1 weights are not pre-PS public baseline weights.

**Evaluation:** **microsoft/wavlm-base-plus-sv** similarity, **openai/whisper-large-v3** CER and native pronunciation/naturalness checks; report Hindi, Tamil and English separately. Our Part 1 language is additionally checked through Part 1.

<!-- PAGE BREAK -->

## Part 3 - Code mixing: lead contribution

**Fixed baseline:** **sarvamai/sarvam-m (24B)**, revision `01534a53c46f2788e392dbb3d994e0fa8f04d3fd`, at least 4-bit. Use exact Appendix C sole-user prompt and unchanged template, thinking off, greedy decoding, one beam, no repetition penalty and maximum 1,024 new tokens. Pass only generated text, with special tokens removed, to the same pre-Part-3 voice backend.

**Learned approach:** **Qwen/Qwen3-1.7B**, fine-tuned for Hinglish and Tamil-English reading with thinking disabled. Compare full context, lookahead and entity-buffering variants. Preserve facts and committed chunks; measure complete text-plus-voice latency without assuming a streaming speedup. Whisper-large-v3 is an ASR diagnostic, not the text frontend. Generate model-produced training labels only with open models; record checkpoints, prompts, settings, sizes and compute.

## Part 4 - Hindi/Tamil evaluator

**First-score baseline run:** UTMOS22 strong through public SpeechMOS v1.2.0 for naturalness; WavLM Base Plus SV for speaker similarity; `1 - min(1, Whisper CER)` as a temporary pronunciation proxy. This ASR proxy does not establish sound-level accuracy; judge approval remains pending. IndicConformer (`hi`/`ta`) is a later pronunciation candidate, not the evaluator used for these first scores.

**Later development:** use **ai4bharat/MANGO** Hindi/Tamil for quality diagnostics; it was not used for these first correlations. Its MUSHRA ratings do not replace identity or word-contrast labels. **Minimal-pair word-decision method/labels:** __________. It must identify the heard target, contrast or `unclear`.

## First development results

Dataset totals and Parts 1, 2 and 4 first scores come from team-supplied server output. Tamil CER is provisional due to one ASR token cap. Part 2 has one binary sheet per language; Part 4 has one 1-5 rating per criterion per clip. Distinct reviewer counts and qualifications are unrecorded. Part 3 remains deferred. No fixed dev-set size is specified.

| Part | First development result | Value | Sample / protocol |
|---|---|---|---|
| 1 | Baseline pair precision | **0.58 (58%)** | 50 sampled pairs; 1 native reviewer; 29 pass all three checks |
| 1 | Mean per-item Whisper CER | **0.927993 (92.80%)** | 5 clips; large-v3; auto-detection language proxy; approval pending |
| 1 | Native intelligibility / naturalness | **60% (3/5) / 100% (5/5)** | 1 native reviewer; binary checks; 0 length caps; not MOS/CMOS |
| 2 | Raw WavLM cosine; Hindi / Tamil / English | **0.867754 / 0.873448 / 0.823403**; mean **0.854868** | 9 outputs, 3 per target language; no matched real-reference normalization |
| 2 | Mean per-item Whisper CER; Hindi / Tamil / English | **16.43% / 107.21% provisional / 3.74%** | 3 clips each; matching forced language; Tamil: 1 ASR token cap, all items retained, raw CER unclamped |
| 2 | Binary listening; Hindi / Tamil / English | **Natural: 2/3, 2/3, 2/3. Pronunciation: 1/3, 2/3, 3/3.** | 1 sheet per language; preliminary pass rates, not CMOS; reviewer details unrecorded |
| 3 | Heard facts / mixed-language pass / first-audio latency | **Pending** | Fixed Sarvam-m run deferred until more VRAM is available; no measured score |
| 4 | Spearman; Hindi / Tamil | **Naturalness 0.50 / 1.00; pronunciation 0.50 / -0.50; identity -0.866 / 0.866. Mean 0.25.** | 3 clips/language, 1 rating/criterion/clip; pronunciation proxy, 1 inherited ASR cap; word/ranking unavailable; not official points |

**Pending for Week 1:** Part 3 first scores, deferred for hardware; baseline/proxy approval, Maithili Whisper fallback approval and reviewer details. Parts 1, 2 and 4 first numbers are recorded with the stated limitations. Part 4 word/ranking measures have no suitable items in this tiny dev check; they remain unmeasured.

**Judge approval / Discord submission:** __________

**Checkpoint register:** [Track_1_Week_1_Baselines.md](Track_1_Week_1_Baselines.md) contains full immutable revisions, artifact filenames and source links. **Authority:** clarified PS p. 1, pp. 5-6, 9, 20-21 and Appendix C. New Maithili speech remains Vaani-only; all other controlled-comparison conditions and compute must be recorded.
