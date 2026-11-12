<!--
Rime Track 1 — Mid-term Report (working markdown source for report.pdf).

SUBMISSION RULES (do not remove before packaging):
- Max 6 pages of main content; references do not count.
- No appendix at the midterm.
- Any clear, readable layout works; no fixed template is required.
- Anonymity is a strict penalty: nowhere in body, figures, captions, references,
  acknowledgments, filenames, or PDF metadata (author/title/producer) may the
  IIT name or `IIT_9984` appear. Use the registered team code only.
- Grep before export: `rg -ni 'iit|9984|anthropic|claude' contributed/report.md`
  must return nothing before converting to report.pdf.
- Scrub PDF metadata (`exiftool -all= report.pdf` or equivalent) after export.

AUTHORING NOTES FOR THE HUMAN EDITOR (strip before PDF export):
- Parts 2/3/4 pipelines are not frozen. Where this draft names a "current"
  system or measure for those parts it is the leading candidate only, marked
  explicitly as "candidate (not frozen)".
- Every number in this report traces to a PDF in the Nov 9 research resources
  bundle. The in-text pointers like [FP§1] refer to:
    FP  = Part1_Final_Pipeline_Report.pdf (9 Nov)
    RR  = Part1_Report.pdf (29 Oct – 8 Nov)
    DFN = Part1_DFN_10k_Test_Maithili_2026-11-07.pdf
    R12 = Part1_Run1_Run2_Results_Maithili_2026-11-08.pdf
    CON = Part1_Conclusions_Maithili_2026-11-08.pdf
    GDS = Part1_Run1_Run2_Summary_GD_Maithili_2026-11-09.pdf
    P2  = Part2_Voice_Pipeline_Report2.pdf
    P3  = Part3_Pipeline_Report.pdf (Nov 2026; its header names the institute —
          never copy that header, its title block or its filename into the PDF)
    P4  = RIME_Part4_full_evaluation_results.zip (150 clips)
    CMP = Part1_Completion_vs_Baseline_Maithili_2026-11-10.pdf (supersedes FP
          numbers: Balanced = 27,571 pairs / 44.26 h, sha d64f7f33…; its header
          carries the internal team ID and a member name — never copy them)
    P2E = part2_eval_report.md (10 Nov; P1_B_TTS vs P1_I_TTS Whisper CER on
          part2_dev_open_v1; internal data-scale comparison, NOT results.csv)
    P4P = Part4_Implementation_Plan_Sections_1_to_9_2.md (Part 4 test-set
          design; audio NOT generated yet)
- Plan A is the team's Part 2 plan (CMP §6, 10 Nov). Confirm before export:
  (d) P2E says recipe R.2 ran in bfloat16 on V100s, which lack native bf16 —
  confirm the actual precision with the Part 2 owner and correct §2.2 if
  it was FP16; (e) the P2E pair trained 1 epoch each (1,254 vs 3,447 steps),
  so data volume and step count are confounded — the text says so; keep it.
- Part 3 final plan is still due. §2.3/§4/§5 describe what was built and measured;
  the learned reader (required by the PS) is the open item. Do not describe the
  rule + IndicXlit/MixLID labeler as the learned contribution — it is the label
  generator. The 50-pair EM numbers are internal dev metrics, NOT PS measures,
  and do not go into results.csv.
- Before export, confirm with the Part 3 owner: (a) who wrote the gold side of
  devset_hi/ta.jsonl and that it was not produced by the pipeline being scored;
  (b) that no Qwen3-generated training reply overlaps contributed/part_3 inputs;
  (c) IndicBART dev EM if available (P3 gives only "comparable").
  Delete the [tag] pointers before the PDF export; they are review aids.

SCORING ANCHORS (page budget suggestions assume 6 pages main content):
- §1 Problem Framing & Prior Work        → 10 pts → ≈ 1.5 pages
- §2 Approach (per part)                 →  — pts → ≈ 1.0 page   (sets up §3–§5)
- §3 Baselines & Evaluation Setup        →  5 pts → ≈ 1.0 page
- §4 Early Results                       → ┐
- §5 Failure Analysis & Revised Plan     → ┘ 10 pts combined → ≈ 2.0 pages
- §6 Your Choices                        →  — pts → ≈ 0.3 page  (judges reward clarity)
- §7 Part 4 TTS systems                  → required explicit list
- References                             → unlimited, not in 6-page count
-->

# Rime Track 1 — Mid-term Report

**Team:** `{{TODO: registered team code — NOT IIT_9984}}` · **Track:** 1
**Part 1 language:** Maithili (`mai`) · **Lead research part:** Part 3

---

## Abstract

We address Rime Track 1 — a four-stage Maithili-English-Hindi-Tamil speech pipeline — by first solving the hardest upstream constraint: assembling a clean Maithili (audio, transcript) corpus "from almost nothing." Starting from the ARTPARK-IISc Vaani Maithili release (rev `9e6ed4f9`, 259,081 clips, ~466 h, only ~21 h human-transcribed), we build a reproducible pipeline — pyannote VAD → IndicConformer-600M RNN-T → deterministic parsing → RESPIN-Maithili / RESPIN-Hindi KenLM language scoring → multi-model inference agreement selection — that transcribes the full pool in ~5 h on 2× V100 with 0 failures [FP§1, R12§1]. The resulting **Balanced manifest contains 27,571 pairs / 44.26 h of selected (audio, transcript) data** (2.4× the 18.44 h frozen baseline manifest; 34.5 h of it is audio the baseline does not contain), of which 5,693 pairs use Vaani human transcripts and 21,878 pairs come from clips on which two independent ASR models agreed [CMP §1–2]. On a paired 15-clip native-gold subset our selected text has lower character-error (13.3% vs 16.0%) than the frozen baseline's human Vaani text [CON]. Listener precision — the official Part 1 measure — is scheduled but not yet measured at submission time; we report CER as supporting evidence and state the gap explicitly. For Part 2 we keep the Indic Parler-TTS + Seed-VC cascade and fine-tune Parler on the Part 1 data; a first measurement shows that Maithili-only fine-tuning damages the other languages (Whisper CER on Tamil rises from 0.17 to 1.50 when the Maithili training data grows from 10k to 27.6k pairs), so the training recipe will add Hindi, Tamil and English data before the freeze [P2E]; for Part 3 (our lead research part) we built a 2,500-reply-per-language synthetic code-mixed corpus and a gold-label pipeline whose per-language labelers reach 78% (Hindi–English) and 94% (Tamil–English) exact match on 50-pair internal dev sets, up from 42% and 78% for raw IndicXlit — these labels are the training signal for the learned reader, which is not yet trained; for Part 4 we have a pinned evaluation harness (UTMOS22 naturalness, Whisper-large-v3 CER proxy for pronunciation, WavLM-base-plus-sv speaker similarity) whose public-proxy alignment we measured on a 150-clip pilot (Hindi–Tamil), and a designed Part 4 test set of 36 prompts per language rendered by IndicF5, DhVaani-0.5, our Part 2 system and a human speaker (144 clips per language, 20 minimal-pair prompts per language).

---

## 1 Problem Framing & Prior Work  <sub>(10 pts)</sub>

### 1.1 Task and setting

Rime Track 1 ships a cross-lingual speech agent for low-resource Indian languages: a voice-driven loop that must (i) ingest and transcribe source audio in a chosen low-resource language — Maithili, for us — where the largest available corpus (Vaani) carries only a 4.5% human-transcribed slice; (ii) convert any speaker's voice across English, Hindi and Tamil without per-direction specialists; (iii) read mixed-language agent replies naturally, including amounts, dates, times, IDs and names in Appendix-B readings; and (iv) be scored by an automated per-clip evaluator and by blind native-listener audits. The dominant real-world constraint is **data scarcity under label noise** — the available Maithili audio is abundant but roughly 1 in 5 recorded clips is actually Hindi, and the human transcripts that do exist disagree with blind native re-review ~42% of the time [CON §3, RR §3]. Everything downstream — TTS voice quality, mixed-language reading fidelity — inherits whatever cleanliness we can recover at this upstream step.

### 1.2 Relevant prior work

We group prior work by the sub-problem each piece informs:

**(a) Low-resource Indic ASR.**  Open ASR coverage for Maithili is thin. OpenAI's Whisper-large-v3 does not list Maithili as a supported language and was dropped after a sanity check [RR §2]. AI4Bharat's **IndicConformer-600M** [1] gives both CTC and RNN-T decoders over 22 Indic languages including Maithili; on our 94-clip calibration RNN-T reached 28.97% WER / 14.59% CER vs 30.73% / 15.25% for CTC, so RNN-T became the base ASR. A second, independent model, the public **Maithili w2v-BERT 2.0** checkpoint [19] (built on w2v-BERT [2]; MIT, published Jan 2026), is used only at inference for cross-model agreement [CMP §1].

**(b) Language identification over close Indo-Aryan languages.**  **GlotLID** [3] (text LID over ~2,000 languages) and the Vaani-LID audio model were both evaluated; on 144 native-labelled clips text GlotLID achieved AUC 0.906 [0.845–0.956] against 0.909 for our RESPIN-KenLM ΔL score, while the audio Vaani-LID was near chance (0.58–0.67) [R12 §2]. The CSALT/RESPIN release [4] from IISc (Sept 2024, CC-BY-4.0) gave us **matched Maithili and Hindi KenLMs** that do not overlap Vaani training text — the critical property our previous Vaani-trained KenLM lacked.

**(c) Indic TTS and voice conversion.**  AI4Bharat **Indic Parler-TTS** [5] provides native synthesis for 11 Indian languages but is targeted at Indic outputs; combined with **Seed-VC** [6] for timbre transfer it gave good English→Hindi and English→Tamil but unsatisfactory Hindi→English [P2]. Fine-tuning a multilingual TTS on one new language risks catastrophic forgetting of the others; we measure this directly for Maithili in §4. **IndicF5** [20] and **DhVaani-0.5** [21] (fine-tuned from the ZipVoice flow-matching TTS [22]) are reference-conditioned Hindi/Tamil TTS systems that we use as independent generators in the Part 4 test set.

**(d) Automated TTS evaluation.**  We evaluate our Part 4 pipeline with Tarepan's SpeechMOS **UTMOS22-strong** [7] (reimplementation of UTMOS22 [8]) for naturalness; Whisper-large-v3 CER as a pronunciation proxy; and Microsoft **WavLM-base-plus-sv** [9] cosine similarity for speaker similarity. Public-proxy Spearman correlations to human intelligibility on a 150-clip Hindi/Tamil pilot are ρ ≈ 0.29 (Hindi) and 0.38 (Tamil) for the pronunciation proxy and ρ ≈ 0.03 / 0.23 for naturalness [P4].

**(e) Code-mixed text normalisation and transliteration.**  AI4Bharat **IndicXlit** [13], trained on the **Aksharantar** corpus [14] (with Google's **Dakshina** [15] as a further romanised-Indic lexicon), transliterates romanised Indic words into native script but has no notion of which tokens in a mixed sentence are English. **MixLID** [16] labels the language of each token in code-mixed text. **IndicBART** [17] is a multilingual seq2seq model for Indic generation tasks, the natural starting point for a learned text-to-reading model.

<!-- Figure 1: optional. If used, show named baselines on 2 axes — language coverage (Indic-only vs multilingual incl. English) × output type (ASR / TTS / VC / evaluator). Delete the ref if the figure is not produced. -->

![Figure 1 — Prior-work landscape positioning the systems cited in §1.2 against the Rime task axes.](figures/fig1_prior_work_landscape.png)

### 1.3 Precise gap in prior work

For the Maithili setting, **no published system reports blind-listener precision on an at-scale (audio, transcript) corpus built from Vaani while rejecting Hindi contamination and label noise.** The frozen Week-1 baseline (`baseline_pipeline_manifest.csv`, SHA-256 `271fdc8a…`) uses only the ~18.4 h / 10,031 clips with existing human transcripts and inherits whatever error those transcripts carry — on a 50-clip listener spot-check it passes only 29/50 = 58% [DFN §3]. No prior publication measures how far that precision can be preserved or beaten while adding an order of magnitude more hours. The gap is therefore a measurable one: *given the Vaani Maithili pool, how many hours of (audio, transcript) pairs can be delivered at ≥ 58% listener precision, and how does transcript accuracy — not language identification — bound that answer?*

For Part 2 the gap is **keeping the other languages while adding one**: no cascaded Indic TTS + voice conversion pipeline we tested handled Hindi→English acceptably [P2 §3], and adapting the TTS to Maithili with a single-language data mix measurably breaks Hindi, Tamil and English output [P2E]. How much Maithili data a shared multilingual voice can absorb without that loss is not reported for this model family.

### 1.4 Stated contribution

- **We release a reproducible Maithili data pipeline** that transcribes the entire 258,671-clip Vaani Maithili pool in 5.1 h wall-clock, 0 failures, on 2× V100, with every input hash-verified and every output under hash-locked manifests [R12 §1].
- **We release a Balanced manifest of 27,571 clip-text pairs (44.26 h)** with per-pair tier (H+/H/A/B) and text source recorded, built by combining human Vaani text, inference-only agreement from two independent ASR models, and a leak-free language score (RESPIN-Maithili − RESPIN-Hindi log-prob) [CMP §1].
- **We measure the cross-lingual cost of single-language TTS adaptation**: under one fixed recipe, fine-tuning Indic Parler-TTS on 27.6k instead of 10k Maithili pairs raises Whisper CER in every other language, most sharply in Tamil (0.17 → 1.50) [P2E].
- **We show evidence-driven rejection of two popular pipeline choices** for this data: DeepFilterNet (+0.82 WER, 2.5 CER points worse on native gold [DFN §4]) and Vaani-trained KenLM perplexity filtering (11-point keep-rate inflation from training-text leakage, dropped 1,466 clips that two LID signals call Maithili [R12 §4]).
- **We contribute a 100-sentence Maithili held-out test set** (`part1/inputs/sentences.csv`) that follows Discord clarification DC-24 (numbers as Maithili words, no digits, no IDs), passes 13 structural tests, and has been native-speaker reviewed by a Maithili speaker outside the drafting path.
- **We build a Part 3 training-signal pipeline**: 2,500 synthetic code-mixed customer-service replies per language (Hindi–English in Latin script, Tamil–English in Tamil + Latin script; 4 sectors × 625, 6 categories), and a 3-pass gold labeler (structural expansion of amounts/dates/times/fractions/IDs → per-token script routing → output) that lifts exact match on 50-pair internal dev sets from 42% to 78% (Hindi) and from 78% to 94% (Tamil) over raw IndicXlit [P3 §1–3].
- **We contribute a pinned Part 4 evaluation harness** (UTMOS22, Whisper-large-v3, WavLM-base-plus-sv; revisions and SHA-256s recorded) and a 150-clip Hindi/Tamil pilot showing which of its metrics predict the human-intelligibility proxy and which do not [P4], plus a parallel Part 4 test-set design: every prompt is rendered by three TTS systems and read by a human speaker, so each text supports same-text cross-system ranking [P4P §3].

### 1.5 Testable hypothesis and why it should work

**Hypothesis.** Under Rime Track 1's Part 1 scoring (2.5 × precision + 2.5 × voice gain over the 18.4 h frozen baseline manifest), a per-pair tiered Maithili manifest built from (i) existing human Vaani text, (ii) IndicConformer RNN-T + w2v-BERT Maithili exact agreement, and (iii) IndicConformer RNN-T + w2v-BERT Maithili ≤ 5% character agreement, will achieve blind-listener precision no worse than the frozen baseline's (0.58) while delivering at least 2× its speech hours.

**Why it should work.** Two independent ASR models trained on different objectives (RNN-T autoregressive vs w2v-BERT CTC) share few systematic errors; we measure this directly — of 219 pool clips where RNN-T and w2v-BERT give identical words, 36.5% match the human transcript word-for-word and 88.6% within 10%, against 1.4% and 32.2% for the 8,780 clips where they disagree [CMP §3]. The language score is leak-free by construction — RESPIN KenLMs were trained before the Vaani release and we verify zero overlap of their training text with Vaani transcripts — so its ΔL cannot inflate keep-rate the way our Vaani-trained KenLM did [R12 §4]. The combination therefore targets the two independent error sources of this corpus (wrong language, wrong words) with two independent signals (LID score, cross-model agreement), which is the condition under which paired signals compound rather than overlap.

---

## 2 Approach

![Figure 2 — End-to-end system architecture, labelled with baseline (dashed) and current (solid) paths per part.](figures/fig2_system_architecture.png)

### 2.1 Part 1 — Maithili speech data pipeline

The full pipeline, applied to the 258,671-clip Vaani Maithili pool rev `9e6ed4f9` after dev-reserved clips are excluded, is:

> *raw audio → resample (if needed) → pyannote VAD → IndicConformer-600M RNN-T → deterministic parsing → RESPIN-Maithili & RESPIN-Hindi KenLM scores → **ΔL** = Maithili − Hindi log-prob per word → **Run 2 selection**: ΔL ≥ 0.4, speech 2.5–15 s, 6–20 chars/s, clipping ≤ 0.1% → second ASR (Maithili w2v-BERT 2.0 with the RESPIN KenLM) → **tiered manifest** H+ (human text, RNN-T within 5% of it) · H (human text) · A (identical words from both ASR models) · B (both within 5% of characters); C (no agreement) is excluded.*

Of 258,671 clips, 138,841 pass all gates (the language gate removes 94,620; duration 17,405; speed 5,922; empty output 1,679; clipping 204). Two-model agreement may override the duration rule (never below 1.5 s) and the speed rule [CMP §1].

| Tier | Text used | Pairs | Hours |
|---|---|---:|---:|
| H+ | Human Vaani text, RNN-T within 5% | 730 | 1.11 |
| H | Human Vaani text | 4,963 | 8.69 |
| A | RNN-T and w2v-BERT identical | 4,837 | 5.09 |
| B | RNN-T and w2v-BERT within 5% | 17,041 | 29.38 |

The team chose the **Balanced** manifest `H+ ∪ H ∪ A ∪ B = 27,571 pairs / 44.26 h` (SHA-256 `d64f7f33…`) for TTS training and the freeze; a tighter Precision manifest `H+ ∪ H ∪ A = 10,530 pairs / 14.89 h` is tracked in parallel. Every pair records its tier and whether its text came from a human transcriber or ASR agreement. Before training, a short freeze step deletes the trailing `--` left in 1,608 human transcripts (the PS cleanup removes it), cuts each VAD segment from its source clip, converts to the baseline column layout with per-segment hashes, and records the final SHA-256 [CMP §5–6].

### 2.2 Part 2 — Multilingual voice (Hindi/Tamil/English)

Part 2 is a two-stage cascade: Indic Parler-TTS generates target-language speech from text, then Seed-VC transfers the enrolled speaker's timbre. The **baseline** is the approved zero-shot cascade (Parler snapshot `faa38664…`, Seed-VC snapshot `257283f9…`). On Week-1 listening it was good for English→Hindi and English→Tamil but **weak on Hindi→English** [P2 §3].

The **current system** (Plan A) keeps the cascade and fine-tunes Parler with one recipe R on the Part 1 Balanced manifest. The same recipe trained on the baseline manifest gives the Part 1 voice-gain control, so the two Part 1 checkpoints differ only in training data (DC-09). The Part 3 voice is this Part 2 checkpoint, frozen before any Part 3 training.

A first run of that pair (recipe R.2, 2× V100, last decoder layer trainable — 26.8 M of 937.8 M parameters, text encoder frozen, 1 epoch, lr 1e-5, seed 42) produced `P1_B_TTS` (10,031 pairs, 1,254 steps) and `P1_I_TTS` (27,571 pairs, 3,447 steps) [P2E §2]. Scored on our Part 2 dev set, the larger Maithili run is worse in **every** other language (§4). Recipe R is therefore being revised to mix Hindi, Tamil and English data into training and to use a fixed number of optimizer steps. Both Part 1 checkpoints will be retrained with the revised recipe, since the voice-gain control must use the same recipe as the final system (DC-09).

**Part 2 development set.** `part2_dev_open_v1` uses only ungated public data (IndicTTS Hindi/English, Google Tamil SLR65, FLEURS Hindi): 8 speakers (2 Hindi, 3 Tamil, 3 English), each with a 15–22 s enrollment, cross-lingual targets only, and 160 items over 30 distinct sentences. Because each public speaker exists in one language only, there is no same-speaker recording in the target language, so the PS ratios against real recordings can only be approximated; we report raw values and label any ratio as approximate.

### 2.3 Part 3 — Mixed-language reader (lead research)

Part 3 is the research lead. The contract from the Rime problem statement is specific: we receive realistic agent replies (50 in Hindi–English, Latin script; 50 in Tamil–English, Tamil + Latin script), each ≤ 40 words and containing at least one amount, date, time, ID or name, and we must read them with an "accepted" reading per Appendix B of the problem statement, in the frozen pre-Part-3 Part 2 voice. The PS requires our contribution here to be **learned**. Our approach is to learn a reader from a rule-verified training signal; this midterm reports the signal, the first learned attempt, and what it showed [P3].

**(1) Training inputs.** Qwen3-14B (local, via Ollama) generates 2,500 code-mixed replies per language with *scenario-first* prompting — a customer-service scenario is fixed first, then the reply is written for it — across 4 sectors (625 each) and 6 entity categories, with near-duplicate removal and resumable generation. Script policy follows the PS: Hindi–English is all Latin script; Tamil–English is Tamil script plus Latin-script English. Version v4 refined sector scenarios, Tamil-script enforcement and category balance over v3.

**(2) Gold labels (3 passes).** *Pass 1, structural:* regex rules expand amounts (₹ → words with lakh/crore detection; Tamil paise via a fraction map), 12-hour times (Hindi AM/PM → सुबह / दोपहर / शाम / रात), DD/MM/YYYY and ISO dates, fractions and IDs into reading tokens. *Pass 2, token routing:* for Hindi, each romanised token goes through a common-word lookup, then Dakshina/Aksharantar, then IndicXlit beam search (beam 4, rescored); for Tamil, MixLID tags each token at sentence level, `eng_Latn` tokens stay in Latin script and the rest fall back to ITRANS. *Pass 3:* whitespace normalisation, Hindi full stop → ।, paired JSONL written.

**(3) First learned reader.** We fine-tuned IndicBART as a messy-text → reading seq2seq model (5 epochs, lr 3e-5, AdamW, weight decay 0.01, 6% warm-up, batch 4 × 4 accumulation, max 256 tokens, 90/5/5 split, FP32). It trained cleanly but did not beat the gold labeler it was trained from, so it is not in the current pipeline (§5.1).

Compute so far is ~45 GPU-hours on one RTX 3060, partly estimated: 16 h data generation (estimated), 2.1 h labeling (logged), ~0.5 h MixLID inference (estimated), and 26 h of debugging, integration and re-labeling (team-stated) [P3 §5]. **The final Part 3 plan — which learned model reads the replies at test time, and how it improves on the labeler — is still being decided and is the main open item of this report.**

### 2.4 Part 4 — Evaluator

The Part 4 harness pins three model versions (versions and SHA-256s of weights recorded in `model_revisions_and_method.json` [P4]):

- **Naturalness:** `tarepan/SpeechMOS` UTMOS22-strong (rev `ed25eacbfa…`, weight `38aa51ab…`).
- **Pronunciation proxy:** `openai/whisper-large-v3` (rev `06f233fe…`), language forced, score = `1 − min(1, CER)` after NFC + lowercase + punctuation strip + whitespace collapse; for minimal pairs an exact lexical match to `target_word`/`contrast`.
- **Speaker similarity:** `microsoft/wavlm-base-plus-sv` (rev `feb593a6…`), cosine of `AutoModelForAudioXVector` embeddings against `reference_audio_path` — **currently disabled** pending validation on a WavLM-weak language (Hindi/Tamil).

Clip selection, speaker-reference pairing, minimal-pair construction and manifest format follow the PS; the harness emits per-clip and per-criterion scores, an audio preprocessing audit (inference always resamples to 16 kHz), and a public-proxy alignment report.

**Part 4 test set (designed; audio not yet generated).** 36 Hindi and 36 Tamil prompts, each rendered by IndicF5, DhVaani-0.5 and our Part 2 system and read by one consented native speaker per language: 144 clips per language (108 TTS + 36 human). 20 prompts per language are minimal-pair items (aspiration, vowel length, place/manner contrasts), so every minimal-pair prompt yields four rated occurrences. Prompts are shared across sources with one `text_id`, and IndicF5 and DhVaani clone the same language-specific target-speaker reference, which is a separate recording from the human clips being rated [P4P §1–5]. The input manifest carries only the seven PS columns; `system_id` and `text_id` stay in `answers/clip_metadata.csv`.

---

## 3 Baselines & Evaluation Setup  <sub>(5 pts)</sub>

### 3.1 Baseline per part and measure

| Part | Language(s) | Baseline system | Measure (as in PS tables) | Dev-set size for midterm |
|---|---|---|---|---|
| 1 | `mai` | Vaani frozen manifest `baseline_pipeline_manifest.csv` (SHA-256 `271fdc8a…`), 10,031 clips / 18.4 h — the human-Vaani slice after the PS cleanup | `pipeline_precision` (listener audit) + `voice` (same TTS recipe on each manifest; internal value = share of items judged intelligible Maithili) | Precision: blind shuffled sheet of 50 baseline + 50 Balanced pairs. Voice: the same ~30 Maithili dev sentences for both checkpoints |
| 2 | `hi`, `ta`, `en` | Zero-shot Indic Parler-TTS (`faa38664…`) → Seed-VC (`257283f9…`) cascade | `speaker_similarity` (WavLM-base-plus-sv), intelligibility (Whisper-large-v3 CER), naturalness and pronunciation (team listening or disclosed proxy) | `part2_dev_open_v1`: 160 items (60 hi, 50 ta, 50 en), 8 speakers, 30 distinct sentences |
| 3 | `hi-en`, `ta-en` | Fixed by the PS: `sarvam-m` with the Appendix C prompt, speaking through our frozen pre-Part-3 Part 2 voice. **Not yet run.** Internal labeler comparison uses raw IndicXlit as its reference point | `facts_and_names`, `mixed_language_reading` (PS §Part 3 scoring table); internal: exact match (EM) | 50 hi-en + 50 ta-en internal dev pairs (`devset_hi/ta.jsonl`) for EM; PS measures pending |
| 4 | `hi`, `ta` | Pinned UTMOS22 / Whisper-CER / WavLM harness, run on 150-clip SpeechArena pilot before Part 4 test set is built | `naturalness`, `pronunciation`, `speaker_similarity` | 150 clips (75 hi + 75 ta), pilot only |

Measure names follow the `results.csv` template (`pipeline_precision`, `voice` for Part 1); confirm them **before `results.csv` is written** against the official scoring table for each part. Measure-name mis-spelling against the PS is the single most common `results.csv` failure mode and must be grep-verified before packaging.

### 3.2 Controlled comparisons

**Part 1.**  *Precision:* the baseline manifest (10,031 pairs / 18.4 h, human Vaani text) and our Balanced manifest (27,571 pairs / 44.26 h) are judged in one blind round: 50 pairs from each, shuffled into one sheet, same reviewers, the same accept/reject categories as Week-1. Only the manifest varies. *Text accuracy:* on the 15 Calibration-1 clips present in both, listener, normalisation, scoring script and clips are fixed; only the text source varies (Vaani human vs our selection) [CMP §3]. *Voice:* the same recipe R on each manifest, the same Maithili dev sentences and the same scorer; only the training manifest varies.

**Part 2.**  *Done (data scale):* `P1_B_TTS` vs `P1_I_TTS` — same recipe, seed, speaker description, tokenizer, synthesis script and Whisper scorer (language forced, NFC + lowercase + punctuation removal, mean per-item CER, not clamped); only the training manifest varies [P2E §2–3]. Because both runs were one epoch, the larger run also took 2.75× more optimizer steps, so data volume and step count are confounded; the revised recipe fixes the step count. *Planned:* baseline vs current on all 160 `part2_dev_open_v1` items with the same enrollments, seed, one generation per item and the same scorers; only the Parler checkpoint varies.

**Part 3.**  *Done:* raw IndicXlit vs our gold labeler on the same 50 hi-en and 50 ta-en dev pairs, with the same scoring script (`compare_models.py`: exact match, CER, WER); only the labeler varies [P3 §3]. *Planned:* the PS baseline (`sarvam-m` + Appendix C prompt) vs our learned reader on the same dev replies, the same Appendix B accepted-readings grader and the same frozen Part 2 voice; only the reader varies.

**Part 4.**  150-clip SpeechArena pilot held model revisions, inference sample rate (16 kHz), Whisper force-language flag, and normalisation (NFC + lowercase + punct strip + whitespace collapse) fixed; only clip and language varied.

### 3.3 Error categories

**Part 1.**  (a) *Substitution — different word*: 42.0% of RNN-T errors on the 78-clip native-Maithili gold. (b) *Near-miss* (1–2 letters, e.g. लगै→लागे): 23.5%. (c) *Missing word*: 15.7%. (d) *Spelling-only variant* (nukta, anusvara, chandrabindu, i/ī): 8.5%. (e) *Extra word*: 8.2%. (f) *Language confusion*: the ASR turns a Maithili word into Hindi only 1 of 586 word-errors (0.2%); the reverse happens 11×. **Hindi comes from the speaker, not the ASR** — the language decision therefore belongs at clip level, which Run 2 enforces [CON §Main problem].

**Part 2.**  (a) Hindi→English prosody/voice collapse (zero-shot cascade) [P2 §3]; (b) per-direction voice drift (same speaker, different voice character across language outputs); (c) *per-item collapse after Maithili fine-tuning*: individual `P1_I_TTS` clips shrink to fragments (0.13 s Hindi, 0.72 s English, 1.61 s Tamil minimum against 3.2–4.1 s for `P1_B_TTS`); (d) *Tamil divergence*: mean CER 1.50 means the recognised text diverges from the reference, consistent with looping or non-linguistic output rather than accent [P2E §4]. Both (c) and (d) need native listening per item before they are attributed to synthesis rather than ASR.

**Part 3.**  (a) *English garbled inside native-script context*: raw IndicXlit transliterates English words in Tamil sentences into broken output — "home" → "t ஹால்", "challan" → "t", "scholarship" → "t" [P3 §3]; per-token language tagging (MixLID) removes this class. (b) *Complex Hindi romanisation*: the remaining 22-point Hindi EM gap comes from romanised spellings outside the lookup tables and Dakshina/Aksharantar coverage [P3 §6]. (c) *Lookup coverage, Tamil*: the remaining 6-point Tamil gap is attributed to missing common-word entries. Once the PS measures are run we will add Appendix B categories: amount, date, time and ID reading errors, name mispronunciation, and code-switch boundary errors.

**Part 4.**  Harness-side error categories the pilot surfaced: (a) *naturalness proxy under-correlated on Indic*: UTMOS22 Spearman ρ against the human voice-quality proxy is only 0.026 on Hindi (n=75) [P4]; (b) *pronunciation proxy correlation modest*: Whisper-CER ρ = 0.29 (Hindi) / 0.38 (Tamil) against the human intelligibility proxy; (c) *speaker similarity not Indic-tuned*: WavLM-base-plus-sv is pre-trained on English speech and is disabled pending language-specific validation.

![Figure 3 — Error-category breakdown per part on dev data (Part 1 from CON; Part 4 from the 150-clip SpeechArena pilot). Shared palette with Figure 4.](figures/fig3_error_categories.png)

---

## 4 Early Results  <sub>(part of 10 pts combined with §5)</sub>

### 4.1 Headline table

Measured numbers below come from the Nov 9 research resources bundle; cells marked "not yet measured" are intentionally empty — the organisers' rulebook requires every reported number to be regeneratable by repo code, and we would rather disclose the gap than publish an unverifiable figure.

| Part | Language | Measure | Baseline | Current | Δ | n_items |
|---|---|---|---|---|---|---|
| 1 | `mai` | `pipeline_precision` (blind listener audit) | 29/50 = **0.58** (Week-1, one native reviewer) [DFN §3, CMP §4] | *not yet measured* (blind 50 + 50 sheet before Nov 12) | *pending* | 50 |
| 1 | `mai` | `voice` | *provisional only*: Week-1 checkpoint, Whisper CER 0.928, 3/5 intelligible | *not yet measured* | *pending* | 5 (provisional) |
| 1 | `mai` | *supporting:* CER / WER of manifest text vs native gold, same audio | 16.0% / 41.2% (Vaani human text) | **13.3% / 35.4%** (our text) | 2.7 pp lower CER (paired difference baseline − ours, 95% CI −0.4 to +5.3 pp: not significant) | 15 [CMP §3] |
| 1 | `mai` | *supporting:* speech hours in training manifest | 18.44 h (10,031 pairs) | **44.26 h (27,571 pairs)** (Balanced) · 14.89 h (10,530 pairs) (Precision) | **2.4×** (Balanced) | full pool selection [CMP §1] |
| 1 | `mai` | *supporting:* share of manifest clips failing the ΔL ≥ 0.4 language gate | 35.1% | 0% (by construction) | — | 9,967 baseline clips in the Run 1 pool [CMP §2] |
| 2 | `hi`, `ta`, `en` | PS measures (`speaker_similarity`, intelligibility, naturalness, pronunciation) | *zero-shot cascade not yet scored on `part2_dev_open_v1`* | *revised-recipe checkpoint not yet trained* | *pending* | 160 planned |
| 2 | `hi` | *internal, data scale:* Whisper CER, TTS only (no Seed-VC) | 0.185 (`P1_B_TTS`, 10k Maithili pairs) | 0.281 (`P1_I_TTS`, 27.6k pairs) | +52% (worse) | 10 sentences (60 items) [P2E] |
| 2 | `ta` | *internal, data scale:* Whisper CER, TTS only | 0.174 (`P1_B_TTS`) | 1.497 (`P1_I_TTS`) | +763% (worse) | 10 sentences (50 items) [P2E] |
| 2 | `en` | *internal, data scale:* Whisper CER, TTS only | 0.077 (`P1_B_TTS`) | 0.234 (`P1_I_TTS`) | +204% (worse) | 10 sentences (50 items) [P2E] |
| 3 | `hi-en`, `ta-en` | `facts_and_names`, `mixed_language_reading` | *PS baseline not yet run* | *learned reader not yet trained* | *pending* | *pending* |
| 3 | `hi-en` | *internal:* exact match of reading vs dev gold | 42% (raw IndicXlit) | **78%** (gold labeler: lookup + Dakshina/Aksharantar + IndicXlit) | **+36 pp** | 50 [P3 §3] |
| 3 | `ta-en` | *internal:* exact match of reading vs dev gold | 78% (raw IndicXlit) | **94%** (gold labeler: MixLID routing) | **+16 pp** | 50 [P3 §3] |
| 4 | `hi` | `naturalness` (UTMOS22) | — | **3.705** mean UTMOS (pilot, SpeechArena) | ρ=0.03 vs human proxy | 75 (pilot) |
| 4 | `hi` | `pronunciation` (1 − Whisper CER) | — | **0.758** mean, CER 0.242 | ρ=0.29 vs human proxy | 75 (pilot) |
| 4 | `ta` | `naturalness` (UTMOS22) | — | **3.208** mean UTMOS | ρ=0.23 vs human proxy | 75 (pilot) |
| 4 | `ta` | `pronunciation` (1 − Whisper CER) | — | **0.696** mean, CER 0.307 | ρ=0.38 vs human proxy | 75 (pilot) |

Every row that is not *pending* must appear twice in `results.csv` (`baseline` + `current`) at submission; rows marked `pending` are omitted from `results.csv` rather than invented. Rows marked *supporting* or *internal* are not PS measures and stay in this table only. In particular the Part 2 data-scale rows compare two Maithili fine-tunes, not the Part 2 baseline and current system, so they do not go into `results.csv`.

### 4.2 Per-part discussion

**Part 1.**  The 2.4× hours gain (18.44 → 44.26 h, 21,877 pairs not in the baseline) is delivered on text that is at least as close to native gold as Vaani's own human transcripts (paired CER 13.3% vs 16.0%; the difference is not significant). Agreement predicts correct text: clips where both ASR models give identical words match the human transcript within 10% in 88.6% of cases (n = 219), within-5% agreement in 75.4% (n = 974), and no agreement in only 32.2% (n = 8,780) [CMP §3]. The baseline's 58% precision is driven largely by language: Week-1 listeners marked 11 of 50 baseline pairs as not Maithili, and 35.1% of its clips fail our language gate. Our manifest removes that error source by construction, so we expect precision at or above 0.58 — an expectation, not a measurement, until the blind round is rated. Two caveats: 60% of our rows have no Vaani speaker ID (848 known speakers vs 927), and 30 Week-1 spot-check clips are inside our manifest (not dev-reserved, so no rule is broken). The dominant residual error is not language confusion (0.2% of word errors) but *dialect near-miss* substitution (42% + 23.5% of errors are different-word or 1–2-letter near-miss), which is a model-capacity ceiling rather than a selection failure: see §5.

**Part 2.**  The first Part 2 measurement answers a design question rather than producing a baseline-vs-current number. With every setting fixed, training Parler on 2.75× more Maithili data made Hindi (+52% CER), English (+204%) and especially Tamil (0.17 → 1.50) worse [P2E]. Mean durations barely change, but the minima show individual clips collapsing to fragments, so the damage is per-item breakdown rather than a uniform shift. This is consistent with catastrophic forgetting in the single trainable decoder layer. It confirms the main risk in our Plan A spec and shows it is more severe than expected: a Maithili-only recipe is not safe for a voice that must also speak Hindi, Tamil and English. The evidence is thin (10 distinct sentences per language, no confidence interval, TTS only without Seed-VC, ASR error included), and steps and data are confounded, but the direction is the same in all three languages.

**Part 3 (lead).**  There are no PS-measure results yet. What we can show is that the training signal is good enough to learn from, and where it is weak. Per-token language routing matters more than transliteration quality: raw IndicXlit already transliterates Tamil well (78% EM) but breaks every English word it meets in Tamil context, and tagging those words as English first lifts EM to 94%. Hindi–English is harder (78%) because the whole reply is romanised, so every Hindi word needs transliteration and spelling variation is unbounded. The IndicBART result is the important negative: a learned seq2seq model trained on these labels matched the labeler on most categories but did not surpass it, so simply imitating the labels is not enough to justify the learned contribution the PS asks for. §5.2 rows 4–5 set out what comes next.

**Part 4.**  The harness is wired, pinned and tested on 150 pilot clips. The actionable result for us is that *UTMOS22 alone is not a reliable Indic naturalness proxy* (ρ=0.03 on Hindi) and must be interpreted with a human-rater comparison, while *Whisper-CER-as-pronunciation-proxy correlates modestly* (ρ=0.29/0.38) and is dependable at the per-clip ranking level. We treat the harness as a diagnostic, not a scoreboard, in this report.

![Figure 4 — Baseline vs current on headline measures. Part 1 CER on matched 15-clip subset (paired, left) and hours gain (centre); Part 4 UTMOS/CER means with Spearman-to-human-proxy as a small-multiples inset (right).](figures/fig4_baseline_vs_current.png)

---

## 5 Failure Analysis & Revised Plan  <sub>(part of 10 pts combined with §4)</sub>

### 5.1 What failed and why

- **Part 1 — dominant error is ASR dialect near-miss, not selection or language ID.**  Of 586 word-errors on 1,469 Maithili gold words, 42.0% are substitution and 23.5% are 1–2-letter near-miss; only 0.2% turn Maithili into Hindi [CON §Main problem]. Evidence: fine-tuning is blocked because the IndicConformer HuggingFace repo ships ONNX-only — no trainable checkpoint [R12 §2]. Impact: word-exact pair count stays low (2/78 on Cal-1), so our Precision tier (H+ ∪ H ∪ A) has only 10,530 pairs; most of the scale gain sits in Tier B (17,041 pairs, 29.38 h), which is ≤ 5% char agreement, not word-exact. The second ASR's model card lists its training data as unknown; if it saw Vaani, the agreement evidence in §4.2 is optimistic.
- **Part 1 — DeepFilterNet caused selective text loss.**  On a 9,978-clip paired run, DFN produced 34 empty and 45 half-cut transcripts vs 11 and 4 without DFN, and raised Cal-1 WER by 2.5 points [DFN §2]. Evidence: one clip came out as just "फूल" with DFN but as the full sentence "बिजली के खामा नजर आबै छै पूल" without. DFN is **removed** from the pipeline; retained only as a potential pre-TTS cleanup for Part 2, where a separate listening check is still owed.
- **Part 1 — Vaani-trained KenLM perplexity filter leaks and favours Hindi.**  Keep-rate was 84% on training sentences vs 73% on held-out — an 11-point leakage gap — and it kept 14 of 16 calibration Hindi clips while dropping 1,466 clips that both GlotLID and RESPIN-ΔL call Maithili [R12 §4, DFN §4]. **Removed.**
- **Part 1 — manifest not yet in trainable form, Run 2 code not yet committed.**  1,608 Balanced rows keep a trailing `--`; the manifest gives VAD spans rather than segment files and hashes; a TTS loader with a minimum-length default can silently drop short clips (OmniVoice's default would drop 1,223 of our segments and 380 baseline clips); and the Run 2 selection scripts exist only on the server [CMP §5]. Each is fixed in the freeze step (§5.2), and the trained pair count is checked against the manifest count.
- **Part 2 — cascade weak on Hindi→English.**  As §4; the zero-shot cascade's weakness is architectural (Indic Parler-TTS is Indic-targeted), not a tuning gap.
- **Part 2 — Maithili-only fine-tuning breaks the other languages.**  `P1_I_TTS` is worse than `P1_B_TTS` in Hindi, Tamil and English, with Tamil output diverging (CER 1.50) and individual clips collapsing to fragments [P2E §4]. The current Balanced-trained checkpoint is therefore unusable for Tamil targets, and recipe R must change before the Part 2 freeze.
- **Part 3 — learned reader (IndicBART) did not beat its teacher.**  Fine-tuned IndicBART performed at the level of the gold labeler on most categories, with no meaningful gain for the GPU cost [P3 §4]. A model trained only to imitate rule-made labels is capped by those labels. **Removed** from the current pipeline; the learned component is redesigned in §5.2.
- **Part 3 — IndicXlit cannot be used on Tamil–English as-is.**  It garbles English tokens inside Tamil-script sentences ("challan" → "t") [P3 §3]. Replaced by MixLID routing for Tamil.
- **Part 3 — PS measures not run.**  Neither the PS baseline (`sarvam-m` + Appendix C prompt) nor our system has been scored on `facts_and_names` / `mixed_language_reading`; internal EM is the only Part 3 number in this report.
- **Part 4 — UTMOS22 is near-random on Hindi naturalness** (ρ=0.03, n=75). WavLM-base-plus-sv is pre-trained on English; its applicability to Hindi/Tamil speaker verification is unmeasured, so the similarity criterion is disabled in the midterm harness.

### 5.2 Revised plan

| # | Target failure (from §5.1) | Planned action | Eval that will tell us it worked | Owner / week |
|---|---|---|---|---|
| 1 | Part 1 precision not yet measured | Rate the blind sheet (50 baseline + 50 Balanced pairs, shuffled), Week-1 protocol; re-judge the baseline in the same round | `pipeline_precision` for both manifests from one round | {{TODO: assign}} / before Nov 12 |
| 1b | Part 1 manifest not trainable as-is; code only on server | Freeze step: delete `--`, cut VAD segments, convert to baseline schema with segment hashes, record SHA-256; commit Run 2 scripts with tests | Trained pair count = manifest count; numbers regenerate from repo code | {{TODO}} / before A3 |
| 2 | Part 1 dialect near-miss ASR errors | Try trainable Maithili ASR candidates (Tejxl/IndicConformer-Maithili, AI4Bharat NeMo) as a third independent voice; measure word-exact rate on Cal-1 | Promotion of Tier B clips into Tier A if agreement with a third independent model holds | {{TODO}} / end-term |
| 3 | Part 2 cross-lingual damage from Maithili-only fine-tuning | Revise recipe R: add a Hindi/Tamil/English data mix and a fixed optimizer-step count; retrain both Part 1 checkpoints (baseline and Balanced manifests) with the identical revised recipe; increase dev sentences per language | Whisper CER per language back to or below the zero-shot level on `part2_dev_open_v1`, with no fragment clips; then the Part 1 voice pair re-scored | {{TODO}} / before the Part 2 freeze |
| 3b | Part 2 baseline vs current not yet scored | Run the zero-shot cascade and the revised-recipe system + Seed-VC on all 160 dev items, one generation per item | `speaker_similarity`, Whisper-CER intelligibility, listening-based naturalness and pronunciation | {{TODO}} / after row 3 |
| 4 | Part 3 PS measures not run | Run the PS baseline (`sarvam-m` + Appendix C prompt → frozen Part 2 voice) on the dev replies and score with the Appendix B grader | `facts_and_names`, `mixed_language_reading` baseline on dev | {{TODO}} / {{TODO}} |
| 5 | Part 3 learned reader capped by its labels | Decide the final learned reader (**plan still due**); close the label gaps first — expand the Hindi and Tamil common-word tables and Dakshina/Aksharantar coverage — then generate v5 paired data (MixLID labeler for Tamil, gold labeler for Hindi on `messy_*_v5`) | Labeler EM toward 100% on dev; learned reader vs PS baseline on PS measures | {{TODO}} / {{TODO}} |
| 6 | Part 4 naturalness proxy unreliable on Indic | Add a second naturalness proxy (NISQA-TTS v1.0 or AUDIBOX-aesthetics) and report both; keep UTMOS22 as diagnostic only | Spearman ρ against human intelligibility proxy on next pilot | {{TODO}} / end-term |
| 7 | Part 4 test set designed but not generated | Native review of the 72 prompts and 40 minimal pairs; record the two reference speakers (consent first); pin IndicF5 and DhVaani revisions; generate 3 TTS × 36 prompts per language, record 36 human readings per language; keep every clip ≤ 20 s | 144 clips per language pass the format and count checks; `clip_metadata.csv` matches §7 | {{TODO}} / Nov 11–12 |

---

## 6 Your Choices

| Decision (PS silent) | What we chose | Why |
|---|---|---|
| Part 1 language gate on RESPIN ΔL | **ΔL ≥ 0.4 alone, followed by two-model agreement**; the stricter "AND rule" (drop if ΔL < 0.6 *and* GlotLID says Hindi) is not applied | On 144 natively labelled clips, ΔL ≥ 0.4 catches 25/27 non-Maithili clips and loses 29/117 Maithili ones; the AND rule catches 26/27 and loses 27/117. On top of our manifest it would remove only 563 pairs (0.8 h), so it is kept as an optional filter [CMP §7]. |
| Which Part 1 manifest to train on | **Balanced (H+ H A B), not Final (H A B) or Precision (H+ H A)** | Final leaves out the 730 H+ pairs, the most reliable ones (human text and ASR agree); Precision has fewer hours (14.89 h) than the baseline [CMP §1]. |
| Whether denoising (DeepFilterNet) is part of Part 1 | **No, removed.** | +0.82 WER / 2.5 CER-pt regression and 34 vs 11 empty transcripts on paired 9,978-clip run [DFN §2]. The baseline branch already bypasses DFN by spec. |
| Which KenLM is used as language score | **RESPIN-Maithili and RESPIN-Hindi** (IISc, CC-BY-4.0, Sept 2024), not the Vaani-trained KenLM | RESPIN pre-dates Vaani and is leak-free; our Vaani KenLM over-kept its own training sentences (+11 pts) and preferred Hindi [R12 §4]. |
| Which decoder on IndicConformer | **RNN-T, not CTC**, no CTC fallback | 1.76-point WER advantage on Cal-1; only 0.3–0.6% empty outputs, which are flagged not rescued [RR §2, FP §4]. |
| Part 1 contributed-test-set number format | **Devanagari-word spellings for all numbers** (per DC-24); no digits anywhere | DC-24 clarification: spelt-out numbers are what every team's ASR can be compared on; IDs (PNR/UPI) excluded [`discord_clarifications.md#DC-24`, `part_1/README.md`]. |
| Part 2 model stack | **Keep Indic Parler-TTS + Seed-VC; fine-tune Parler with one recipe used for both Part 1 checkpoints and the Part 2 system (Plan A)** | It is the approved baseline, it lets the Part 1 voice-gain pair and the Part 2 system share one recipe (DC-09), and it was the lowest-risk path at the midterm. A switch to a different TTS family is only possible before the Part 2 freeze and before Part 3 training, with the voice-gain control retrained in the same recipe. |
| Part 2 training data mix | **Add Hindi, Tamil and English data to the Maithili recipe** | Maithili-only fine-tuning raised CER in all three other languages and broke Tamil [P2E]. |
| Part 2 dev set source | **Ungated public data** (IndicTTS Hindi/English, Google Tamil SLR65, FLEURS Hindi), cross-lingual targets only | Our consented speakers are in the contributed set and must not be used for development. Public speakers exist in one language only, so ratios against real target-language recordings are approximate and labelled as such. |
| Part 3 training data source | **Synthetic replies from a local Qwen3-14B**, scenario-first, 4 sectors × 625 per language | No public corpus has customer-service code-mixed replies with Appendix B entity density; generating from a fixed scenario first gives more varied, realistic replies than asking for replies directly [P3 §1]. |
| Part 3 labeler per language | **Hindi: lookup → Dakshina/Aksharantar → IndicXlit. Tamil: MixLID per-token routing** | Hindi–English is all-romanised, so transliteration dominates (78% vs 42% EM); Tamil–English needs English tokens kept as English, which IndicXlit breaks (94% vs 78% EM) [P3 §3]. |
| Part 3 IndicBART fine-tune | **Removed from the current pipeline** | No meaningful gain over the labeler it learned from, at extra GPU cost [P3 §4]. |
| Baseline manifest treatment | **Week-1 cascade frozen on disk and reported as `baseline` in `results.csv`**; new runs stored under `runs/` and `data/` | Rule `baselines/` is read-only. |
| Part 4 speaker-similarity criterion | **Disabled in the midterm harness** | WavLM-base-plus-sv is English-pretrained; Indic validation is pending [P4 `model_revisions_and_method.json`]. |
| Part 4 test-set layout | **36 prompts per language × (3 TTS + human) = 144 clips; 20 minimal-pair prompts rendered by all four sources** | Every text is parallel across systems, which ranking needs; repeating minimal-pair prompts across sources gives 80 occurrences per language with margin over the 20 required. We report 36 texts, not 144, as text coverage. |
| Part 4 generators | **IndicF5 (MIT) and DhVaani-0.5 (CC BY-NC 4.0) plus our Part 2 system** | Both clone a reference speaker in Hindi and Tamil, so speaker similarity is comparable against one shared reference. DhVaani's non-commercial licence permits research use. |

---

## 7 Part 4 TTS systems

The Part 4 contributed test set uses the following sources. Every prompt is rendered or read by all four, under one shared `text_id` [P4P §3–4].

| `system_id` | System / version | Hindi clips | Tamil clips | Notes |
|---|---|---:|---:|---|
| `indicf5` | **IndicF5** (`ai4bharat/IndicF5`, MIT), reference audio + exact transcript | 36 | 36 | clones the language's target-speaker reference; Hugging Face commit pinned at generation |
| `dhvaani` | **DhVaani-0.5** (`ARTPARK-IISc/DhVaani-0.5`, CC BY-NC 4.0; ZipVoice-based, 123 M parameters), `prompt_wav` + `prompt_text` | 36 | 36 | same reference as IndicF5; commit pinned at generation |
| `our_part2` | **Our Part 2 system**: Indic Parler-TTS (base `faa38664…`, fine-tuned checkpoint hash recorded at generation) → Seed-VC (`257283f9…`) | 36 | 36 | Seed-VC converts to the same target-speaker reference |
| `human` | Consented native speaker, one per language | 36 | 36 | Appendix D on file; reads the exact prompts; reference is a separate recording |
| **Total** | | **144** | **144** | 20 minimal-pair prompts per language × 4 sources |

All clips are ≤ 20 s. Every `system_id` in this table must exactly match its string in `part4/answers/clip_metadata.csv` at packaging.

---

## References

1. AI4Bharat. *IndicConformer: Conformer-based ASR for 22 Indian Languages.* AI4Bharat, 2024. https://github.com/AI4Bharat/IndicConformer
2. Chung et al. *w2v-BERT: Combining Contrastive Learning and Masked Language Modeling for Self-Supervised Speech Pre-Training.* IEEE ASRU, 2021.
3. Kargaran, Imani & Schütze. *GlotLID: Language Identification for Low-Resource Languages.* EMNLP Findings, 2023.
4. CSALT, IISc Bangalore. *RESPIN Maithili & Hindi KenLM Language Models,* v1.0, Sept 2024. CC-BY-4.0.
5. AI4Bharat. *Indic Parler-TTS: Open-Weights Text-to-Speech for 11 Indian Languages.* AI4Bharat, 2024. https://github.com/AI4Bharat/Parler-TTS
6. Plachtaa et al. *Seed-VC: Zero-shot Voice Conversion with Shortcut Flow Matching.* 2024. https://github.com/Plachtaa/seed-vc
7. Tarepan. *SpeechMOS: UTMOS22-strong Reimplementation.* https://github.com/tarepan/SpeechMOS
8. Saeki et al. *UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022.* Interspeech 2022.
9. Chen et al. *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing.* IEEE JSTSP, 2022.
10. ARTPARK, IISc Bangalore. *Vaani — Language, Voice & Diversity Dataset.* Revision `9e6ed4f9` (used in this report). https://vaani.iisc.ac.in
11. OpenAI. *Whisper-large-v3.* https://huggingface.co/openai/whisper-large-v3 (rev `06f233fe06e710322aca913c1bc4249a0d71fce1`).
12. Microsoft. *WavLM-base-plus-sv.* https://huggingface.co/microsoft/wavlm-base-plus-sv (rev `feb593a6c23c1cc3d9510425c29b0a14d2b07b1e`).
13. Madhani et al. *Aksharantar: Open Indic-language Transliteration Datasets and Models for the Next Billion Users* (IndicXlit). Findings of EMNLP, 2023. https://github.com/AI4Bharat/IndicXlit
14. AI4Bharat. *Aksharantar transliteration dataset.* https://huggingface.co/datasets/ai4bharat/Aksharantar
15. Roark et al. *Processing South Asian Languages Written in the Latin Script: the Dakshina Dataset.* LREC, 2020.
16. nlpai-lab. *MixLID: token-level language identification for code-mixed text.* https://huggingface.co/nlpai-lab/MixLID {{TODO: confirm citation/paper with the Part 3 owner}}
17. Dabre et al. *IndicBART: A Pre-trained Model for Indic Natural Language Generation.* Findings of ACL, 2022.
18. Qwen Team. *Qwen3 Technical Report.* 2025.
19. dhasmana. *Maithili-w2v-bert-2.0* (rev `dcb67361`, MIT, Jan 2026). https://huggingface.co/dhasmana/Maithili-w2v-bert-2.0
20. AI4Bharat. *IndicF5: Reference-conditioned TTS for Indian languages.* https://huggingface.co/ai4bharat/IndicF5
21. ARTPARK. *DhVaani-0.5: multilingual zero-shot voice-cloning TTS (ZipVoice-based).* CC BY-NC 4.0. https://huggingface.co/ARTPARK-IISc/DhVaani-0.5
22. Zhu et al. *ZipVoice: Fast and High-Quality Zero-Shot Text-to-Speech with Flow Matching.* 2025.

<!--
EXPORT CHECKLIST (run before producing report.pdf):

1. Anonymity sweep
   rg -ni 'iit|9984|anthropic|claude' contributed/report.md
   → must return zero hits. Also grep every team member's real name.
   Strip the `[FP…]` `[CON…]` [RR…] `[DFN…]` `[R12…]` `[GDS…]` `[P2]` `[P4]` tags
   from section bodies before PDF export; they are review aids for the human editor.

2. Page budget
   Render to PDF and confirm main content ≤ 6 pages. References may spill over.
   The current draft is lean: §1 fills ~1.2 pp, §2 ~1.0 pp, §3 ~0.8 pp, §4 ~1.3 pp,
   §5 ~0.9 pp, §6 ~0.5 pp, §7 ~0.3 pp (≈6.0 pp), with four figure slots.
   If tight, drop Figure 1 first — it's the least load-bearing.

3. results.csv consistency
   Every row in §3.1 and §4.1 corresponds to two rows in results.csv
   (one baseline, one current). n_items match. Measure spellings match the PS
   scoring tables exactly. Rows marked "pending" / "not yet measured" are
   omitted from results.csv, not filled with zeros.

4. Part 4 TTS list consistency
   Every `system_id` in §7 appears in contributed/part_4/answers/clip_metadata.csv
   and vice versa.

5. PDF metadata scrub
   exiftool -all= report.pdf   (or your tool's equivalent)
   Verify Author/Title/Producer/Creator fields do not contain the IIT name or
   personal names.

6. Figures directory
   contributed/figures/fig1_*.png … fig4_*.png present, or figure refs removed.
   Captions carry the whole explanation — never assume the reader zooms in.
   Figure 2 (system architecture) is the most load-bearing; prioritise it.
-->
