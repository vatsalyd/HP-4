# Track 1: complete execution and team task specification

**Team:** IIT_9984 · **Language:** Maithili · **Lead research part:** Part 3  
**Version:** 1.1.1 · **Prepared:** 28 October 2026 · **Updated:** 1 November 2026 · **Status:** internal execution plan; proposed experiments have not been run unless explicitly marked as reported results.

This document turns our submitted architecture into work that members can own, execute and verify. It covers all four parts, the contributed test sets, research comparisons, integration, freeze, evaluation and final submission. It is a living internal specification, not an additional competition submission file.

**Current architecture:** preserve original Vaani audio → DeepFilterNet denoising after the 100-clip calibration gate → IndicConformer transcription → validated Hindi/unknown-language rejection and data selection → Indic Parler-TTS Pretrained adaptation → Seed-VC cloning → a team-trained Hindi–English/Tamil–English reading frontend → criterion-specific evaluators. Part 3 is the lead contribution. Larger GPUs may enable better training and broader experiments; hardware availability does not change the required comparisons.

**User-directed execution change, 29 October 2026:** Part 1 transcription runs as one resumable job on our existing SSH system, with one frozen job manifest and one ASR recipe. This replaces the earlier four-job processing plan. It is our implementation decision, not an organiser requirement; the permitted data, model responsibilities, evaluation and matched baseline controls remain unchanged. Exact ASR pins/settings must still be selected and verified before the full run; this document does not claim that an ASR run is already frozen or implemented. See [Section 7.2](#p1-single-system).

**User-directed preprocessing change, 29 October 2026:** DeepFilterNet is the first audio-processing stage after original-source preservation. Compare original and denoised versions of the same **100 calibration clips** before full-pool denoising/transcription; keep the other **100 audit clips sealed** during selection. This is an implementation choice allowed by the PS's denoising direction, not an organiser-mandated model. Checkpoint eligibility, settings and benefit remain unverified until the [Section 7.3 gate](#p1-denoising-gate) passes. The prescribed baseline bypasses denoising and keeps original audio.

## Contents

1. [Authority, vocabulary and reading this specification](#s1)
2. [Where we are and what success means](#s2)
3. [Architecture, checkpoint roles and interfaces](#s3)
4. [Ownership, priorities and deadlines](#s4)
5. [Compute, environments and experiment accounting](#s5)
6. [Foundation tasks](#s6)
7. [Part 1: automated Maithili data and matched TTS training](#s7)
8. [Part 2: multilingual speech and voice conversion](#s8)
9. [Part 3: learned reading, the lead research contribution](#s9)
10. [Part 4: evaluator development](#s10)
11. [Contributed test sets and manual work](#s11)
12. [Measurement and statistical implementation](#s12)
13. [Integration, freeze and final delivery](#s13)
14. [Research decisions, failures and change control](#s14)
15. [Immediate work allocation and task completion checklist](#s15)
16. [Sources and targeted reading](#s16)

<a id="s1"></a>
## 1. Authority, vocabulary and reading this specification

### 1.1 Source order

| Reference | What it governs |
|---|---|
| **PS:** [clarified organiser problem statement](InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf) | Main authority: tasks, evaluation, baseline definitions, contribution counts, freeze rules and deliverables |
| **QA:** [Track 1 Q&A](Rime%20Lab%20Doubt%20Session_%20Track%201%20Q%26A.pdf) | Supporting clarification where consistent with the clarified PS; older contrary answers do not override the clarified PS |
| **Discord clarification supplied by the team** | First development scores may be small and rough; use the PS measures, disclose proxies; no fixed dev-set size; contributed recording consent covers evaluation; no model-size cap |
| **SUB:** [submitted Baselines.md](../../baselines/week1/submission/Baselines.md) | Our declared architecture, baseline choices, reported first results and unfinished work |
| This specification | Implementation decisions, internal sample budgets, task ownership, experiments and proposed deadlines |

The older execution/research documents contain superseded assumptions. Use this document for this architecture's work allocation, but always resolve a conflict against the clarified PS and subsequent explicit organiser clarification. In particular, there is **no 24B cap** on models generating Part 3 training data; the **required comparison baseline remains the specified Sarvam-m 24B checkpoint**. These are different rules. [PS pp. 9, 20–21]

**Labels used below:**

- **Required:** explicitly required by the PS or supplied organiser clarification.
- **Plan:** our chosen implementation; can change with recorded evidence.
- **Experiment:** a hypothesis to test, not a claim that it works.
- **Optional:** expendable if it threatens required outputs or decisive experiments.
- **Reported:** supplied in the submitted baseline/chat; not necessarily verified from original server artifacts locally.

A sample size, learning rate, GPU allocation or acceptance margin labelled **Plan** is an internal choice. It is not an organiser quota. All resource estimates must be replaced with measurements from our actual machines.

### 1.2 Terms members must understand

| Term | Meaning in our work |
|---|---|
| Pipeline | A reproducible sequence of operations with recorded inputs, decisions and outputs |
| ASR | Speech-to-text; IndicConformer-RNNT with KenLM rescoring and deterministic parsing proposes transcripts for selection, and Whisper measures prescribed CER |
| TTS | Text-to-speech; Indic Parler generates the words as audio |
| Voice conversion | Seed-VC changes the apparent speaker of generated speech while trying to preserve its content |
| Enrollment | The short reference clip that specifies whose voice to produce |
| Baseline | A defined comparison system. We have different baselines for different parts |
| Matched control | A comparison where the relevant treatment changes and other conditions are held constant |
| Learned contribution | Model weights trained/fine-tuned by our team; required in Part 3 |
| Lead | Part 3 is where we concentrate our strongest research claim; every other part still has to work |
| Novelty | A defensible new method, adaptation or insight, established against relevant prior work |
| Rigour | Evidence that the contribution caused the claimed effect: controls, ablations, uncertainty and honest failures |
| Ablation | Remove one ingredient and measure what changes |
| Development set | Data used to design, debug or select our system; distinct from the final evaluation inputs |
| Sealed internal test | A team-created development-era test set reserved from tuning until a planned measurement |
| Contributed test set | The official mid-term inputs/answers we give organisers for evaluating other teams |
| Manifest | A table linking stable IDs to data, text, source and hashes |
| CER | Character error rate; lower is better, and insertions can make it exceed 100% |
| CMOS | A listener's comparative rating from −3 to +3; our binary Week-1 ratings are not CMOS |
| Spearman correlation | Agreement between rankings; 0.25 correlation is not 25% accuracy |
| Pareto frontier | Measured options for which none is both cheaper and at least as good; keep distinct quality dimensions visible |
| Freeze | The point after which code, models, commands, settings and required manifests are fixed |
| GPU-hour | One GPU used for one hour. Four GPUs for two hours contribute eight GPU-hours |

### 1.3 How to assign and close a task

Each task card has an ID, owner role, dependencies, ordered actions, artifacts and a completion gate. Assign a **named primary owner and a reviewer** before moving it to `in_progress`. The owner may split its numbered actions into smaller tickets, but must preserve the parent ID and gate.

Use these states: `not_started`, `in_progress`, `blocked`, `ready_for_review`, `done`. A task is done only when its artifact exists, its check can be repeated, its limitations are recorded, and the next owner can use it. A successful training exit code alone is not completion of a model-quality task.

Recommended ticket fields:

```text
task_id; title; owner; reviewer; priority; state; dependencies;
official_milestone; internal_due_at; estimated_person_days;
input_artifact_hashes; output_artifact_paths; run_ids;
acceptance_check; measured_result; limitation; next_consumer
```

<a id="s2"></a>
## 2. Where we are and what success means

### 2.1 Starting evidence, not a claim of final readiness

| Area | Reported starting point | What remains |
|---|---|---|
| P1 data control | 259,081 clips scanned across 146 Vaani Maithili shards; 10,031 retained pairs; 18.437197 hours; 927 speakers | Recover and verify original full manifest and all receipts; build the improved pipeline separately |
| P1 pair precision | 29/50 = 0.58, one native reviewer | Independent audit of improved output, coverage analysis and final seeded protocol |
| P1 baseline voice | Five generated sentences; Whisper auto-language CER 0.927993; 3/5 intelligible; 5/5 natural | Broader independent listening; stronger matched recipe; final voice conversion/enrollment control |
| P2 public system | Original Indic Parler pretrained + Seed-VC; nine outputs | Multi-speaker, multi-text H/T/Indian-English development; Maithili support; diagnose Tamil failures |
| P2 speaker cosine | Hindi 0.867754, Tamil 0.873448, English 0.823403; mean 0.854868 | Matched real-reference measurements for normalized comparisons; unseen-speaker generalization |
| P2 CER | Hindi 16.43%; Tamil 107.21% with one ASR token cap; English 3.74% | Per-item diagnosis; broader text diversity; fixed complete-output ASR procedure |
| P2 listening | Naturalness 2/3 in each language; pronunciation 1/3 Hindi, 2/3 Tamil, 3/3 English | Record reviewer qualifications, use separate criteria and enough independent sentences |
| P3 required baseline | Exact Sarvam-m identified; not run because of then-available GPU capacity | Run baseline, collect dev evidence, train learned contribution and compare |
| P4 | Six clips; mean of six criterion/language correlations 0.25 | More labels and generator diversity; pronunciation evaluator; minimal-pair outputs; eligible ranking pairs |
| Evidence transfer | Local packet contains audio/reviews, but some original machine files were missing | Complete [evidence retrieval](../../baselines/week1/reproduction/notebooks/FETCH_WEEK1_EVIDENCE.md) before treating server receipts as locally verified |

The 32 examples used by the old training monitor overlap training; they are **not an independent voice evaluation**. The five-sentence voice check and nine-output cloning check are preliminary. Repeated texts across voices do not create nine independent language-content tests. Preserve these results as the Week-1 record rather than replacing them with new numbers under the same run name.

### 2.2 Scoring determines priorities

| Scoring area | Points | Execution implication |
|---|---:|---|
| Mid-term: framing/prior work | 10 | State a precise Part 3 failure, hypothesis and reason it should improve |
| Mid-term: baselines/evaluation | 5 | Every baseline runs, including Sarvam-m; controlled comparisons designed |
| Mid-term: contributed test sets | 5 | All four complete; P4 needs usable diversity and coverage |
| Mid-term: early results/revised plan | 10 | Show failures by category and how they changed our choices |
| Final: computed results | 20 | Five points per part; missing outputs can zero the whole part |
| Final: lead novelty/depth | 14 | Invest in learned mixed-language reading and a convincing study |
| Final: other-part novelty/depth | 6 | Measured adaptations across the remaining system, without dispersing the lead effort |
| Final: rigour | 10 | Controlled comparison for every part; lead comparison is essential |
| Final: reproducibility | 10 | Frozen runs reproduce as documented, including dependencies and artifact hashes |
| Presentation and plain-language summary | 10 | Demonstrate the system, its improvement and an honest remaining failure |

These weights come from PS pp. 22–25. Results points are absolute measures, not “percentage improvement over our baseline.” Baselines provide the scientific comparison. No lead-part controlled comparison caps Rigour at a judge score of 1, equivalent to at most 2.5/10 points. More GPU use earns no credit by itself; reported GPU-hours break a total-score tie. [PS pp. 21–25]

**Execution order:** secure complete working outputs → finish all baselines and contributions → improve P3 with causal evidence → improve quality bottlenecks in P1/P2/P4 → optional research. Do not chase marginal cosine gains while Tamil words are unintelligible or the P3 baseline is absent.

### 2.3 Final technical definition of success

1. The automated P1 pipeline creates clean, aligned Maithili pairs from the permitted pool, with a complete decision ledger and manifest.
2. A TTS trained on that manifest and a data-only matched control both run through the same downstream voice recipe.
3. P2 produces Hindi, Tamil, Indian English and Maithili for an unseen enrolled person with a frozen procedure.
4. P3 has team-trained weights, reads raw H/E and T/E replies, and has been compared with the exact Sarvam-m baseline through the correct shared voice checkpoint.
5. P4 produces every required criterion score and minimal-pair prediction without access to answers or source-system metadata.
6. All four contributed sets meet their requirements, and coverage defects identified by organisers are repaired.
7. Every final input receives all required outputs, including baseline outputs, before lock.
8. Scientific claims are supported by artifacts, controlled experiments, uncertainty and reproducibility evidence.

<a id="s3"></a>
## 3. Architecture, checkpoint roles and interfaces

### 3.1 Training and inference are different flows

```mermaid
flowchart TD
  V[Permitted Vaani Maithili pool] --> B[Prescribed baseline cleaning]
  V --> UP[Resample to 48 kHz]
  UP --> N[DeepFilterNet after 100-clip calibration gate]
  N --> DN[Resample to 16 kHz]
  DN --> VAD[pyannote VAD on clean 16 kHz audio]
  VAD --> A[IndicConformer encoder + RNNT decoder]
  A --> LM[KenLM rescoring]
  LM --> DP[Deterministic parsing: strip tags, brackets, noise markers; normalize whitespace and Unicode]
  DP --> L[Language-aware selection: Hindi/unknown rejection + keep/drop/repair]
  B --> BM[Baseline manifest]
  L --> PM[Improved training manifest]
  BM --> TB[Matched baseline TTS training]
  PM --> TI[Improved TTS training]
  TI --> P2[Part 2 TTS plus Seed-VC voice system]
  E[New speaker enrollment] --> P2
  X[Ordinary target-language text] --> P2
  R[Raw Hindi-English or Tamil-English reply] --> F[Part 3 learned reader]
  F --> P2
  R --> S[Fixed Sarvam-m rewrite]
  S --> C[Pre-Part-3 voice checkpoint]
  P2 --> W[Generated audio]
  C --> BW[Baseline audio]
  W --> J[Part 4 diagnostic evaluator during development]
  BW --> J
```

Part 1 is primarily an offline data/training process. A request does not run through Vaani transcription. P2 ordinary text can include Maithili. P3's required mixed-language task covers H/E and T/E; Maithili text can go directly to the P2 synthesis interface. P4 is also a standalone evaluator; using it internally on Parts 2/3 is a development benefit, not separate results points. [PS pp. 3–4, 9, 11]

### 3.2 Checkpoint roles that must never be confused

| Role ID | Contents | How it changes |
|---|---|---|
| `PUB_TTS` | Pinned original Indic Parler pretrained | Immutable public starting point |
| `P1_B_TTS` | Planned TTS recipe trained on the prescribed baseline manifest | Rerun if the final recipe changes |
| `P1_I_TTS` | Same recipe trained on improved P1 data | The data treatment in the P1 comparison |
| `P2_PUBLIC` | Original public TTS + original public Seed-VC composition | Preserve approved baseline definition; replacements follow PS rules |
| `VOICE_PRE_P3` | Final P1/P2 development voice immediately before P3 training | Freeze and hash independently |
| `P3_READER` | Our trained frontend, if using the proposed frontend route | Learned weights and tokenizer/config pinned |
| `VOICE_FINAL` | Voice in the final system | Identical to `VOICE_PRE_P3` if P3 only changes the frontend |
| `P3_FIXED` | Exact Sarvam-m + Appendix C + `VOICE_PRE_P3` | Required comparator; no frontend repairs inserted |
| `P4_PUBLIC` | Existing public evaluator per criterion, with the required output adapter | Keep separate from team-trained/calibrated evaluator |
| `P4_FINAL` | Public starting evaluators plus measured team contribution | Freeze weights, feature extraction, calibration and thresholds |

The final P1 voice-gain comparison is **two complete voice pipelines**, not just two standalone TTS WAVs. If VC or another later component is trained on P1-dependent data, mirror that later training recipe in the control as well. A simple first design is to keep common VC weights fixed while comparing the two TTS branches. If P3 changes voice weights, mirror the same later training procedure for the P1 control. [PS p. 6]

### 3.3 Model register

Known revisions below are from SUB. A Git revision identifies repository contents; it is not a substitute for computing SHA-256 of each downloaded/trained weight file.

| Component | Model/code and known revision | Execution decision |
|---|---|---|
| Pool | `ARTPARK-IISc/Vaani@9e6ed4f94f7060e633cbc500480623ae7521522c` | Required P1 source, `audio/Maithili/` |
| Denoising stage | [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) | User-selected v1.3 first processing stage after source preservation, with 16 kHz → 48 kHz → DFN → 16 kHz resample; exact variant (native 16 kHz vs 48 kHz-upsample), code/weight SHA-256 and pre-PS release/licence evidence pending. Promote only after Section 7.3's 100-clip calibration gate, including a resampling-only bypass control |
| Voice activity detection | [pyannote/voice-activity-detection](https://huggingface.co/pyannote/voice-activity-detection) | User-selected v1.4 stage after DeepFilterNet, running on clean 16 kHz audio (pyannote's native target); pyannote-audio version, model revision, segment-ID contract and minimum-segment-length policy pending the Section 7.3 gate |
| ASR encoder/decoder | `ai4bharat/indic-conformer-600m-multilingual` (Conformer encoder, RNNT decoder) | User-selected v1.3 selection ASR; checkpoint SHA, environment lock, CTC retention for agreement signals and RNNT beam settings pending |
| Language model | KenLM n-gram rescoring over Devanagari + Latin code-mix | User-selected v1.3 LM stage; Maithili source corpus, n-gram order, tokenization, fusion method (RNNT shallow fusion with ILM estimation, or CTC+KenLM rescoring) and LM weight pending |
| Deterministic parsing | Text cleanup only: strip Vaani annotation tags (`[UNK]`, `[NOISE]`, `[MUSIC]`, `[LAUGHTER]`, `[SILENCE]`, …), strip inline brackets/parentheses used as annotation, normalize whitespace and Unicode NFC, canonicalize punctuation and digits | User-selected v1.4 parser; closed set of annotation tokens to strip and bracket/punctuation rules pending test fixtures |
| Language-aware selection | Hindi/unknown-language rejection + calibrated keep/drop/repair policy | User-selected v1.4 final selection stage; evidence sources (script ratios, decoder disagreement, acoustic LID, native-calibration thresholds) and fusion pending |
| TTS | `ai4bharat/indic-parler-tts-pretrained@faa38664b5cd23884dfa2a80ecd36a8c10f606e1` | Continue as the main starting checkpoint |
| TTS training code | `huggingface/parler-tts@d108732cd57788ec86bc857d99a6cabd66663d68` | Existing patched wrapper needs end-to-end verification on new hardware |
| Description tokenizer | `google/flan-t5-large@0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a` | Preserve exact tokenizer/description contract |
| ASR candidate | `ai4bharat/indic-conformer-600m-multilingual` | Model card lists Maithili and CTC/RNNT; exact selected revision is **not yet recorded here**. Pin and audit on the SSH system before the single full transcription job |
| VC weights | `Plachta/Seed-VC@257283f9f41585055e8f858fba4fd044e5caed6e` | Existing offline v1 baseline |
| VC code | `Plachtaa/seed-vc@51383efd921027683c89e5348211d93ff12ac2a8` | Keep source pin and config with each run |
| VC style encoder | `funasr/campplus@e4b6ede7ce16997aff4ae69fbca1f0175e2afede` | Hash actual downloaded files |
| VC content encoder | `openai/whisper-small@973afd24965f72e36ca33b3055d56a652f456b4d` | This is part of VC; it is distinct from the CER scorer |
| VC vocoder | `nvidia/bigvgan_v2_22khz_80band_256x@633ff708ed5b74903e86ff1298cf4a98e921c513` | Verify output sample rate and file/config identity |
| P3 fixed baseline | `sarvamai/sarvam-m@01534a53c46f2788e392dbb3d994e0fa8f04d3fd` | 24B; 4-bit or higher; unchanged Appendix C |
| P3 student shortlist | `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B` | Proposed candidates; select on our H/E and T/E pilot, then pin revision. No claim that any is already trained or best |
| CER scorer | `openai/whisper-large-v3@06f233fe06e710322aca913c1bc4249a0d71fce1` | Required named tool for official CER; force H/T/E target language |
| Speaker scorer | `microsoft/wavlm-base-plus-sv@feb593a6c23c1cc3d9510425c29b0a14d2b07b1e` | Required named tool; separate any learned evaluator adaptation |
| Naturalness baseline | `tarepan/SpeechMOS@ed25eacbfa42b99156c36ebec67a733b5dbb9b79`, `utmos22_strong_step7459_v1.pt` | Preserve the actual implementation, recover weight-file hash |

The IndicConformer model card documents the multilingual ASR interface; do not infer that it is a ready-made language detector or phoneme assessor. Its actual Maithili accuracy is an experiment. The Indic Parler pretrained card lists Maithili, Hindi, Tamil and English; documented support does not guarantee our target quality. [IndicConformer card](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual), [Indic Parler pretrained card](https://huggingface.co/ai4bharat/indic-parler-tts-pretrained)

### 3.4 Proposed internal interfaces

These are engineering contracts, not extra organiser-required columns. Export adapters must preserve the official formats.

| Boundary | Required information | Failure handling |
|---|---|---|
| Pool → P1 SSH job | `source_id`, pinned source file/row, original audio hash, speaker/district if supplied, duration, original text | Bad file gets a recorded reason; source row remains accounted for |
| Original audio → denoising → ASR | `source_id`, parent original hash, derived audio path/hash, denoiser model/config hashes, sample-rate/delay transforms, ASR input hash, per-stage status | Failed enhancement is not a silent original-audio fallback or a quality rejection; preserve both identities and retry/report failure |
| P1 SSH job → selection | `source_id`, ASR input/parent audio hashes, ASR text, denoiser/ASR model/config hashes, status, diagnostic scores, run ID, attempt ID | Unprocessed, retryable failure and quality rejection are distinct states; resumes consolidate by ID into one transcript table |
| P1 → TTS | `pair_id`, transcript, audio path/hash, duration, provenance; derived clips also parent/time span | All paths resolve; one final occurrence of an audio segment; selected corpus equals used corpus |
| Reader → voice | `request_id`, emitted text, pair/language metadata, ordered chunk boundaries if any | Never emit internal labels or reasoning as spoken words |
| Voice request | `request_id`, intended text, language/pair, enrollment path/hash, system ID, seed policy | Every request has a terminal result and artifact record; no silent skips |
| Voice output | WAV path/hash, sample rate, duration, stop reason, timing, all component/config hashes | Nonfinite, empty and capped outputs are flagged and counted |
| Evaluator request | Exact PS P4 manifest columns | No ratings, hidden labels or source-system identity in input features |
| Evaluator output | `clip_id,criterion,score,predicted_word` as applicable | Required rows must exist; invalid labels are not hidden |

**Artifact layout (planned):** `configs/`, `manifests/`, `runs/<run_id>/`, `eval/dev/`, `eval/internal_test/`, `contributed/<part>/inputs/`, private `contributed/<part>/answers/`, `release/`. Keep signed consent in a separate access-controlled location, not the submitted ZIP. Existing `notebooks/` scripts may be reused behind these contracts; do not pretend new CLI entry points already exist.

<a id="s4"></a>
## 4. Ownership, priorities and deadlines

### 4.1 Roles, not an assumed roster

Assign actual people in the team board. A member can own multiple roles, but a recorder/annotator's time must be budgeted explicitly.

| Role | Main responsibility | Skills needed |
|---|---|---|
| `LEAD` | Scope, hypothesis, decisions, milestones and report | Research design; clear technical writing |
| `DATA` | Vaani, ASR, language/quality filtering, manifests | Python, audio data, ASR, reproducible data processing |
| `TTS` | Indic Parler training and matched P1 control | PyTorch, codec tokens, GPU training, multilingual evaluation |
| `VOICE` | Seed-VC, enrollment, P2 integration and latency | Speech generation, audio I/O, speaker representations |
| `READER` | Learned P3 frontend, baseline and ablations | NLP/LLMs, fine-tuning, sequence modelling, semantic evaluation |
| `EVAL` | P4, metric implementation, statistical analysis | Speech assessment, labels, correlations, bootstrap |
| `OPS` | Environments, compute accounting, reproducibility and packages | Linux, CUDA, distributed runs, storage and automation |
| `LANG` | Maithili/Hindi/Tamil/Indian-English review and test creation | Native/bilingual fluency appropriate to the task; annotation training |

Plan for at least one qualified reviewer for each language during development and independent reviewers for important comparisons. Role consolidation is acceptable; missing language competence must be resolved through actual recruitment, not assumed from a model's output.

Suggested research effort distribution after all parts run: P3 40%, P1 20%, P2 15%, P4 15%, shared evaluation/release 10%. This is an adjustable planning allocation, not a PS rule. Contributed-set and consent work begins immediately across all roles.

### 4.2 Date register

The organisers announce actual milestones on Discord. This specification does not invent them. The team supplied 26 October 2026 as the track-choice date; it is historical and does not determine the remaining dates.

| Symbol | Meaning | Official date/time/timezone |
|---|---|---|
| `T0` | Team starts this execution plan | Fill when adopted; document drafted 28 October 2026 |
| `M` | Mid-term submission | **TBD from Discord** |
| `F` | Code/model/data freeze | **TBD from Discord** |
| `I` | Evaluation inputs and seed released | **TBD from Discord** |
| `O` | Outputs lock | **TBD from Discord** |
| `A` | Answers released | **TBD from Discord** |
| `E` | End-term submission | **TBD from Discord** |
| `P` | Final presentation | **TBD from Discord** |
| `D` | Consent deletion deadline | **TBD from organisers** |

### 4.3 Phase gates and internal hard deadlines

All offsets below are proposed **internal** deadlines. `d` means calendar days. Within T0+1d, LEAD must replace symbols with actual timestamps and check feasibility. If an offset is already past, mark it overdue and reduce optional scope; never silently move an official deadline or claim an infeasible schedule is adequate.

| Gate | Internal due | Required exit evidence | Work that can proceed in parallel |
|---|---|---|---|
| G0 — Evidence and contracts | T0+2d | FND-01 through FND-05; source pins and dev boundaries | Speakers recruited; P3 cases drafted; ASR pilot |
| G1 — All baselines running | T0+5d and no later than M−5d | Sarvam baseline included; P2 stage diagnosis; P4 complete interface | 100-clip denoising/ASR gate, then single-system SSH processing; test-set recording |
| G2 — Contributed sets ready | M−3d | All four set validators pass; consent and separation checked | Research pilots; report drafting |
| G3 — Mid-term rehearsal | M−1d | ≤6-page report plus references, results.csv, test_set.zip | No last-minute research needed to package |
| G4 — Selected full recipes | F−14d | P1 data/recipe decision; pre-P3 voice decision; P3/P4 candidate choice | Matched training and controlled comparisons |
| G5 — Decisive experiments complete | F−7d | Per-part controls; P3 ablations; cost/quality tables | Release rehearsal and report plots |
| G6 — Release candidate | F−3d | Independent rerun; full mock-input coverage; capacity reserve | Hash audit, manifests, baseline checks |
| G7 — Internal freeze | F−1d | All freeze fields and required outputs rehearsed | Submit by F; no speculative changes |
| G8 — Generation complete | Before final 20% of I→O window | All frozen system/baseline outputs and P1 samples | Integrity checks and upload |
| G9 — Output archive verified | O minus upload time and safety margin | ZIP/hash uploaded, receipt checked | No output editing |
| G10 — Final package | E−1d | Reports, code, evaluation, data manifest, demo, summary | Final archive audit |
| G11 — Presentation rehearsal | P−1d | Timed talk, demo and questions rehearsed | Preserve frozen artifacts |

If F−14d is too close, reduce model variants, streaming experiments and training scale before sacrificing the matched control, P3 learned comparison, test sets or release rehearsal. Recompute the critical path from **measured** run time. Reserve at least one complete rerun of every final training/control job in the capacity plan; the reserve is not reported as consumed GPU-hours.

### 4.4 Dependency map

- **P1 path (v1.4):** FND → original pool preservation → native calibration gold → paired DeepFilterNet + pyannote VAD + IndicConformer-RNNT + KenLM + parsing + language-aware-selection calibration gate (with resampling-only bypass control) → frozen full-pool 48 kHz resample → DeepFilterNet → 16 kHz resample → pyannote VAD on clean audio → IndicConformer-RNNT → KenLM rescoring → deterministic parsing (strip annotation tags/brackets/noise markers, normalize whitespace and Unicode) → language-aware selection (Hindi/unknown rejection + keep/drop/repair) → candidate manifest with DFN-derivative and VAD-segment ancestry → paired TTS → shared VC → P1 voice comparison.
- **P2 path:** existing public outputs → stage diagnosis → multilingual TTS decision + VC tuning → unseen-speaker tests → `VOICE_PRE_P3`.
- **P3 path:** legal text cases + exact Sarvam runner → baseline → learned student/data → controlled comparison on common voice → optional streaming → final decision.
- **P4 path:** official interface + public adapters → labelled development sets → criterion modules → held-out correlations/word/ranking → diagnostic use on P2/P3.
- **Contribution path:** consent/recruitment → author/record/generate four sets → validate → submit at M → repair organiser-reported coverage issues.
- **Release path:** all model/data decisions → full mock evaluation → freeze → seeded generation → outputs lock → automatic scoring → final report/demo.

P3 text training need not wait for the final TTS run. Use a fixed interim voice for pilot experiments, then rerun the decisive comparison on the final shared voice. P4 data curation need not wait for the final evaluator. Human recording availability can be the longest dependency even when GPUs are abundant.

<a id="s5"></a>
## 5. Compute, environments and experiment accounting

### 5.1 Hardware options

These are **planning options, not tested fit or ETA guarantees**. Benchmark the exact sequence lengths, precision, codec and batching before booking a full run. The current 12 GB GPU is one available resource, not the architectural ceiling.

| Resource tier | Good use in this plan | Constraints and tradeoff |
|---|---|---|
| Existing 12 GB RTX 3060 on SSH | One resumable ASR job after fit check; existing restricted-layer TTS; sequential inference; small reader adapter pilots | Tight memory and slow iteration; do not attempt to keep every model resident |
| 24 GB GPU, e.g. RTX 4090/A5000 class | Larger TTS batches or adapters; 4B/8B reader QLoRA pilots; quantized Sarvam feasibility test | Sarvam fit depends on KV cache, quantizer and runtime; test actual configuration |
| 48 GB GPU, e.g. A6000/L40S class | Comfortable separation of larger inference jobs; broader decoder tuning; more reader experiments | 24B BF16 weights alone are about 48 GB decimal, leaving inadequate margin on many 48 GB setups; quantize or use more memory |
| One 80 GB A100/H100 class GPU | Sarvam BF16 baseline feasibility; full-decoder TTS experiments; larger reader adapter training | Reserve activation/cache/runtime headroom; larger batch is not automatically better |
| 2–4 × 80 GB GPUs | Controlled full TTS training, distributed reader fine-tuning, parallel independent seeds and bigger open teachers | DDP replicates weights; use appropriate sharding when a model does not fit per GPU. Communication and checkpoint costs matter |
| Independent additional GPUs/machines | Independent scoring or other component experiments | P1 transcription stays on the SSH system under Section 7.2; extra devices do not create additional transcription jobs |
| CPU/RAM/storage nodes | Download, validation, transcripts, manifests, annotation UI, reporting, CPU offload if necessary | CPU offload saves GPU memory at a potentially large latency cost; report it honestly |

Approximate raw weight storage is `parameters × bytes_per_parameter`: a 24B model is ~48 GB at 16-bit, ~24 GB at 8-bit and ~12 GB at 4-bit **before** metadata, unquantized tensors, KV cache and working memory. Training adds gradients, optimizer states and activations. Four 12 GB GPUs do not automatically behave like one 48 GB GPU.

**High-compute priorities:** first fund the missing required Sarvam run; then the matched final TTS pair, broader language/speaker evaluation, independent seeds and P3 ablations. Next test full-decoder training, a larger reader or open teacher. Do not use expensive from-scratch TTS as the default response to more hardware.

QLoRA is an option for the learned text model, not a guarantee that the custom Parler decoder accepts the same adapter recipe. Validate any TTS adapter modules and gradient flow separately. For multi-GPU training, choose DDP when the full replica fits and sharding when it does not. [QLoRA paper](https://arxiv.org/abs/2305.14314), [PyTorch FSDP documentation](https://docs.pytorch.org/tutorials/intermediate/FSDP1_tutorial.html)

### 5.2 Measure before estimating completion time

1. Run a representative 30–60 minute workload including long inputs, decoding, save/reload and evaluation.
2. Record clips/audio-seconds per second for ASR/codec; tokens per second for reader jobs; seconds per optimizer step for training; time per full generated request for voice.
3. For the single SSH transcription job, estimate remaining wall time as `remaining_audio_hours × measured_RTF`, then add I/O/checkpoint overhead not already included in the timed workload. Here RTF is elapsed processing time divided by audio duration, measured on the SSH system with the chosen batching/settings. Do not divide by four; other component estimates use their own measured resource allocation.
4. Estimate training wall time as `remaining_updates × median_step_seconds + evaluation + checkpointing`. Report an uncertainty range from observed step-time variation.
5. Estimate final inference from actual request lengths and all system/baseline variants, not only the fastest five development items.
6. Add measured download, queue, restart and upload time separately. Update the schedule after the first full shard or epoch segment.

For the changed P1 path, measure denoising and ASR separately. Sum remaining denoising time and remaining ASR time, including required rate conversion/delay handling and I/O once. Do not report the old ASR-only estimate as the full new-pipeline ETA. The stages may run sequentially on SSH without keeping both models resident.

Part 1 transcription uses one logical job on the SSH system. It may stream the original shards and use internal batches, but it does not require separate job partitions or a multi-machine merge. Interruptions resume against the same frozen manifest and compatible recipe; changing the execution system requires a recorded user-approved plan change.

### 5.3 Environment separation and recovery

- Preserve the working Part 1 environment and exact vendor revision; its pinned Transformers 4.46.1 stack is historical evidence, not an instruction to force newer reader models into it.
- Preserve the separate Seed-VC environment and its pinned dependencies.
- Create isolated ASR and P3 environments with tested compatible versions. Pin custom model code alongside weights; `trust_remote_code` is not a version pin.
- Give P4 an explicit environment or compatible inference service. Avoid changing all environments just to install one evaluator.
- Capture Python/CUDA/driver/GPU/runtime versions and a package lock or exact install list per run.
- Persist source/model caches on durable storage; validate hashes when transferring between machines. Never commit tokens or log their values.
- Save checkpoints with optimizer/scheduler/RNG states where supported, and prove resume on a short diagnostic run before a long job.
- When changing GPU count, global batch, dtype or kernels, create a new recipe version. Do not describe the old and new runs as identical conditions without checking.

### 5.4 Compute ledger and frontier

One row per job: `run_id,part,purpose,gpu_type,gpu_count,start,end,elapsed_hours,gpu_hours,status,parent_run,data_hash,model_hash,precision,trainable_params,peak_vram,quality_artifact`.

Include failed jobs, baseline runs, controls, ASR, teacher generation and evaluation. Count a shared computation once in total consumption, and record which experiments reuse it. Sum simultaneous devices rather than elapsed calendar time alone. Record CPU offload and CPU-hours separately. For shared devices, document the allocation/accounting convention rather than silently inventing a utilization discount. [PS p. 21; QA p. 1]

For each trainable component, plan a small frontier such as restricted-layer/full-decoder TTS, 1.7B/4B/8B reader, or two update/data budgets. Plot separate quality axes when needed: P3 facts versus mixed-reading versus latency; P2 identity versus intelligibility. Fixed official baselines remain at prescribed settings; experimental variants are additional comparisons. A single measured point is a reference point, not evidence of a complete frontier.

<a id="s6"></a>
## 6. Foundation tasks

**Effort notation:** S = approximately 0.5–1 person-day, M = 1–3, L = 3–5, XL = split into smaller tickets after a pilot. These are planning estimates for active work, excluding GPU queues, recording recruitment and repeated experiments. Actual named owners must revise them.

### FND-01 — Establish the decision and requirement register

**Owner:** LEAD · **Reviewer:** EVAL · **Dependencies:** none · **Due:** G0 · **Effort:** S

1. Save the clarified PS, Q&A and supplied Discord clarifications with dates and hashes. Keep the submitted baseline as a historical artifact.
2. Enter official milestone timestamps and timezone; obtain the exact PS release timestamp for pre-release checkpoint checks.
3. Record named owners/reviewers and available language reviewers; reserve their time for test creation and evaluation.
4. Make a requirement-to-task checklist from Sections 11–13. Mark each obligation `unstarted`, `in_progress` or `verified`, with an artifact link.
5. Record baseline confirmation/replacement history internally. PS language/lead changes are allowed only before mid-term with organiser approval; replacing an approved baseline requires a stronger eligible choice and approval before freeze. Routine engineering changes do not automatically require a new approval. [PS p. 1]
6. Prioritise unresolved decisions by whether they block implementation, a research claim or only an optional branch.

**Artifacts:** milestone register, task board, decision log, source index. **Done when:** every hard obligation has an owner and deadline; no internal deadline is presented as an official date. This internal register does not reintroduce an “approval field” into the already prepared submission packet.

### FND-02 — Recover and validate the baseline evidence

**Owner:** OPS · **Reviewer:** EVAL · **Dependencies:** FND-01 · **Due:** G0 · **Effort:** S–M

1. Follow [FETCH_WEEK1_EVIDENCE.md](../../baselines/week1/reproduction/notebooks/FETCH_WEEK1_EVIDENCE.md) when SSH is available; extract into staging.
2. Verify every inventory hash. Compare the P1 manifest against `271fdc8a630b9fd8b3a90a30622ab00ff51279d68cdee39ce5224909b6629c36` and confirm 10,031 rows, hours and speaker count with the original code's definitions.
3. Read `training_completed.json`, configuration, data recipe and gradient receipt. Confirm the actual update count and final weight-file hashes; distinguish configured budget from completed work.
4. Recompute the 29/50 precision from the exact completed sheet and inspect ID/audio mapping. Match five-voice and nine-clone review IDs to text and audio; this previously caused confusion.
5. Recompute P2 means from per-item files and P4 correlations from predictions plus rating sheets. Preserve capped hypotheses and the historical metric status.
6. Back up trained weights separately from the lightweight evidence package. Record which artifacts remain unavailable; do not rebuild a missing ASR hypothesis from an aggregate score.

**Artifacts:** verification report, archived original evidence, model-hash receipt, updated inventory. **Done when:** available results can be traced to actual files; missing evidence is explicitly identified and assigned. No retraining is needed merely to copy evidence.

### FND-03 — Stabilise environments and smoke tests

**Owner:** OPS · **Reviewer:** TTS/VOICE · **Dependencies:** FND-02 where artifacts are needed · **Due:** G0 · **Effort:** M

1. Inventory existing scripts and environments. Map each script to its actual function rather than replacing the working stack wholesale.
2. Run the existing offline contract checks. Build short real-GPU smoke runs for ASR, TTS train/save/reload/generate, Seed-VC, Sarvam generation and the P4 scorers.
3. Include one short, one long and one awkward-script input. Verify sample rate, tokenizer selection, codec codebook count, gradient flow, finite losses and EOS handling.
4. Retain fixes already needed for the Parler training wrapper: metadata handling, explicit audio-column loading, DAC-compatible encoding and valid gradient checkpointing.
5. Test resume after an intentional short interruption. Confirm it does not silently repeat/skip inputs or load an unrelated checkpoint.
6. Save environment locks and one reproducible smoke invocation per component. Freeze only after forward/backward and real generation have worked.

**Artifacts:** environment files, smoke receipts, compatibility matrix. **Done when:** another member runs each smoke recipe on the intended hardware and gets valid artifacts. A dependency install completing is not this gate.

### FND-04 — Implement shared data and run contracts

**Owner:** OPS · **Reviewer:** DATA/EVAL · **Dependencies:** FND-01 · **Due:** G0 · **Effort:** M

1. Implement stable ASCII IDs, hash helpers, manifests and run directories with refusal to overwrite incompatible prior work.
2. Add validators for missing/duplicate IDs, unreadable paths, bad hashes, invalid sample rates, nonfinite audio and malformed CSVs.
3. Write `run.json` with input/output hashes, code revision, environment, seeds, settings and timings. Write output files atomically so partial files cannot masquerade as completed work.
4. Keep separate statuses for `not_processed`, `failed`, `rejected_by_policy`, `retained` and `complete`.
5. Add the compute ledger and cache keys. Cache identity includes model/config/audio hash and language/decoding settings, not only filename.
6. Create a final-output coverage ledger that knows every required system × input combination before generation begins.

**Artifacts:** validators, schemas, run template, job ledger. **Done when:** a missing output and a stale cache are both detected, and two independent workers cannot overwrite each other's result silently.

### FND-05 — Separate training, development and contributed tests

**Owner:** EVAL · **Reviewer:** LANG/LEAD · **Dependencies:** FND-01, FND-04 · **Due:** G0 · **Effort:** M

1. Maintain distinct registries for training data, tuning dev, sealed internal test and official contributed sets. Record parent source, speaker, text family and intended use.
2. For P1 ASR adaptation, split gold-labelled clips by speaker where feasible. Gold held-out labels must not enter ASR fitting or threshold selection.
3. Distinguish a **pipeline audit** from a **voice generalization test**. Auditing an unedited sample of pipeline outputs is appropriate for precision. TTS intelligibility on sentences used to train or tune the voice is not an independent generalization claim.
4. Keep new P1 development texts separate from TTS transcripts. Keep official 100 contributed sentences entirely out of training and tuning, including prompt/threshold selection.
5. Separate P2 development speakers and target texts from training and the official three contributed speakers. Keep P3 template/entity families apart across splits. Keep P4 speaker/text/generator groups apart where the generalization claim requires it.
6. Treat recordings made under Appendix D as evaluation-only. The explicitly permitted frozen Part 2 enrollment-adaptation procedure is an evaluation-time operation on permitted enrollment input; it does not authorize training on contributed target-sentence answers.

**Artifacts:** split ledger and leakage-check report. **Done when:** every input has an allowed use and no final inference component can see `answers/`.

<a id="s7"></a>
## 7. Part 1: automated Maithili data and matched TTS training

### 7.1 What we are building

**Required:** use the pinned Vaani Maithili pool as the only source of Maithili speech data; public pre-PS pretrained models may already contain Maithili. Other-language speech and external text are allowed. New synthetic Maithili speech is not additional permitted training data. Our generated Mai evaluation outputs are outputs, not a source to feed back into training. [PS pp. 4–6]

**Plan (v1.4):** preserve original audio, validate the (48 kHz resample → DeepFilterNet → 16 kHz resample → pyannote VAD on clean audio → IndicConformer-RNNT → KenLM → deterministic parsing → language-aware selection) chain on the 100 calibration clips against original audio (plus a resampling-only bypass control), then run the promoted recipe at full pool. Deterministic parsing is text cleanup only: strip annotation tags (`[UNK]`/`[NOISE]`/`[MUSIC]`/`[LAUGHTER]`/`[SILENCE]`, …), strip inline brackets/parentheses used as annotation, normalize whitespace and Unicode NFC, canonicalize punctuation and digits. The Hindi/unknown-language rejection and the keep/drop/repair policy run in the subsequent language-aware selection stage. Additional correction or segmentation beyond DFN+VAD still requires measured benefit. Fluent ASR text and pleasant denoised sound do not establish Maithili membership or word correctness.

One resumable transcription job on the SSH system is our chosen execution plan. Humans may start or resume the job, inspect failures and create development labels. The production keep/drop/transcribe/repair policy must be implementable without a person listening to every candidate and editing its result.

<a id="p1-single-system"></a>
### 7.2 Single-system transcription execution contract

**Scope and provenance:** user-directed on 29 October 2026. Use the existing SSH system (`cse`, account `iitm150`, repository `/home/iitm150/HP-4`) for the ASR pilot and full transcription. The reported GPU is an RTX 3060 with 12 GB VRAM; verify actual availability, driver/runtime, free memory and storage before execution. Higher-compute options for TTS, Part 3 and other components remain available.

- **One job population:** build a complete pool inventory, then freeze one `asr_job_manifest.csv` for the declared candidate population. Record excluded categories and reasons. Each selected `source_id` occurs once; the job manifest is distinct from both the prescribed baseline manifest and the final selected training manifest.
- **One verified recipe:** record source revision and job-manifest hash, denoiser and ASR checkpoint/code revisions and weight hashes, `mai` language setting, decoder, audio preprocessing, normalization, batch/precision settings, seeds where relevant, environment and host/GPU identity. Bind each ASR result to its denoised-input hash and original-parent hash. Store the receipt under a new `runs/part1_data/<run_id>/` directory. Choose the recipe using native-labelled pilot data before freezing the full-run configuration.
- **One resumable executor:** permit one active writer for a run. Stream shards and batch internally as memory allows; these are execution details inside the same job. Keep a per-ID progress ledger and atomic output/checkpoint commits. Do not use a last-row number alone as proof that earlier items completed.
- **Compatible resume:** after an interruption, verify input/audio/model/code/config identity before reusing a completed result. Resume pending or explicitly retryable failed IDs; preserve attempt history and failure reasons. Refuse incompatible reuse and create a new run/configuration version if the recipe changes. Do not mix old and new transcripts silently.
- **One validated handoff:** consolidate attempts by `source_id` into a canonical transcript table for automatic selection. Validate unique IDs, audio provenance and complete declared coverage; expose `not_processed`, `failed` and successful processing separately from later keep/drop decisions. Count GPU time across all attempts and retries. Preserve failed or unresolved work in the coverage report.
- **Protected boundaries:** read the frozen baseline only for reference. Write new inventories/manifests in `data/`, ASR outputs in `data/interim/` or the new run directory, and reports in the active evaluation/run workspace. Preserve the Vaani-only Maithili speech restriction, gold calibration/audit separation, official contributed-test exclusions and final matched TTS control.

**Start gate:** P1-01 inventory/coverage checks, P1-02 native development labels, the Section 7.3 100-clip denoising comparison, P1-03 quality/throughput results and a tested interruption/resume must pass before full-pool denoising/transcription. No full-run ETA is claimed until both stages are measured on this SSH system.

<a id="p1-denoising-gate"></a>
### 7.3 DeepFilterNet: 100-clip calibration gate before full processing

**Ownership and ordering:** DATA + LANG, reviewed by EVAL/OPS. This is the early denoising subtask of P1-05, paired with the provisional P1-03 ASR pilot after P1-02 labels and FND-03 environment checks. The remaining ASR-dependent P1-05 checks follow that pilot. P1-03 does not depend on completion of the whole P1-05 task; do not create a circular dependency. No extra canonical task ID is added.

1. Select an eligible public pre-PS DeepFilterNet checkpoint. Record its variant, code/weight/config hashes, licence/release evidence and actual SSH environment. Do not assume a default/latest download is the chosen frozen model. Denoising code and model runs are not implemented by the current source-extraction CLI.
2. Use exactly the existing **100 calibration clips**, identified by source ID/hash, with gold transcripts based on original speech. Keep **100 audit clips sealed**; do not inspect their labels or outputs to tune denoising. The same clips' processed copies do not become additional independent development items.
3. Produce original and DeepFilterNet versions in new active paths. Pin any required resampling, channel handling, delay compensation, output rate and length handling. Where rate conversion is required, include a resampling-only bypass control so a change is not automatically credited to denoising. Never merely relabel a sample rate or trim away spoken words to satisfy an API.
4. Run the same provisional IndicConformer model/decoder/settings on original and denoised versions. Compare against the same native gold; report paired CER/WER, exact-word errors, failed/capped/unknown outputs and throughput. Keep a raw-input control even though the proposed production route is denoising first.
5. Have qualified native listeners compare blinded pairs for word/consonant preservation, intelligibility, introduced artifacts and speaker-characteristic changes. Preserve item-level judgments and uncertainty. Quieter background or higher automatic quality alone is not a pass; never redefine the gold to hide lost words.
6. Predeclare the acceptance rule and report paired differences/uncertainty over all 100 source items, with scoreable CER denominators and failures explicit. Promotion needs observed transcription/usable-audio benefit without unresolved material word or identity damage. Do not invent numerical gains or claim 100 clips prove universal safety. A failed or inconclusive gate blocks full-scale processing; revise on calibration evidence or record a user-approved alternative, not an invisible bypass.
7. On passing the gate, freeze the denoising and ASR recipes together. Run the same procedure automatically on the full eligible pool on SSH, preserve originals, and retain parent/derived hashes and stage statuses. The planned retained-audio route uses the validated denoised derivative for ASR and improved TTS pairs; an ASR-only denoising/original-TTS alternative is a separate change to document before use.

**Artifacts:** calibration ID/hash list, paired raw/denoised ASR outputs, blinded native review/mapping, rate/delay checks, quality/timing comparison, pinned denoising recipe and explicit gate decision under new active run/evaluation paths. Development reservations propagate through denoised descendants; the prescribed baseline and its original audio bypass this stage entirely. The sealed audit is used later only after procedure selection.

### P1-01 — Inventory the pool and define one SSH job manifest

**Owner:** DATA · **Reviewer:** OPS · **Dependencies:** FND-04 · **Due:** G1 · **Effort:** M

1. Verify pinned repo/revision and original source listing; do not silently switch to the current dataset `main`.
2. Create one source row per original clip with source shard/row, original transcript, stable source ID, duration, speaker/district if known and audio hash. Missing speaker metadata stays unknown.
3. Preserve the existing prescribed baseline manifest separately. Classify improved-pipeline candidates: empty original text, restricted-marker text, existing plausible text and suspected language/quality problems.
4. Create one deterministically ordered `asr_job_manifest.csv` for the declared candidate population on the SSH system. Preserve stable source IDs and pinned shard/row references; streaming shard by shard must not change ID identity or population membership.
5. Assert that job IDs are unique and equal the declared candidate population. Reconcile the complete pool into selected and explicitly excluded categories; retain exclusion reasons. A pilot sample must not accidentally become the full-run population.
6. Record the inventory/job hashes and expected counts. Use the same input/result schema for the pilot and full job, with an explicit pilot subset. Finalize model/code/config pins through P1-03 before full execution.

**Artifacts:** source inventory, single ASR job manifest, population coverage audit and draft run contract. **Done when:** every pool row is accounted for, every selected candidate occurs once, and manifest construction is reproducible on the SSH system.

**Tradeoff:** streaming the original shards limits extraction/storage and I/O overhead; materializing audio may simplify later reuse at higher disk cost. Neither approach changes the single-job population. If only empty transcripts are targeted initially, state that scope; do not claim all original transcripts were corrected.

### P1-02 — Create native gold labels and an orthography policy

**Owner:** LANG + DATA · **Reviewer:** a second qualified Maithili reviewer · **Dependencies:** FND-05, P1-01 · **Due:** before ASR/policy selection · **Effort:** L plus reviewer time

1. Sample across empty/nonempty text, districts, speakers, durations, noise and likely Hindi/Maithili ambiguity. Proposed starting budget: 200 clips, expanded where uncertainty remains; this is not a PS quota.
2. Record independent judgments of language, exact spoken words, audio usability, overlapping speakers and uncertainty. Include acceptable Hindi/English insertions within otherwise valid Maithili.
3. Resolve disagreements for a labelled development resource while preserving original judgments. Do not force an uncertain clip into a false confident label.
4. Write a short accepted-orthography guide with native-approved examples: spelling variants, English words in Latin script, disfluencies, incomplete words, numbers and punctuation. Avoid converting Maithili morphology into Hindi.
5. Split gold data into calibration and sealed audit partitions before tuning. Keep speaker overlap visible if insufficient speakers prevent a clean split.
6. If adapting ASR, build a separate gold training subset; exclude sealed audit labels from it.

**Implemented selection correction:** treat literal `NA` and documented placeholders as unknown speaker metadata for grouping, retaining raw values. Unknown clips group by audio hash; keep known speakers and identical audio separated across calibration/audit while disclosing that unknown identities can overlap. Use [the v2 reselection handoff](../Part_1_Dev_Reselection_SSH.md), preserve the original extraction identity and v1, account for prior use before declaring a new audit sealed, and propagate the union of old/new reservations to improved/ASR training. The mandated complete baseline control remains unchanged. This is a metadata bug fix, not a new architecture or evidence that native labels already exist.

**Artifacts:** gold labels, reviewer records, orthography guide, split IDs. **Done when:** ASR and filter errors can be counted against native labels rather than another model's guesses.

**Interpretation:** native review establishes development evidence. Hand-correcting every final retained transcript is not our proposed automatic pipeline; evaluate any human-corrected upper bound separately.

### P1-03 — Validate IndicConformer before scaling transcription

**Owner:** DATA · **Reviewer:** LANG · **Dependencies:** P1-02, FND-03 · **Due:** G1 · **Effort:** M

1. Record the exact available IndicConformer checkpoint/code revision and its licence/release evidence. Use `mai` for the intended Maithili transcription experiment; do not simply force Hindi because its text appears more familiar.
2. Run CTC and RNNT decoding on the 100 calibration clips using the model's supported interface, with original and DeepFilterNet versions paired under identical ASR settings. Save raw outputs before any text cleanup; use this provisional experiment for Section 7.3 rather than requiring a final ASR recipe before the comparison.
3. Measure native word match, diagnostic CER/WER under documented normalization, language substitutions, hallucinations during silence and named-word errors. Compare originally transcribed and empty-original groups.
4. Audit whether the wrapper exposes token/posterior/alignment information. Do not label an invented number “ASR confidence” when the interface returns only text.
5. If genuine posterior access is unavailable, use explicitly named signals such as two-decoder agreement, duration/text plausibility or a separately calibrated classifier. Agreement can reproduce shared errors; verify it on native labels.
6. Run a timed representative batch on the SSH system, including long/noisy clips. Select the decoder/config using quality and throughput, verify interruption/resume through denoising and ASR on pilot IDs, pass Section 7.3, then lock the combined Section 7.2 recipe before launching the single full job.

**Artifacts:** decoder comparison, error taxonomy, model/config pin, SSH environment/host receipt, measured ASR capacity and pilot resume check. **Done when:** native evidence supports the chosen recipe and the same SSH job can reproduce and safely resume it.

**Fallback:** if Maithili errors are severe, adapt ASR on legal Vaani gold training data or compare a different eligible open ASR. Larger compute may enable a second ASR for disagreement analysis; it does not make consensus ground truth.

### P1-04 — Transcribe and resume the single SSH job

**Owner:** DATA; one named SSH run operator · **Reviewer:** OPS · **Dependencies:** P1-01, P1-03 · **Due:** before G4 · **Effort:** M plus measured inference time

1. Start one executor on the SSH system with its frozen job manifest and the promoted DeepFilterNet/ASR recipe. Log host/GPU, both model/code/config hashes, decoder, batch size, precision and per-stage/attempt timing; prevent simultaneous writers to the same run.
2. Read/decode original audio and validate finite samples; preserve original file bytes. Create the validated denoised derivative with pinned rate/delay handling, then an ASR inference copy at the required rate. Verify input/parent hashes; a failed enhancement remains a processing failure, not a silent raw-audio fallback.
3. Write one result per source ID atomically, including transcript, status and reason. Checkpoint progress frequently.
4. Resume or retry only explicit failed/unprocessed records using the documented policy. Reuse completed outputs only if input/audio/model/code/config hashes match; preserve previous attempt records and refuse incompatible reuse.
5. Consolidate checkpointed results by source ID into one canonical transcript table; reject unexpected IDs, duplicate canonical rows or inconsistent results. Resolve conflicts by rerunning the declared recipe, not selecting whichever transcript looks better without a defined rule.
6. Reconcile counts: assigned = completed + failed + not_processed, with disjoint current states. After a complete selection pass, completed = retained candidates + rejected candidates. Report pending selection or processing work separately; do not count failures as intentional quality drops.
7. Publish the immutable canonical transcript table, coverage/failure ledger and run receipt with all attempt timings; sum actual compute across initial execution, interrupted attempts and retries.

**Artifacts:** raw ASR outputs, canonical transcript table, per-ID progress/failure ledger, job coverage report, run receipt and GPU ledger. **Done when:** every intended source has a terminal processing outcome with residual failures disclosed, coverage reconciles, and the single SSH procedure can reproduce its output without manual transcript editing. Do not label a run with unprocessed IDs complete.

**Recommended speed option:** bucket batches by duration to reduce padding, while retaining per-item IDs. If changing precision/batching changes outputs, log it as a new experimental configuration rather than combining runs invisibly.

### P1-05 — Implement acoustic quality, alignment and segmentation checks

**Owner:** DATA · **Reviewer:** TTS/LANG · **Dependencies:** P1-02, FND-03 for early denoising; provisional P1-03 outputs for paired ASR evidence and later alignment checks · **Due:** Section 7.3 before full processing; remaining checks before G4 · **Effort:** L

Execute the DeepFilterNet/100-calibration gate in Section 7.3 before full-pool denoising/transcription. This early subtask can start after labels/environment checks; do not wait for full P1-03 completion to begin it. The following transcript-dependent checks use the provisional/frozen ASR recipe as appropriate.

1. Detect unreadable/empty audio, nonfinite samples and severe clipping. Measure speech activity, silence fraction and duration; retain the diagnostic values.
2. Add noisy/overlapping-speaker/music detection only when calibrated. A quiet speaker or dialect must not be rejected solely for unusual acoustic statistics.
3. Test text-duration plausibility and repetition checks on gold labels. Use language-sensitive ranges; a hard character-per-second threshold is a heuristic until validated.
4. Check alignment using available CTC/frame information or a validated aligner. Verify actual support for Maithili and English insertions; a generic forced aligner can confidently align the wrong words.
5. If splitting clips, store parent ID, start/end timestamps and derived-audio hash. Avoid overlapping crops that repeatedly count the same speech as independent training pairs.
6. Preserve the required original-versus-DeepFilterNet calibration comparison. Additional trimming/segmentation remains an experiment; compare its word/speaker effect separately instead of attributing every change to denoising.

**Artifacts:** quality features, alignment/segmentation records, ablation results, automatic rejection reasons. **Done when:** false rejection/retention is measured and every accepted derived segment can be traced to permitted pool speech.

**Chosen production route:** DeepFilterNet precedes transcription only after Section 7.3 passes. Original audio remains preserved for provenance and raw controls; the prescribed baseline always uses its unchanged original audio. Any conditional bypass must itself be calibrated, frozen and documented before full processing.

### P1-06 — Distinguish Maithili from Hindi and select a policy

**Owner:** DATA + LANG · **Reviewer:** EVAL · **Dependencies:** P1-02, P1-04, P1-05 · **Due:** G4 · **Effort:** L

1. Build language judgments from native-labelled Vaani clips. Script alone is insufficient because Hindi and Maithili both use Devanagari.
2. Test candidate evidence: acoustic language representation, text morphology/lexicon features, ASR agreement and a trained classifier on legal labelled data. Do not interpret forced-language ASR as proof of language membership.
3. Calibrate thresholds on calibration data; include an uncertain/review-for-development category. The selected production behavior rejects Hindi, other-language and unresolved unknown-language speech, using validated evidence rather than the forced ASR language or an annotation marker alone. Hindi/English words inside otherwise valid Maithili remain acceptable. Processing failure stays distinct from language rejection.
4. Combine language, acoustic quality and transcript reliability into explicit keep/drop/repair rules. Version threshold values, feature models and normalization.
5. Plot retained hours, speaker count, district coverage, duration distribution and difficult-word coverage across thresholds. Plot pair precision separately.
6. Evaluate the locked policy once on the sealed native audit. Report category-level errors, confidence intervals and any subgroup disproportionately removed.

**Artifacts:** versioned selection policy, precision/coverage plots, language confusion table. **Done when:** a frozen script can apply every production decision and the choice is justified by data quality **and** useful coverage.

**Tradeoff:** a very strict policy can win sampled precision while starving TTS of speakers and phonetic variety. Choose the operating point using TTS pilot results as well as audit precision. Do not promote the largest retained dataset merely because it is larger.

### P1-07 — Build the final candidate corpus and preserve the control

**Owner:** DATA · **Reviewer:** TTS/OPS · **Dependencies:** P1-06 · **Due:** G4 · **Effort:** M

1. Construct candidate `pipeline_manifest.csv` with stable IDs, text, paths and audio hashes; sort by pair ID.
2. Verify native-script/English-script handling against the orthography policy. Preserve raw and processed transcripts in provenance, but expose only the intended training text to TTS.
3. Check exact duplicate audio, overlapping segments and repeated IDs. Report approximate duplicates separately and decide an automatic treatment before freeze.
4. Declare the exact final training population. If only a subset is actually used, the final pipeline manifest must reflect that population; do not freeze an unused showcase corpus as the training output.
5. Validate the prescribed baseline independently: originally nonempty text → reject `[unintelligible]`, `[inaudible]`, `<UNKNOWN_SEGMENT>` case-insensitively → remove other angle/square tags, retaining enclosed words → delete curly-braced text → delete `--` → collapse whitespace/drop empty → retain original audio once. No ASR correction or extra quality filtering belongs in this baseline. [PS pp. 5–6]
6. Publish corpus statistics and audit hashes. Ensure every final training utterance fits the recipe or is handled by a declared method before starting the matched pair.

**Artifacts:** candidate manifest, original baseline manifest, provenance table, corpus report. **Done when:** every training item is traceable, both manifests validate and the two populations remain distinct.

### P1-08 — Establish the TTS recipe with a real pilot

**Owner:** TTS · **Reviewer:** VOICE/OPS · **Dependencies:** P1-07, FND-03 · **Due:** G4 · **Effort:** L plus GPU time

1. Start from the pinned `PUB_TTS`. Preserve the audio codec, text/prompt tokenizers and architecture settings required by that checkpoint.
2. Build training records containing audio, transcript and conditioning description. Our old generic high-quality description may mismatch spontaneous noisy data; compare a conservative shared description with automatically measured descriptions in a pilot.
3. Resample training inputs appropriately for the checkpoint, preserving original manifest audio/hash and documenting the transform. Precompute codec tokens keyed by audio and codec settings; verify round-trip audio and codebook count.
4. Use a short pilot to compare restricted-layer tuning with a larger decoder-unfreeze or validated adapter recipe. Check nonzero gradients, finite losses, save/reload and actual generated speech.
5. Add legal Hindi/Tamil/English replay if needed to reduce forgetting. Use exactly the same non-Maithili data, mix policy and schedule in the baseline/improved controls.
6. Choose an update budget, global batch, optimizer, learning rate schedule, trainable mask, seeds and checkpoint-selection rule using development evidence. A proposed starting LR search for decoder tuning is `5e-6, 1e-5, 2e-5`; these are experiments, not validated optimal values.
7. Define the eligible maximum lengths and handling of every final item. Do not silently truncate words or let the loader filter audio that the final manifest claims to use.

**Artifacts:** recipe JSON, pilot checkpoints, generated dev audio, quality/memory/throughput table. **Done when:** the recipe runs on the intended hardware and generates understandable speech without unacceptable H/T/E forgetting.

**High-compute branch:** test full decoder fine-tuning, then text-conditioning adaptation only if needed. Freeze the codec initially. Learning new codec weights is an expensive separate hypothesis and should not enter the critical path without evidence.

### P1-09 — Train the matched baseline and improved models

**Owner:** TTS · **Reviewer:** EVAL · **Dependencies:** P1-08 · **Due:** G5 · **Effort:** M plus two measured training budgets

1. Create two run configurations differing only in the Part 1 training manifest and unavoidable consequences of its contents.
2. Match starting checkpoint, non-P1 data, random seeds, preprocessing method, trainable modules, optimizer, hyperparameters, number of optimizer updates, checkpoint selection and inference settings.
3. Use an update-based schedule. Equal epochs on different-size datasets are not equal training steps. Record examples/audio duration seen in both runs and any repetition in the smaller corpus.
4. Run and save periodic checkpoints plus optimizer/RNG state. If one branch fails, resume faithfully; if the recipe changes, apply the change to both branches and document the new pair.
5. Prefer a fixed final update count for the main comparison to avoid cherry-picking. If selecting by dev performance, predeclare the same selection rule and dev set for both branches.
6. Verify final model hashes, effective trainable count, data-use audit and actual completed updates. Pass both through the same final downstream recipe, including VC.
7. If resources permit, repeat the pair with additional seeds to test whether the finding survives training randomness.

**Artifacts:** paired configurations/checkpoints, training receipts, hashes, compute accounting and paired outputs. **Done when:** the data treatment is the only intended difference and both complete voice branches produce comparable outputs.

### P1-10 — Evaluate the pipeline and cloned Maithili voice

**Owner:** EVAL + LANG · **Reviewer:** TTS/VOICE · **Dependencies:** P1-09, P2-04 · **Due:** G5 · **Effort:** L plus listening time

1. Draw an unbiased internal sample from each complete manifest for pair precision. Keep a separate diagnostic sample enriched for hard cases; do not blend it into the headline estimate without correct sampling weights.
2. Have listeners independently assess exact words, clean audio and Maithili membership. Preserve disagreement and accepted spelling variants.
3. Use separate unseen Maithili development sentences and unseen H/T/E enrollment voices. Proposed progression: 20 sentences for diagnosis, then 60 or more with varied lengths and rare sounds; choose size based on uncertainty and time.
4. Generate baseline/improved versions on identical sentences and enrollment clips; randomize blind presentation. Judge intelligibility, identity and naturalness, not only a pleasant timbre.
5. Use native evidence as the main Maithili diagnostic. Whisper auto-language CER remains an explicitly disclosed proxy, not the forced-language H/T/E official CER configuration.
6. Report retained-data coverage, precision, matched voice comparison, error categories, uncertainty and compute. Preserve failures in denominators.

**Artifacts:** pair audits, blind voice comparisons, failed-word/identity examples, final P1 experiment report. **Done when:** we can explain whether better data caused better cloned Maithili speech and where it did not.

**Final official behavior:** freeze two complete manifests; use the released seed for 200 pairs from each and the official 30 sentences/speaker. If fewer than 200 pairs exist, missing positions count incorrect. Official listener recruitment/scoring belongs to organisers; our internal checks do not replace it. [PS p. 6, Appendix A]

<a id="s8"></a>
## 8. Part 2: multilingual speech and voice conversion

### 8.1 Main implementation and alternatives

**Plan:** use the Part 1-adapted multilingual Indic Parler model for source speech, followed by Seed-VC conditioned on a short enrollment. The explicit voice-conversion route is permitted by the PS. The official public comparison remains the eligible public system recorded in the baseline, using original public weights. [PS pp. 7–8, 20]

| Design | When to prefer it | What must be demonstrated |
|---|---|---|
| Shared adapted TTS + shared VC | Main path; simple integration and common timbre control | H/T/E retention, Maithili improvement, content preservation through VC |
| Language-specific TTS adapters + shared VC | Shared tuning causes measurable forgetting | Deterministic language selection, all weights disclosed, smooth mixed-language behavior |
| Several independent TTS models + shared VC | One source remains substantially weaker for a language | Higher storage/load cost, language-boundary prosody and speaker continuity; candidate/baseline eligibility handled separately |
| TTS with native voice cloning | An eligible alternative outperforms the two-stage route | Same evaluation inputs and a fair comparison; architecture change recorded |
| VC fine-tuning or frozen enrollment adaptation | Identity remains weak after content is good | Unseen-speaker improvement without worse words; no manual per-test-speaker tuning |

Do not default to four full models merely because four languages are required. First determine whether shared weights plus adapters solve the measured problem. A router cannot use a target reference recording or human correction unavailable at inference.

### P2-01 — Diagnose the current Hindi/Tamil/English failures

**Owner:** VOICE · **Reviewer:** LANG/EVAL · **Dependencies:** FND-02 · **Due:** G1 · **Effort:** M

1. Recover original `text_<lang>.csv`, source TTS WAVs, converted WAVs, enrollment references and Whisper per-item hypotheses.
2. For each request, listen to and transcribe both the TTS source and converted output; annotate wrong words, missing/extra speech, repetitions, poor script reading and identity changes.
3. Run the same ASR settings on source and converted audio; use native judgments to separate TTS failure, VC degradation and ASR recognition failure.
4. Inspect the Tamil ASR-capped item in full. Verify waveform duration, silence, repetition, sampling rate, target text/ID alignment and forced target-language settings. A high CER does not by itself identify the faulty stage.
5. Check the public TTS description, tokenizer, attention masks, EOS and language/script support. Test the original checkpoint on additional independent texts before attributing every issue to Maithili adaptation.
6. Save a stage-by-stage table and select the next intervention from evidence. Any changed scoring configuration becomes a new dev protocol and applies uniformly to the compared systems; preserve the Week-1 numbers.

**Artifacts:** per-item diagnosis, source/converted comparisons, prioritized defect list. **Done when:** each major failure category has an identified or explicitly unresolved origin and a targeted next experiment.

### P2-02 — Build a useful multilingual development matrix

**Owner:** EVAL + LANG · **Reviewer:** VOICE · **Dependencies:** FND-05 · **Due:** G1, expand before G5 · **Effort:** L

1. Select research-permitted recordings or consented development speakers. Verify actual permitted use and identity metadata rather than assuming a public filename proves speaker identity.
2. Include enrollment in Hindi, Tamil and English, and target speech in H/T/Indian English/Maithili. Start with at least two known development identities per enrollment language if recruitment allows; list any missing cells.
3. Author/curate multiple independent target sentences per language. Proposed diagnostic budget: 20 texts per language across short/long, questions, numerals, rare sounds and ordinary speech. Increase after observing uncertainty.
4. Reserve unseen speakers and sentence families for internal testing. Obtain matched multilingual real recordings for normalized development comparisons when feasible; do not fabricate denominators when unavailable.
5. Retain a pronunciation audit by target-language competent listeners, including Indian-English judgments. FLEURS `en_us` remains historical development evidence, not Indian-English ground truth.
6. Choose a balanced evaluation subset with one manifest shared by every candidate and baseline.

**Artifacts:** speaker/text matrix, consent/licence records, common dev/test manifest. **Done when:** measurements cannot be explained solely by one reused sentence and one easy voice.

### P2-03 — Stabilise multilingual source TTS

**Owner:** TTS · **Reviewer:** VOICE/LANG · **Dependencies:** P2-01, P2-02, P1-08 · **Due:** G4 · **Effort:** L plus training

1. Compare `PUB_TTS`, the preliminary P1 model and new P1 candidates on the same H/T/E/Mai texts before VC.
2. Use measured language regressions to choose replay proportions or language adapters. A proposed small replay grid is 0%, 25% and 50% non-Maithili examples; adjust only through recorded experiments.
3. Verify that every replay utterance is licensed and that any Maithili speech remains from Vaani. Keep non-P1 data identical in the P1 baseline/control pair.
4. Test language/script handling at the input. An internal language flag is useful only if the implementation actually conditions on it; do not assume the prompt tokenizer interprets arbitrary tags.
5. If routing is chosen, define it before inference, hash the routing map and test unsupported/ambiguous cases. P3 mixed inputs need a coherent bilingual strategy; independently generating each word is likely to damage prosody and must not be assumed acceptable.
6. Select a source recipe that meets intelligibility gates in all four languages and record per-language costs.

**Artifacts:** source-TTS comparison, replay/adapter decision, frozen language-input contract. **Done when:** a source-speech regression cannot be hidden by an averaged multilingual metric.

### P2-04 — Validate enrollment and voice conversion

**Owner:** VOICE · **Reviewer:** EVAL · **Dependencies:** P2-02, P2-03 · **Due:** G4 · **Effort:** L

1. Implement enrollment validation: mono conversion as needed, finite samples, duration ≤30 seconds, deterministic preprocessing and resampling. Do not obtain extra reference speech for an evaluation person.
2. Cache speaker features by enrollment hash and exact encoder/config. Test that switching speakers invalidates the cache.
3. Run the existing offline Seed-VC configuration as a stable starting point: pinned v1 weights, 25 diffusion steps, CFG 0.7, length 1.0 and no F0 conditioning.
4. On development data, compare a small step/CFG grid, preserving the public baseline settings. Measure content before/after VC, identity, naturalness and latency together.
5. Inspect conversion of Maithili phonetic contrasts and English words; the content encoder's general capability is not proof of lossless content preservation.
6. Verify all sample-rate boundaries with real waveform resampling, not file-header rewriting. Preserve source WAVs, converted WAVs, enrollment and configuration for each request.
7. Make enrollment handling automatic for unseen speakers. Do not tune settings individually after hearing their official outputs.

**Artifacts:** conversion configuration, identity/content tradeoff table, complete four-language outputs. **Done when:** the same callable procedure accepts a new enrollment and produces all four languages with recorded quality and timing.

### P2-05 — Test VC fine-tuning only if the diagnosis warrants it

**Owner:** VOICE · **Reviewer:** TTS/EVAL · **Dependencies:** P2-04 · **Due:** G5 · **Effort:** L plus GPU time · **Priority:** conditional

1. State the target failure: identity transfer, source-speaker leakage, Tamil content damage or Maithili degradation. Avoid an undirected fine-tune.
2. Assemble legal training recordings with diverse speakers. For Maithili, use only permitted pool speech; do not train on freshly generated Maithili TTS or contributed evaluation recordings.
3. Test the pinned Seed-VC training path on a small batch, including save/reload. If changing model family/version for training, record a separate candidate rather than treating it as the old baseline.
4. Hold out speakers and languages/text patterns needed for the generalization claim. Compare original versus fine-tuned VC with identical source TTS and enrollment inputs.
5. Require an identity benefit with acceptable intelligibility and native pronunciation. A speaker-specific gain on training voices is not evidence of unseen-speaker cloning.
6. If using evaluation-time adaptation, freeze allowed enrollment inputs, trainable mask, steps, optimizer, seed and initialization; include its time in full-system latency. Default to zero-shot conversion until adaptation wins a proper held-out comparison.

**Artifacts:** training-data manifest, original/adapted comparison, final VC hash and decision. **Done when:** the change survives unseen-speaker evaluation or is explicitly rejected with evidence.

The pinned Seed-VC repository supports fine-tuning and warns that speaker-similarity gains can accompany worse word error. Treat its runtime claims as upstream examples, not our ETA. [Seed-VC training documentation](https://github.com/Plachtaa/seed-vc/blob/51383efd921027683c89e5348211d93ff12ac2a8/README.md)

### P2-06 — Freeze the voice backend and controlled comparison

**Owner:** VOICE · **Reviewer:** LEAD/EVAL · **Dependencies:** P2-04; P2-05 if promoted; P1-09 · **Due:** G4 for chosen recipe, G5 for evidence · **Effort:** M

1. Compare public baseline, adapted TTS without conversion, adapted TTS with original VC and any promoted VC change on the same matrix.
2. Include intelligibility, target-native pronunciation, identity, naturalness, failures and latency. Evaluate Maithili through the P1 development voice study as well.
3. Record exactly what each ablation tests. “No VC” measures conversion's effect but cannot independently isolate a later VC-training change; that needs original versus adapted VC.
4. Select the final pre-P3 voice recipe and hash TTS, adapters, VC, encoders, vocoder, router, tokenizers and configs.
5. Give READER a stable API and a few validated fixtures. Keep a release candidate usable while researching later alternatives.
6. If the backend subsequently changes, rerun decisive P3 comparisons on the new common backend. Do not compare an old Sarvam audio set with a new student voice and attribute the difference to the reader.

**Artifacts:** `VOICE_PRE_P3` bundle, public-baseline bundle, P2 control report, interface fixtures. **Done when:** P3 and P1 controls can invoke the appropriate frozen voice variants without manual setup.

<a id="s9"></a>
## 9. Part 3: learned reading, the lead research contribution

### 9.1 Main research direction

**Proposed hypothesis:** a compact reader trained on context-sensitive language decisions and meaning-preserving spoken forms can reduce fact/name and language-switch errors relative to the fixed prompted Sarvam baseline, while retaining voice identity and potentially reducing complete-system latency.

Start with a **full-reply learned frontend** feeding the shared P2 voice. This keeps the research comparison understandable. Add streaming as a second hypothesis only after quality is established. A larger 4B/8B student or larger open teacher is welcome if it improves a measured bottleneck; smaller is not automatically better, and bigger earns no automatic credit.

Potential research ingredients, each requiring ablation:

- Context-sensitive language/script decisions for ambiguous Latin words and Tamil suffixes.
- Training that penalizes wrong amounts, missing ID characters and reordered facts more strongly than cosmetic spelling differences.
- Hard negative/counterexample training derived from actual reader and speech failures.
- Entity-aware buffering with a small trained readiness model for low-latency input streams.

These are hypotheses, not established novel claims. Fine-tuning Qwen or distilling Sarvam alone is not enough to assert novelty; show what differs from prior work and what the controlled experiment teaches. [PS pp. 9–10, 25]

### P3-01 — Define cases, accepted readings and errors

**Owner:** READER + LANG · **Reviewer:** EVAL · **Dependencies:** FND-05 · **Due:** G1 · **Effort:** L

1. Define development categories: language ambiguity, script conversion, Tamil morphology, amounts/scale, dates, time, PNR/vehicle/phone/UPI/email IDs, names, language switches and prosody.
2. Author a small balanced development suite before training. Proposed start: 100 replies per language pair, with a separately reserved internal test; expand difficult categories as uncertainty warrants. This is distinct from the official 50+50 contributed replies.
3. Annotate raw spans, entity type, semantic value/character sequence, allowed spoken variants, language decisions and name pronunciation references where available.
4. Follow Appendix B: preserve lakh/crore scale; do not read punctuation literally; read every ID character in order; allow permitted grouping/double/triple variants. Names are judged by sound against references, not by an invented universal transliteration.
5. Define a failure taxonomy that separates reader text error from speech realization error and ASR measurement error.
6. Create split groups by template family, entity strings/name families and domain. Randomly splitting near-identical templates is insufficient evidence of generalization.

**Artifacts:** development schema, accepted-reading policy, categorized dev/test sets and review guide. **Done when:** two qualified reviewers can explain why a proposed reading passes or fails without seeing which model generated it.

Illustrative case: `₹2.5 cr` may be read as “two point five crore”; “twenty-five million” violates the stated scale convention even if numerically equivalent. Example text in this specification is for explanation, not automatically approved P3 training data.

### P3-02 — Run the exact required Sarvam baseline

**Owner:** READER · **Reviewer:** OPS/EVAL · **Dependencies:** FND-03, P3-01, working interim P2 voice · **Due:** G1; rerun final comparison by G5 · **Effort:** M plus inference

1. Obtain the exact `sarvamai/sarvam-m` revision in Section 3.3 and record weight/tokenizer hashes. Use local/open-model inference, not a closed commercial API.
2. Select 4-bit or higher precision and record the quantization implementation and derived weight hashes. Test memory with the real prompt and generation budget before scheduling the complete run.
3. Copy Appendix C exactly into a versioned prompt file, replacing only `{reply}`. Use one user message, no system message, the original pinned chat template and thinking disabled.
4. Decode greedily with one beam, at most 1,024 new tokens and no repetition penalty (`1.0` in implementations using a multiplicative parameter). Ensure sampling is disabled; do not accidentally inherit sampling from a generic example.
5. Decode only the newly generated tokens, remove special tokens and pass the remaining output unchanged to the baseline voice. Do not apply our reader, semantic repair, punctuation cleanup or a second LLM to this baseline output.
6. Save raw reply, rendered prompt, generated token IDs/text, stop reason, timing and final audio. Diagnose cap/empty failures during development without silently excluding them.
7. Score facts/names and all three mixed-language questions by listening on the dev suite. Record complete-system timing on the same hardware used for the learned candidate.
8. Once `VOICE_PRE_P3` is chosen, regenerate/re-evaluate both candidates on it. If P3 changes voice weights later, preserve the pre-P3 baseline checkpoint as required.

**Artifacts:** exact prompt/template/config, baseline outputs, first scores, latency, weight hashes. **Done when:** the prescribed model actually runs and its voice outputs have first measured numbers. Hardware delay is not a replacement for this baseline.

The pinned Sarvam card exposes an `enable_thinking` switch; use it to implement the PS setting. Generic model-card sampling suggestions do not override Appendix C. [Pinned Sarvam model card](https://huggingface.co/sarvamai/sarvam-m/blob/01534a53c46f2788e392dbb3d994e0fa8f04d3fd/README.md)

### P3-03 — Build legal, auditable reader training data

**Owner:** READER + LANG · **Reviewer:** LEAD · **Dependencies:** P3-01 · **Due:** G4 · **Effort:** XL, stage after pilot

1. Inventory useful text resources such as Dakshina and Aksharantar for transliteration. Verify licences, language coverage and revision; they provide starting supervision, not complete agent-reply labels.
2. Create training case templates with amounts, dates, names, mixed scripts and ID categories. Exclude real personal account/phone information; synthetic identifiers must still follow the intended reading policy.
3. If model-generated, use **only open models** for every generated P3 training example, rewrite, augmentation or label. Do not use closed chat APIs and then describe their edited outputs as human-only data.
4. Record teacher checkpoint, model size, tokenizer, prompt, decoding settings, seed, raw output and acceptance decision. There is no model-size cap; a larger teacher requires measured benefit and compute reporting.
5. Use deterministic semantic checks where possible: parse amounts, preserve currency/scale, compare expanded ID character order and detect additions/deletions. These checks supplement native review; they do not prove all meanings or names are correct.
6. Have bilingual reviewers audit a stratified sample and all high-risk categories in a small gold subset. Record correction provenance and uncertainty.
7. Deduplicate by raw/target text, template family and entity patterns across splits. Keep official contributed replies and name recordings out of teacher prompts, retrieval stores and training.
8. Scale in stages: first hundreds for a learning smoke test, then a proposed 10k balanced examples per pair, then 50k–100k only if quality/error coverage justifies it. These are optional workload stages, not minimum PS sizes.

**Artifacts:** training/dev/test JSONL, teacher/source manifests, audits and split report. **Done when:** every generated example has an eligible source, accepted target and split membership; a held-out family cannot be reconstructed from near-identical training variants.

**Tradeoff:** one teacher is simpler and cheaper; multiple open teachers may surface disagreements but multiply cost and can share errors. Begin with one audited teacher and use a second only for specific unresolved categories. Do not recycle evaluation answers into training after freeze.

### P3-04 — Select the student and representation

**Owner:** READER · **Reviewer:** LANG/VOICE · **Dependencies:** P3-01, P3-03 pilot · **Due:** G4 · **Effort:** M–L

1. Compare the proposed Qwen3 1.7B, 4B and/or 8B candidates on script copying, Hindi/Tamil character coverage, long IDs and short supervised adaptation. Run only the shortlist fitting current capacity.
2. Pin the chosen checkpoint and compatible environment. Inspect tokenizer fragmentation and truncation for actual Hindi/Tamil scripts and mixed suffixes.
3. Start with direct spoken-form text output. Keep structured span labels as training-side supervision or a separate intermediate representation; ensure the P2 backend receives ordinary supported text.
4. Disable unnecessary reasoning in production and train the model to emit only the desired representation. Test the exact template and EOS behavior.
5. If comparing a compact encoder-decoder or edit/tagging model, give it the same training supervision and held-out cases; report capacity and latency honestly.
6. Choose the initial student based on measured semantic error and quality/compute, not a general language leaderboard. Reserve a larger model as an accuracy reference if it helps test whether capacity is the bottleneck.

**Artifacts:** candidate audit, chosen representation, model/tokenizer pin and resource profile. **Done when:** one candidate can be trained and its outputs can be consumed by the actual TTS without special unsupported tokens.

[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) and [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) are candidate checkpoints, not already validated H/E or T/E readers for this task.

### P3-05 — Train the first learned reader

**Owner:** READER · **Reviewer:** OPS/EVAL · **Dependencies:** P3-03, P3-04 · **Due:** G4 · **Effort:** L plus GPU time

1. Prove the training path on a tiny training-only subset: verify labels, loss masking, nonzero gradients and the ability to fit examples. Never report this memorization check as generalization.
2. Use supervised raw-reply → accepted spoken-form targets, masking prompt tokens from the target loss when appropriate.
3. Start with LoRA/QLoRA when useful; candidate adapter ranks such as 16 and 32 are pilot choices. Validate actual target modules and save/reload adapters with the base checkpoint.
4. Compare uniform loss to a defined fact/ID/name-sensitive objective. If weighting spans, validate token alignment and normalization; wrong span mapping can overweight irrelevant tokens.
5. Use a shared train budget and clear selection rule. Evaluate dev semantic errors and spoken outputs periodically; token loss alone cannot select the best voice reader.
6. Save all recipe/data/teacher hashes, training curves and resource measurements. Test the exported checkpoint in a fresh inference process.
7. With larger GPUs, compare a larger student or full fine-tuning as a separate run. Change one factor at a time in the decisive study.

**Artifacts:** trained reader, training logs, dev error table, reload proof. **Done when:** team-trained weights demonstrably improve the intended behavior or produce a clear negative result that motivates the next controlled change.

### P3-06 — Build semantic checks and hard-negative learning

**Owner:** READER · **Reviewer:** LANG/EVAL · **Dependencies:** P3-05 · **Due:** G5 · **Effort:** L

1. Mine **development/training** failures: wrong crore/lakh, missing zero, reordered ID letters, English/Hindi ambiguity, misplaced Tamil suffix and name transliteration.
2. Construct training counterexamples using permitted human/open-model sources. Keep original entity values and mark exactly what is incorrect.
3. Add a trained verifier, edit model or rejection-aware objective only if there is a testable hypothesis. A handcrafted checker can assist but cannot alone satisfy the learned-contribution requirement.
4. If adding inference-time validation/repair, define its inputs, retry budget, fallback and deterministic selection before evaluation. Apply equivalent checks in ablations to isolate what training adds.
5. Evaluate ordinary replies as well as targeted hard cases so the model does not become cautious, verbose or unnatural everywhere.
6. Record unsuccessful repairs and any new hallucinations. Exclude official held-out answers from all repair information.

**Artifacts:** categorized failure corpus, counterexample recipe, verifier/repair implementation if promoted, ablation. **Done when:** the additional mechanism's contribution is measured separately from the base fine-tune.

**Fallback:** keep the simpler trained frontend if verification adds latency without reducing semantic failures. Rules-only can remain an additional comparison, not the main contribution.

### P3-07 — Evaluate what listeners actually hear

**Owner:** EVAL + LANG · **Reviewer:** READER/VOICE · **Dependencies:** P3-02, P3-05, P2-06 · **Due:** G5 · **Effort:** L plus listening

1. Generate raw-text, Sarvam-rewritten and learned-reader variants with the same appropriate voice backend/enrollment and matched inputs.
2. Keep the rewritten text for diagnosis, but score the emitted speech. A correct text expansion can still be pronounced incorrectly by TTS or damaged by VC.
3. For every fact, ask listeners for the words heard, then compare with accepted readings under Appendix B. For names, use consented pronunciation references when available; report missing references as a dev limitation.
4. For every reply, ask right language, same person and naturalness independently. Count a pass only when all three are yes.
5. Average fact/name accuracy within each reply first, then across listeners/replies. Do not pool all entities in a way that lets replies with many numbers dominate.
6. Report H/E and T/E separately, category-specific failures, identity changes at switches and paired uncertainty. Keep ASR-only proxies separate from native-listening results.
7. Have an independent reviewer audit a random set of pass/fail decisions and inspect disagreements without changing the system's locked outputs.

**Artifacts:** blind audio comparisons, entity/readings judgments, mixed-language ratings, per-reply results. **Done when:** the headline evidence measures the actual task and can locate reader versus acoustic failures.

### P3-08 — Run the decisive lead-part ablations

**Owner:** LEAD + READER · **Reviewer:** EVAL · **Dependencies:** P3-07 · **Due:** G5 · **Effort:** L plus experiments

Use a small designed matrix; not every combination is necessary. All rows must share the correct voice and evaluation population.

| ID | Comparison | What it establishes |
|---|---|---|
| R0 | Raw reply → common voice | Diagnostic severity without a reader; not the official baseline |
| R1 | Fixed Sarvam Appendix C → common pre-P3 voice | Required baseline |
| R2 | Untrained student under the candidate's task prompt → same voice | Separates fine-tuning benefit from the starting model/prompt |
| R3 | Plain supervised student → same voice | Main learned starting point |
| R4 | R3 + proposed semantic/span/hard-negative mechanism | Contribution-specific gain |
| R5 | R4 with that mechanism removed, same data/budget where feasible | Causal ablation rather than a differently resourced comparison |
| R6 | Best full-context reader versus lookahead variants | Quality/latency tradeoff |

1. Predeclare the main comparison, quality measures, acceptable degradation margins and decision rule before looking at the sealed internal test.
2. Match data, update budget, initial weights and seeds for the contribution-specific comparison. Report unavoidable differences rather than hiding them.
3. Repeat the decisive contrast across seeds if affordable; use paired item bootstrap and failure-category counts.
4. Include a data-only ablation if synthetic data quality is part of the claim, and a model-size comparison if efficiency is part of the claim.
5. Write a result narrative even if the hypothesis fails: what failed, on which cases, and what evidence rules out the easy explanations.

**Artifacts:** ablation matrix, uncertainty, error analysis, lead claim draft. **Done when:** a reviewer can distinguish gains from training, data, model size, backend changes and the proposed research ingredient.

### P3-09 — Optional entity-aware lookahead and streaming

**Owner:** READER + VOICE · **Reviewer:** EVAL · **Dependencies:** P3-07 quality gate · **Due:** G5; cut if it threatens G6 · **Effort:** XL · **Priority:** optional research

1. Define two benchmark modes: complete reply available at time zero, and simulated incremental text arrival. Freeze arrival rate/timestamps; do not compare different input availability as if it were a model gain.
2. Begin with deterministic chunk/word-boundary buffering. Compare full context with lookahead budgets such as 2, 4 and 8 completed words.
3. Never commit an unfinished currency amount, date, ID, name token or incomplete Unicode sequence. Stream transport may deliver partial bytes/subwords; buffer to valid text boundaries first.
4. Train a small readiness/boundary head or compact reader to predict when enough context exists to commit a spoken span. Freeze its uncertainty threshold and fallback to more context. Measure wrong early commitments explicitly.
5. If using a small draft model plus a larger verifier, specify which output becomes audible, how verification happens and whether it adds net delay. Do not count unverified speculative text as delivered correct speech.
6. Carry speaker conditioning across chunks and handle TTS/VC state, context, overlap and sample-rate boundaries. Independently synthesized short chunks can lose prosody and identity; test before claiming streaming voice quality.
7. Commit each audible segment once. A later textual correction cannot retract audio already played. Save the input-arrival and audio-emission timelines.
8. Compare against non-learned buffering at the same lookahead to show whether the trained readiness component helps.

**Artifacts:** streaming protocol, timing traces, premature-commit errors, audio-boundary review and quality/latency frontier. **Done when:** first-audio latency improves for the **complete** system without clearly worse facts/names or mixed-language quality.

**Tradeoff:** more lookahead reduces ambiguity but delays output; shorter chunks can lower first-audio time while making speech choppy. STACL's wait-k idea is relevant methodological reading, not proof that its translation method transfers to our task. [STACL paper](https://aclanthology.org/P19-1289/)

### P3-10 — Measure complete-system efficiency

**Owner:** OPS + EVAL · **Reviewer:** READER/VOICE · **Dependencies:** P3-07; P3-09 if retained · **Due:** G5 · **Effort:** M

1. Define time zero, model warm/cold state, enrollment processing, first playable audio and completion. Report both warm and cold behavior if claiming deployment efficiency.
2. Measure reader, TTS, VC and I/O separately, plus the end-to-end critical path; do not add overlapped timings incorrectly.
3. Compare learned pipeline against Sarvam + baseline voice on the same hardware, inputs, enrollment and compatible resident/offload conditions.
4. Include quantization, model loading, text buffering and any per-speaker adaptation. CPU offload on only one side is a resource configuration difference, not a pure algorithmic speed gain.
5. Report median/p95 time to first audio, total time, RTF, peak memory, model sizes and error counts. Use repeated timing trials on a fixed dev suite; timing repeats do not authorize cherry-picking final audio.
6. Plot quality alongside latency. Do not promote a fast model that drops facts or changes speakers at language switches.

**Artifacts:** timing protocol, raw traces, comparable quality/latency tables. **Done when:** another member can reproduce the complete-system comparison and no component is omitted from the claim. [PS p. 9]

### P3-11 — Select and freeze the reading system

**Owner:** LEAD · **Reviewer:** READER/EVAL · **Dependencies:** P3-08, P3-10 · **Due:** G6 · **Effort:** S

1. Choose the strongest supported quality/cost point within the final evaluation capacity budget.
2. Freeze student/base/adapter weights, tokenizer, prompts, text processing, chunk policy, any checker/fallback, seeds and voice dependencies.
3. Preserve exact Sarvam assets and the required pre-P3 voice hash separately.
4. Verify all entity categories and both language pairs on the sealed internal test; report the outcome rather than repeatedly retuning against it.
5. Remove optional streaming or complex repair if it remains unstable; retain a complete trained frontend with a clear controlled comparison.

**Artifacts:** P3 release bundle, decision record, research claim with limits. **Done when:** the lead system is learned, complete, reproducible and scientifically compared with the prescribed baseline.

<a id="s10"></a>
## 10. Part 4: evaluator development

### 10.1 What must be built beyond naming three models

UTMOS, WavLM and IndicConformer are starting components. The submitted evaluator must implement the PS input/output contract and return naturalness, pronunciation and speaker-similarity scores, plus actual word decisions on minimal-pair items. IndicConformer transcription is not automatically phonetic pronunciation assessment, and WavLM cosine is not automatically calibrated human judgment.

**Main plan:** keep public UTMOS and WavLM as stable starting references; develop an acoustic, transcript-aware pronunciation module using IndicConformer where its exposed representations permit it. Start with a simple public-ASR word adapter for minimal pairs, then compare a trained acoustic distinction model. Train criterion-specific heads only if development labels support a credible held-out experiment.

### P4-01 — Complete the public-baseline interface

**Owner:** EVAL · **Reviewer:** OPS · **Dependencies:** FND-03, FND-04 · **Due:** G1 · **Effort:** M

1. Implement the PS manifest reader with `clip_id,audio_path,language,text,reference_audio_path,target_word,contrast`. Allow unused columns to be empty for the appropriate criterion.
2. Return `clip_id,criterion,score` with exact criterion names, and `predicted_word` for minimal-pair items. Preserve all IDs; validate numeric finite scores.
3. Wrap actual public UTMOS22/SpeechMOS, WavLM cosine and the disclosed Whisper-CER pronunciation proxy. Name each exact implementation and hash its weights/config.
4. Extend the public baseline with a reproducible word-output adapter, for example free ASR decoding followed by comparison to the two candidate words, with a documented `unclear` rule. It must identify the heard word, not simply echo `target_word`.
5. Test minimal-pair words in different scripts/normalizations and ties. Never output the literal column names `target_word` or `contrast` as labels; output the actual word or `unclear`.
6. Record the baseline definition and any organiser-required replacement/confirmation internally. A newly added adapter is not evidence that the original six-clip baseline already measured word identification.

**Artifacts:** public evaluator CLI, schema fixtures, complete output example. **Done when:** every requested field can be produced without answer data. Baseline output completeness matters as well as final-system completeness. [PS pp. 11–12, 20–21]

### P4-02 — Build development labels that test generalization

**Owner:** EVAL + LANG · **Reviewer:** LEAD · **Dependencies:** FND-05, P4-01 · **Due:** G4 · **Effort:** XL plus listening

1. Create a separate development corpus in Hindi and Tamil from multiple TTS systems and human recordings with valid rights. Keep it distinct from the official contributed corpus.
2. Include variation in naturalness, pronunciation and identity independently: clear but wrong word, correct words with artificial prosody, natural wrong-speaker speech and clean correct examples.
3. Obtain separate 1–5 labels per criterion, ideally two independent qualified listeners per clip, preserving original labels and disagreement.
4. Add genuine minimal-pair labels for the word actually heard and within-text cross-system comparisons with shared target references.
5. Split by text family, speaker and source generator as appropriate. Use leave-one-generator-out testing for a generalization claim; random clip splits alone can reward recognition of the generator.
6. Start with a manageable pilot, then expand toward a proposed 200–400 clips per language if training heads is justified. Record that these are internal budgets, not the official 100–150 contributed-set counts.
7. Measure usable agreement/word/ranking coverage before fitting. Balanced score distributions matter more than simply collecting many identical “good” clips.

**Artifacts:** dev label corpus, rater guide, grouped splits and coverage report. **Done when:** the model can be evaluated on unseen content/speakers/generators and the label budget supports the claimed conclusion.

### P4-03 — Improve naturalness only with held-out ranking evidence

**Owner:** EVAL · **Reviewer:** LANG · **Dependencies:** P4-02 · **Due:** G5 · **Effort:** M–L

1. Run the fixed public predictor on all dev clips and inspect per-language correlation, systematic errors and out-of-domain behavior.
2. Compare a small regression/ordinal/ranking head over frozen speech features with limited encoder fine-tuning if enough labels exist.
3. Keep generator IDs, filenames and hidden metadata out of the features. Audit whether duration/noise shortcuts explain apparent gains.
4. Test unseen generators and ordinary clean clips alongside deliberately degraded examples.
5. Remember that a strictly monotonic remapping of one score preserves its ranking and therefore cannot by itself improve Spearman on the same items. Do not claim a ranking improvement from cosmetic calibration.
6. Prefer the public predictor if the learned change does not generalize. Report the negative result and label limitations.

**Artifacts:** naturalness comparison, model/feature pin and failure analysis. **Done when:** a held-out improvement is established or the simple public predictor is retained with an honest limit.

### P4-04 — Evaluate speaker similarity as a separate criterion

**Owner:** EVAL + VOICE · **Reviewer:** LANG · **Dependencies:** P4-02 · **Due:** G5 · **Effort:** M

1. Use 16 kHz audio and the correct speaker-verification embedding interface, with explicit normalization and cosine.
2. Test genuine same-person cross-language recordings and different-person examples across pitch/channel/accent differences where licensed data permits.
3. Compare raw cosine with a learned calibration/ranking head or acoustic-condition features only on development data. Keep naturalness labels out of the identity target.
4. Evaluate within-text rankings with the **same intended speaker reference**; changing the reference changes the question.
5. Inspect false high similarity on wrong words or poor-quality clips; identity is one criterion, not an overall success score.
6. Preserve the unmodified named WavLM checkpoint for official P2 automatic measurement even if P4 uses an adapted identity evaluator.

**Artifacts:** identity criterion results, held-out speaker analysis, final component decision. **Done when:** any adaptation improves the target criterion on new speakers without being confused with the official P2 metric implementation.

[WavLM speaker-verification model card](https://huggingface.co/microsoft/wavlm-base-plus-sv)

### P4-05 — Develop IndicConformer-based pronunciation evidence

**Owner:** EVAL + DATA · **Reviewer:** LANG · **Dependencies:** P4-02, P1-03 implementation knowledge · **Due:** G5 · **Effort:** L

1. Verify whether the chosen open implementation exposes acoustic features, CTC posteriors and useful time alignment. A text-only/ONNX wrapper may not expose what training a new head needs.
2. Define pronunciation errors with native Hindi/Tamil experts: aspiration, dental/retroflex, consonant length, vowel length and nasalization, plus language-appropriate distinctions.
3. Compare free ASR transcript error with acoustic candidate/word likelihood or a trained feature head. Keep alignment failures visible.
4. If scoring candidate transcriptions, construct both alternatives under the same carrier/context and normalize for relevant length effects. Forced matching to the intended text alone is insufficient.
5. Train any pronunciation score head on pronunciation labels, not naturalness labels or ASR confidence as unquestioned truth.
6. Test cases where ASR's language model “corrects” a mispronounced word; the evaluator must judge what the audio contains. Examine sound contrasts locally, not just whole-sentence CER.
7. If the pinned IndicConformer cannot expose necessary features, use a documented open acoustic implementation or simpler public proxy as the fallback and report the limitation.

**Artifacts:** feature-access proof, pronunciation features/head, contrast error table, comparison with Whisper-CER proxy. **Done when:** improvements are validated against human pronunciation judgments on held-out audio.

### P4-06 — Build minimal-pair word identification

**Owner:** EVAL · **Reviewer:** LANG · **Dependencies:** P4-02, P4-05 · **Due:** G5 · **Effort:** L

1. Create a native-validated inventory of contrasting words, carrier sentences and expected time regions where available. Do not assume every plausible written pair forms a valid spoken contrast.
2. Obtain independent heard-word labels from actual audio. Preserve cases where listeners disagree or choose `unclear`.
3. Implement a simple public-ASR mapping baseline and a candidate acoustic classifier/scorer. Train only on allowed development training splits.
4. Set an `unclear` rule from calibration data using low confidence, close alternatives or insufficient speech evidence; do not choose it after seeing official answers.
5. Evaluate held-out words, speakers and generators. Check whether the model always predicts the intended target, which would hide pronunciation errors.
6. Report accuracy on agreed labels, including agreed `unclear`, plus confusion matrices by sound contrast and abstention frequency.

**Artifacts:** word classifier/adapter, contrast inventory, word predictions and error matrix. **Done when:** every minimal-pair input produces one valid label and the model responds to the audio, not merely the intended text.

### P4-07 — Validate ranking, correlation and coverage

**Owner:** EVAL · **Reviewer:** OPS · **Dependencies:** P4-03, P4-04, P4-06 · **Due:** G5 · **Effort:** M

1. Implement the exact filters and averaging in Section 12 before optimizing models against them.
2. Count usable clips per set/language/criterion after the listener-disagreement filter; verify variable ratings and minimum coverage.
3. Build within-set, same-text/language, different-system pairs with consistent human preference. For identity, enforce the same reference speaker; count each pair once.
4. Evaluate public and developed evaluators on the same held-out items/pairs and the same bootstrap draws.
5. Inspect constant vectors, ties, invalid labels and missing rows explicitly. A missing output cannot be disguised by dropping a row from the scoring join.
6. Keep per-generator and per-contrast results alongside aggregates and explain what the six-clip Week-1 result could not establish.

**Artifacts:** scoring library, exact fixture checks, coverage tables, comparison report. **Done when:** published metrics can be recomputed from predictions and labels without the model and without manual exclusions.

### P4-08 — Use the evaluator on P2/P3 without creating a feedback trap

**Owner:** EVAL + VOICE + READER · **Reviewer:** LEAD · **Dependencies:** P4-07 · **Due:** G5–G6 · **Effort:** M

1. Score development P2/P3 outputs with a fixed evaluator version; preserve its version with every experiment.
2. Use scores to find suspicious outputs and prioritize native auditing. Do not equate evaluator improvement with speech improvement until independent listeners confirm it.
3. Keep a sealed human-labelled set that is not used to train the evaluator or repeatedly select the speech model.
4. If the evaluator is retrained, rerun comparison tables consistently and disclose that model selection used the earlier version.
5. Do not add post-generation best-of-N selection to the final window. The final rules require one output per input without choosing among several generations.

**Artifacts:** diagnostic dashboard/table, audited examples, frozen evaluator bundle. **Done when:** the evaluator helps identify real failures and its own blind spots are documented. Its use on our voices is optional development work, not separate results credit. [PS p. 11]

<a id="s11"></a>
## 11. Contributed test sets and manual work

### 11.1 Exact mid-term inventory

| Part | Required contribution | Inputs versus answers |
|---|---|---|
| P1 | 100 newly written Maithili sentences, 5–20 words each, everyday topics | `inputs/sentences.csv`: `sentence_id,text`; no audio required for this contribution |
| P2 | Three consenting multilingual adults not in public datasets; H/T/E enrollment respectively; 10 recorded reference sentences in each of the other two languages per speaker | 3 enrollment clips + target texts in inputs; **60 target reference recordings** in answers |
| P3 | 50 H/E replies + 50 T/E replies; ≤40 words each; every reply contains a fact or name | Raw replies in inputs; accepted readings and consented name pronunciation recordings in answers |
| P4 | 100–150 clips **per language**, Hindi and Tamil; ≤20 s each; at least 3 TTS systems plus humans; ≥20 minimal-pair items per language | Clips, reference audio and evaluator manifest in inputs; `clip_metadata.csv` in answers; organisers add criterion/heard-word labels |

These counts are official requirements. Development budgets elsewhere in this spec do not replace them. All four tasks should begin before the models are finished. [PS pp. 5, 7–8, 9–12, 26]

### TEST-01 — Recruit, consent and record safely

**Owner:** LANG · **Reviewer:** LEAD · **Dependencies:** FND-01 · **Due:** recruitment starts at T0; complete before G2 · **Effort:** L plus scheduling

1. Recruit the three required multilingual P2 speakers and appropriate name/human-recording contributors. Verify age ≥18 and the P2 condition that speakers are not in any public dataset.
2. Explain the Appendix D evaluation use, voice cloning, event sharing, withdrawal and deletion terms before recording. Use the exact organiser template with actual contact/deletion details.
3. Keep signed forms privately and make them available to judges on request; exclude them from `test_set.zip`.
4. Record in a quiet room, one speaker, no music/other voices, mono WAV ≥16 kHz and ≥16-bit samples. Keep raw files and a metadata/consent link by pseudonymous speaker ID.
5. Plan extra takes for recording faults before submission, but do not artificially edit phonemes to create misleading reference pronunciations. Record accepted selection and processing.
6. Track withdrawal requests before mid-term opens. Record deletion date for recordings, clones and speaker embeddings, and plan deletion across remote/local backups as required.

**Artifacts:** private consent ledger/forms, recording checklist, pseudonymous media inventory. **Done when:** every new recording has valid permitted use and the submission contains no signed forms or institute-identifying details. [PS pp. 8, 21, 32]

### TEST-02 — Author the 100 Maithili sentences

**Owner:** LANG · **Reviewer:** independent Maithili reviewer · **Dependencies:** TEST-01 only if recording helpers; FND-05 · **Due:** G2 · **Effort:** M–L

1. Write 100 original understandable everyday sentences. Do not copy Vaani or public text.
2. Use native words in Devanagari and English words in Latin. Cover varied sounds, sentence structures and common contexts naturally; do not optimize for our model's known vocabulary.
3. Count 5–20 words per item, assign unique stable ASCII IDs and validate UTF-8 CSV formatting.
4. Have a native reviewer check meaning, spelling acceptability and language. Keep review changes before submission with an authorship record.
5. Seal the file from training/tuning, including from P1 voice prompt selection and reader training. Do not share it with other teams outside organiser distribution.

**Artifacts:** exact `inputs/sentences.csv`, validation receipt and private authorship/review record. **Done when:** all 100 items satisfy the format and originality conditions; they are not our ordinary dev sentences.

### TEST-03 — Produce the three P2 speaker contributions

**Owner:** LANG + VOICE · **Reviewer:** EVAL · **Dependencies:** TEST-01 · **Due:** G2 · **Effort:** L plus recordings

1. Assign Speaker A Hindi enrollment, B Tamil and C English. Capture 10–30 seconds of natural speech for each; ≤30 seconds is a hard limit.
2. Write new everyday reference sentences of 5–20 words. For each speaker, record 10 sentences in each of the other two languages: A→Tamil/English, B→Hindi/English, C→Hindi/Tamil.
3. The same sentence texts may be reused across speakers where language coverage matches; every required reference must be that speaker's own recording. Do not reuse another speaker's WAV.
4. Check intelligibility and absence of personal information; accented non-native speech is permitted. Do not replace natural references with a voice clone.
5. Package enrollment clips/text in inputs and target-sentence WAVs in answers. Validate all 3 enrollments and 60 references, speaker IDs and language counts.
6. Keep this official set out of general model training. Any development evaluation using our own contributions must respect the consent and held-out restrictions.

**Artifacts:** P2 input/answer folders, consent linkage, 63-clip audit. **Done when:** all counts, durations, formats and speaker/language mappings pass a second person's audit.

### TEST-04 — Author P3 replies and accepted readings

**Owner:** LANG + READER · **Reviewer:** EVAL · **Dependencies:** P3-01, TEST-01 · **Due:** G2 · **Effort:** L

1. Write 50 realistic H/E replies in Latin script and 50 T/E replies in Tamil script with English words in Latin. Use everyday banking, travel, healthcare/government-service style contexts without real personal data.
2. Keep each reply ≤40 words and include at least one amount/date/time/ID/name. Balance types so the set tests more than easy integers.
3. Mark every fact/name occurrence, its span and accepted spoken readings. Include natural Appendix B variants; do not restrict valid forms to the words our model prefers.
4. Record consented reference pronunciation for every name. Deduplicate name audio only if the same accepted pronunciation applies and the mapping is unambiguous.
5. Have bilingual reviewers independently check the policy, word order, scale and character coverage. Resolve ambiguous dates/context before submission rather than expecting listeners to guess intent.
6. Put replies in inputs and accepted readings/name recordings in answers. Store answer references by stable reply/entity IDs; no hidden-answer content enters model inference.

**Artifacts:** 100 replies, accepted-reading tables, name recordings and consent links. **Done when:** every entity is scorable and all required references exist. Official contributed examples are not used to train our reader.

### TEST-05 — Build P4's diverse contributed corpus

**Owner:** EVAL + LANG · **Reviewer:** VOICE · **Dependencies:** TEST-01, P4-01 · **Due:** G2 · **Effort:** XL plus generation/recording

1. Select at least three genuinely distinct TTS systems plus human recordings. Attribute exact systems, versions, settings and dates. Our own P2 system or a commercial TTS source may be one source under the PS; closed APIs cannot be inside our submitted evaluator or baselines.
2. A practical **proposed** layout is 30 intended texts × four sources (three TTS plus human) = 120 clips per language. Keep every clip ≤20 seconds. This is a design option, not an organiser-prescribed allocation.
3. Include at least 20 minimal-pair **occurrences** per language. For margin, plan 10 native-validated contrast carriers rendered by three TTS systems, giving 30 candidate occurrences, plus other ordinary items. Check actual audio and vary contrasts/speakers; repetition alone is weak coverage.
4. Render the same texts across systems with the same `text_id`. For any speaker-similarity pair to be comparable, use the same target-speaker reference. If a source cannot clone that reference, document its role and resulting quality rather than pretending it is matched.
5. Supply reference audio in inputs for identity scoring, including human clips. Ensure the reference is an independent recording, not simply the evaluated clip itself.
6. Create `answers/clip_metadata.csv` with `clip_id,system_id,text_id`; never expose it to evaluator inference.
7. Verify all required audio rights and consent. Do not fabricate official human ratings: organisers supply two independent criterion ratings and heard-word annotations per applicable clip.
8. Conduct a preliminary internal audit for diversity and likely usability. After mid-term feedback, repair coverage shortfalls as instructed, retaining the version history.

**Artifacts:** 200–300 total H/T clips, exact input manifest, reference recordings, metadata, provenance and coverage audit. **Done when:** counts/formats pass and the design can support correlation, agreed words and same-text cross-system rankings. [PS pp. 11–12]

### TEST-06 — Validate and package all four sets

**Owner:** OPS + EVAL · **Reviewer:** LEAD · **Dependencies:** TEST-02 through TEST-05 · **Due:** G2 · **Effort:** M

1. Validate unique case-sensitive ASCII IDs, word/duration limits, language, encoding, audio format and all paths.
2. Check counts explicitly: P1 100; P2 3 enrollments + 60 references; P3 50+50; P4 100–150 per language and ≥20 minimal-pair occurrences per language.
3. Verify inputs/answers separation and that no signed forms, credentials, institute names or unrelated training artifacts enter the ZIP.
4. Cross-check every referenced file against archive contents. Test extraction and loading on another machine/account.
5. Save the ZIP hash and submission receipt. Keep a correction log for mid-term feedback; do not overwrite the submitted version invisibly.

**Artifacts:** `test_set.zip`, validator report, hash and submission record. **Done when:** a teammate can inspect every required item without finding a broken link, missing answer reference or prohibited extra file.

<a id="s12"></a>
## 12. Measurement and statistical implementation

### 12.1 Common rules

1. Store per-item predictions, references, eligibility decisions and component hashes before computing aggregates.
2. Join by stable IDs and validate complete coverage. Never rely on CSV row order or filename sorting to match randomized listening IDs.
3. Preserve raw metrics separately from normalized competition points. Never clamp raw CER to 1.
4. For official CER use `openai/whisper-large-v3` with sentence language forced to Hindi, Tamil or English as appropriate. Normalize hypothesis and reference with Unicode NFC, lowercase, punctuation removal and whitespace collapse. Use the same implementation for system and real references. [PS p. 20]
5. Save the ASR hypotheses, decoding settings, maximum lengths, stop reasons and audio hashes. During development choose a sufficient complete-transcription policy and freeze it. Capped Week-1 hypotheses remain provisional evidence; do not quietly convert them into official complete transcriptions.
6. Maithili has no corresponding Whisper language token in the existing setup. Its auto-language score is a disclosed diagnostic; P1's official voice score is listener-based, not Maithili Whisper CER.
7. Use the specified WavLM speaker-verification model with real waveform resampling to 16 kHz and documented embedding normalization. Keep its public weights unchanged for official P2 scoring.
8. Official listening is conducted by organisers. Internal listeners estimate development performance and guide research; label their results accordingly.
9. Do not select thresholds or checkpoints on final evaluation answers. `answers/` is first available for scoring after outputs lock.

### 12.2 Part 1 measures

**Pipeline precision:** a listener passes a pair only when spoken words match, audio is clean and speech is Maithili rather than Hindi; permitted mixing and accepted orthography apply. For each pair, average its listeners' binary judgments, then average pair scores. Official scoring samples 200 from each frozen manifest; if fewer exist, missing positions count incorrect under the fixed denominator. Points = `2.5 × improved_pipeline_precision`. Baseline precision is reported alongside it, not subtracted. [PS p. 6]

**Voice:** the seed selects 30 held-out sentences and one pooled Part 2 speaker, preferring a team with a different P1 language, with the Appendix A fallback. At least 10 native listeners hear the enrollment and blinded comparisons with seeded ring neighbours. Unintelligibility or failed identity loses by 3; if both fail, the rating is 0. Aggregate over listeners, sentences and opponents, excluding our contributed sentences from our score. Points = `2.5 × (CMOS + 3) / 6`. Generate the voice-gain baseline on the same sentences/speaker and report it. [PS p. 6]

### 12.3 Part 2 measures

For each target language `l ∈ {hi,ta,en}`, compute all eligible item means separately.

```text
speaker_ratio_l = clip01(mean_cosine_system_l / mean_cosine_real_l)
intelligibility_ratio_l = clip01((1 - mean_CER_system_l) / (1 - mean_CER_real_l))
speaker_points = 2 × mean_l(speaker_ratio_l)
intelligibility_points = 1.5 × mean_l(intelligibility_ratio_l)
```

If a reference denominator is zero or negative, use the corresponding own value clipped to `[0,1]`: cosine for similarity, `1−CER` for intelligibility. Do not divide and then hide an invalid denominator. Raw language means and reference values must also be reported. [PS pp. 8, 23]

Naturalness and pronunciation are separate organizer CMOS comparisons: up to 25 seeded items per language, up to three other teams, at least five native listeners, and only comparisons whose speaker neither team contributed. Each is worth `0.75 × (mean_CMOS + 3) / 6`. All automatic item outputs are required; the 25-per-language subset is for listening, not a licence to generate only 75 total outputs. [PS p. 8]

### 12.4 Part 3 measures

The seed selects 25 H/E and 25 T/E replies from other teams plus one eligible pooled Part 2 speaker. Both the learned system and fixed baseline speak the same 50 replies. At least five native listeners inspect each blinded version once. [PS p. 10]

```text
fact_score(listener, reply) = correct facts and names / facts and names in that reply
fact_score(reply) = mean over listeners
facts_and_names = mean over replies
fact_points = 3 × facts_and_names

mixed_pass(listener, reply) = right_language AND same_person AND natural
mixed_score(reply) = mean over listeners
mixed_language_reading = mean over replies
mixed_points = 2 × mixed_language_reading
```

Words heard for facts are compared with accepted readings; script/spelling/spacing/punctuation differences are ignored as the policy states. An unlisted but Appendix-B-valid reading can be accepted by organisers. Names use the reference pronunciation recording. Do not replace this with string equality of the reader's output or an entity-micro-average over the whole corpus.

### 12.5 Part 4 measures and coverage

**Agreement:** for each contributed set, language and criterion, retain clips where the two human ratings differ by at most one point. Require ≥30 usable clips, variation in each listener's ratings and variation in their average. Compute Spearman between predictions and mean human rating, and the human-reference correlation between the two listeners on the same clips. Average over qualifying sets for each language/criterion, then over available criterion/language combinations. Normalize the resulting aggregate by the correspondingly averaged human reference and clip to the allotted points. If the reference is nonpositive, use the own correlation clipped to `[0,1]` under the shared fallback. Constant prediction vectors score zero. [PS pp. 12, 23]

**Word identification:** include only qualifying language sets with at least 10 agreed minimal-pair items. Both listeners must agree on the actual word label, including `unclear`. Compute accuracy of predicted labels on those eligible items. Invalid labels count incorrect; missing labels are missing outputs. Weight: 1 point.

**Pairwise ranking:** within each contributed set, use each eligible unordered pair once: same language/text ID, different systems, and both listeners strictly preferring the same clip for that criterion. Speaker-identity pairs also share the target reference. Require at least 10 usable pairs for that criterion/language. Compute accuracy separately for naturalness and speaker similarity, then average over those criteria as specified. Predicted ties are wrong. Weight: 1 point.

**Unavailable evaluation-data fallback:** omit unavailable criterion/language combinations from the relevant averages. If word identification or ranking has no qualifying data, move its points to agreement. If agreement has none, divide five points among available other measures. If none qualify, award the prescribed neutral 2.5. These are evaluation-pool fallbacks, not permission for our system to omit outputs. [PS p. 12]

### 12.6 Exact deterministic selection

Implement Appendix A rather than using `random.sample`.

```text
key = SHA256(UTF8(decimal_seed + "|" + selection_name + "|" + item_id))
order = ascending unsigned full-digest integer; ties by ascending UTF-8 bytes of ID
take first m
```

No BOM, trailing newline, extra spaces or leading zeros in decimal values. Pooled IDs are `team_id/item_id`; local/team IDs use ASCII letters, digits, periods, underscores and hyphens. Selection uses the exact names below.

| Selection name | Population | Count |
|---|---|---:|
| `part1_sentences` | Pooled held-out sentences in our P1 language under the Part 1 protocol | 30 |
| `part1_ring` | Teams in our P1 language | All, connect first/last into ring |
| `part1_pipeline_pairs` | Complete frozen improved manifest | 200 |
| `part1_baseline_pairs` | Complete frozen prescribed baseline manifest | 200 |
| `part1_speaker` | Pooled P2 speakers from teams with other P1 languages; all pooled speakers if none | 1 |
| `part2_items_hi`, `part2_items_ta`, `part2_items_en` | Eligible pooled items, excluding our contributions | 25 each |
| `part2_opponents` | Other Track 1 teams | Up to 3 |
| `part3_speaker` | Pooled P2 speakers except ours | 1 |
| `part3_replies_hi-en`, `part3_replies_ta-en` | Pooled replies of that pair except ours | 25 each |

Part 1 specifically defines a common language pool/ring and excludes a team's own sentences from its score. Preserve those Part 1 rules rather than applying a generic Parts 2–4 exclusion at an arbitrary stage. Record any organiser-provided final selection clarification before implementing the final manifest. With two teams the ring yields one opponent; otherwise use the two neighbours. For rejected unintelligible contributed sentences, follow organiser decisions and next-in-hash-order replacement. [PS pp. 5–6, 19, 28–29]

### 12.7 Exact bootstrap and confidence intervals

1. Sort eligible items by case-sensitive ID in ascending UTF-8 byte order. Use pooled IDs where applicable. A ranking-pair ID is the two sorted pooled clip IDs joined by `~`.
2. Use 1,000 replicates, `r=1…1000`; each draws `n` items with replacement, `j=0…n−1`.
3. Draw index is `int(SHA256(UTF8(seed|bootstrap|measure|r|j)),16) mod n`, with exact separators and decimal encoding.
4. Recompute the metric in each replicate; sort 1,000 values; endpoints are zero-based positions 24 and 974, with no interpolation.
5. Use the same draws for system/baseline paired measures, except the two P1 precision populations use separate keys. Bootstrap items, not listeners.
6. P2 resamples each language then averages equally. P4 agreement resamples within set/language/criterion and preserves qualifying sets and averaging weights; ranking resamples each criterion then repeats its averaging.
7. Treat constant correlated vectors as correlation 0 inside P4 replicates. Do not discard or redraw awkward replicates.

Exact measure keys:

```text
precision_pipeline
precision_baseline
part1_voice
part2_speaker_similarity/<language>
part2_intelligibility/<language>
part2_naturalness/<language>
part2_pronunciation/<language>
facts_and_names
mixed_language_reading
part4_agreement/<team_id>/<language>/<criterion>
part4_word_identification
part4_pairwise_ranking/<criterion>
```

Use the PS worked check: with seed `123`, measure `facts_and_names`, replicate `1`, `n=10`, the first three draws must be indices `0,8,1`. For internal multi-seed model studies, distinguish across-training-seed variability from the required within-evaluation-item bootstrap. [Appendix A, pp. 28–30]

### 12.8 Required scoring fixtures

| Fixture | Expected behavior |
|---|---|
| Missing prediction row | Coverage failure, not a smaller scoring denominator |
| CER above 1 | Preserve raw value; normalize points afterward |
| Nonpositive real-reference denominator | Apply shared own-value fallback |
| Constant P4 predictions | Correlation 0 |
| Human criterion disagreement >1 | Exclude from that criterion's agreement only |
| Minimal-pair label `unclear` agreed by both | Valid word-identification target |
| Minimal-pair labels disagree | Exclude from word-identification eligible set |
| Predicted pairwise tie | Incorrect |
| Different target reference for an identity pair | Ineligible identity ranking pair |
| No CMOS opponent with shared items | Prescribed half-points fallback |
| Fewer than 200 P1 pairs | Missing official sample positions count incorrect |
| Same text with multiple voices | Keep item-level metrics; do not claim independent text coverage |
| Permuted CSV rows | Identical scores after ID-based join |

<a id="s13"></a>
## 13. Integration, freeze and final delivery

### INT-01 — Build one callable system with explicit variants

**Owner:** OPS + VOICE · **Reviewer:** every part owner · **Dependencies:** FND-04, working component candidates · **Due:** first version G1; final G6 · **Effort:** L

1. Define one orchestration layer selecting `part1_control`, `part1_improved`, `part2_public`, `part2_final`, `part3_fixed`, `part3_learned`, `part4_public` and `part4_final` where applicable.
2. Reference model manifests rather than relying on whichever checkpoint happens to exist in a default folder.
3. Make language, enrollment, text, system ID, seeds and output paths explicit. Validate every request before spending GPU time.
4. Separate preprocessing, model execution and scoring so models never read answers.
5. Preserve the original text/audio, intermediate reader text/source TTS and final output with linked hashes for diagnosis.
6. Add a coverage check, atomic outputs and documented recovery for interrupted execution. Preserve valid completed outputs rather than regenerating several alternatives and choosing one.
7. Provide thin documented wrappers around the existing scripts or new modules. New command names are implementation tasks, not commands users should assume already work.

**Artifacts:** orchestration code, variant registry, end-to-end fixtures. **Done when:** all four parts and their baselines can be run through documented commands without editing source paths by hand.

### INT-02 — Produce the mid-term evidence and report

**Owner:** LEAD · **Reviewer:** EVAL/all owners · **Dependencies:** G1, TEST-06 · **Due:** G3 then M · **Effort:** L

1. Write a ≤6-page report plus references: precise P3 hypothesis/prior work, baseline eligibility and measured results, per-part error analysis, controlled-comparison design and revised plan.
2. Include the actual current system numbers even when unimpressive. Distinguish native checks, automatic proxies and prescribed metrics.
3. Produce `results.csv` with baseline/current results for all four parts on our dev data. If organisers supply a schema, use it; otherwise document the chosen fields and keep it stable.
4. Attach the validated `test_set.zip`. Test that the archive contains only intended contribution folders and all referenced files.
5. Explain changes from Week-1 choices with measured reasons. A missing baseline remains missing; do not present its model name as evidence that it runs.
6. Submit only required top-level files through the authorised team process and retain receipt/hash records.

**Artifacts:** `report.pdf`, `results.csv`, `test_set.zip`. **Done when:** counts/formats/page limits pass and every mid-term claim has an evidence pointer. No Track 2 `round0.zip` is required for us. [PS p. 26]

### INT-03 — Rehearse a complete mock evaluation

**Owner:** OPS + EVAL · **Reviewer:** member who did not implement the orchestrator · **Dependencies:** P1-10, P2-06, P3-11, P4-07, INT-01 · **Due:** G6 · **Effort:** L plus inference

1. Create a mock release with independent development-era inputs, fake pooled team IDs and a fixed seed. Do not use actual contributed answers for tuning the release.
2. Exercise sampling, ring/opponent handling, all final model variants, output coverage, packaging and scoring in the same order as the official window.
3. Include long text, mixed scripts, difficult IDs, varied enrollment lengths, minimal pairs and inputs from different folders/machines.
4. Simulate a worker/network interruption; verify deterministic resume and no stale cache contamination.
5. Measure total wall time, peak disk/VRAM, archive sizes and upload time. Plan capacity for all issued P2 items and both system/baseline versions.
6. Run the documented setup on a clean environment or second server. Resolve dependency/model-path failures before freeze.

**Artifacts:** rehearsal inputs/outputs, coverage report, resource estimate, setup fixes. **Done when:** an independent member completes the workflow using the README and finds no missing required output.

### INT-04 — Freeze every dependency that can change the result

**Owner:** OPS · **Reviewer:** LEAD/all owners · **Dependencies:** G5, INT-03 · **Due:** G7 then F · **Effort:** M

1. Finalize the source commit and environment locks. Record all local patches, vendor revisions, model/tokenizer/processor/config files and hashes.
2. Finalize both complete P1 manifests, sorted with stable IDs and audio hashes, and prove that the improved manifest equals the P1 data actually trained on.
3. Hash all baseline/system checkpoints, including `VOICE_PRE_P3`, trained adapters, VC components and evaluator heads. Preserve accessible weight download locations matching those hashes.
4. Freeze prompts, original Sarvam chat template, generation commands, seed derivation, batch/data order, precision, language routing, enrollment preprocessing/adaptation and any streaming/repair policy.
5. Freeze sampling/bootstrap/scoring code and runtime error handling. Do not leave an interactive threshold or manual transcript edit in a production path.
6. Generate `freeze.txt`, have another member compare it against the runnable release and submit by F.

**Artifacts:** frozen release, `freeze.txt`, weight inventory and download verification. **Done when:** all output-affecting dependencies are named and a rerun cannot silently fetch a moving `main` revision. [PS pp. 19, 26]

### INT-05 — Run the final inputs and lock outputs

**Owner:** OPS with each part owner on call · **Reviewer:** EVAL · **Dependencies:** INT-04 and official I · **Due:** G8–G9, no later than O · **Effort:** measured evaluation-window workload

1. Save the official input package and seed with hashes. Validate manifests without accessing unavailable answers.
2. Execute the exact Appendix A selections and capture the resulting ID lists. Follow the supplied pooled-input protocol and own-contribution exclusions.
3. Export the 200+200 P1 sampled pairs from frozen manifests, preserving transcript/audio identity. Generate required Maithili voice outputs and voice-gain controls.
4. Generate P2 outputs for every issued eligible speaker/sentence item, including public baseline outputs. Produce P3 learned/fixed outputs on the seeded replies/speaker.
5. Run P4 public/final evaluators on every required input and return all criterion/minimal-pair fields.
6. Generate one output per input under the frozen configuration. Do not edit audio, repair text by hand or choose the best among multiple generations after seeing final items.
7. Check complete coverage, finite/readable audio and hashes. If a failure occurs, use only a frozen faithful recovery procedure; escalate an unavoidable rule-changing repair to organisers rather than silently patching the frozen system.
8. Package `outputs.zip`, hash the exact bytes, upload it with `outputs_hash.txt`, and verify receipt before the deadline. Keep the same ZIP for end-term.

**Artifacts:** complete output archive, hash, selection/coverage audit and receipt. **Done when:** every required system/input output is present and locked. Any missing system output can zero every measure in that part. [PS pp. 19, 23, 26–27]

### INT-06 — Score locked outputs after answer release

**Owner:** EVAL · **Reviewer:** independent scorer · **Dependencies:** INT-05 and official A · **Due:** before E−1d · **Effort:** M plus scoring

1. Verify the locked ZIP hash before and after extraction. Retain answers separately from inference inputs.
2. Compute all prescribed automatic metrics with frozen code, using real reference recordings and official P4 labels/metadata.
3. Apply exact eligibility, normalization, averaging and bootstrap rules. Save raw per-item values and every exclusion reason.
4. Incorporate organisers' listening results without replacing them with our internal listener estimates.
5. Independently recompute headline results from saved per-item evidence; verify agreement and investigate discrepancies.
6. Preserve a rapid verification path for judges: the PS allows a 24-hour explanation if flagged, and automatic reruns within 2% relative are treated as matching. [PS p. 20]

**Artifacts:** final metrics, intervals, coverage, score receipts and `evaluation.zip` contents. **Done when:** every reported number is reproducible from locked outputs and released answers.

### INT-07 — Finish research reporting, demo and submission

**Owner:** LEAD · **Reviewer:** all owners · **Dependencies:** INT-06, research reports · **Due:** G10 then E · **Effort:** L

1. Write `report.pdf`: at most 8 double-column conference-format pages excluding references, plus at most 4 appendix pages. Put lead contribution, every part's main results and essential controls in the main report.
2. Include model/data lineage, controlled ablations, errors by category, confidence intervals, compute/frontier analysis and honest limitations. Cite public methods rather than presenting them as our invention.
3. Assemble `code.zip` from the frozen commit, including README setup, one reproduction command per part, dependencies, prompts, seeds, batch/data order, selection/scoring code and both complete unchanged P1 manifests. Link weights matching frozen hashes.
4. Include the exact locked `outputs.zip`, `evaluation.zip` and `data_manifest.csv` listing every source/licence/hours used. Use only authorised redistribution.
5. Create `demo.mp4` ≤4 minutes with a consenting speaker: Maithili speech and a mixed-language reply next to the appropriate baseline, plus one remaining failure. Verify demo permission and avoid publicly releasing event-only cloned voices.
6. Write `summary.md` ≤1 page in plain language: problem, built system, result, one concrete example. A non-specialist should be able to explain the contribution afterward.
7. Check anonymity, PDF metadata, filenames, page limits and archive links. Team ID belongs in submissions; institute-identifying team details do not. Public citations to model authors remain legitimate attribution.
8. Submit only the listed required files. Internal specs/task boards and extra top-level attachments are not accepted deliverables. [PS pp. 21, 26–27]

**Artifacts:** final submission set. **Done when:** an independent checklist review finds no missing file, broken weight link, mismatched hash or unsupported headline claim.

### INT-08 — Rehearse presentation and close out data obligations

**Owner:** LEAD + LANG/OPS · **Reviewer:** whole team · **Dependencies:** INT-07 · **Due:** G11 and D · **Effort:** M

1. Rehearse the assigned presentation duration once organisers specify it; do not assume the 4-minute demo limit is the talk duration.
2. Prepare concise answers on why the method is learned, how P1 control is matched, how Tamil errors were diagnosed, how minimal pairs were scored and what extra compute changed.
3. Keep local demo backups and a clear failure example. Explain limitations without substituting promises for measured results.
4. Retain reproducibility evidence as permitted; execute required deletion of event-only recordings, clones and embeddings by the organiser date across devices/backups.
5. Publish any public repository only after results and subject to licences, consent and event rules.

**Artifacts:** presentation, rehearsal feedback, deletion/compliance record. **Done when:** the team can defend the research and fulfils the recorded-data obligations.

### 13.1 Submission file checklist

| Stage | Files accepted/required by the PS for Track 1 | Internal audit |
|---|---|---|
| Mid-term | `report.pdf`, `results.csv`, `test_set.zip` | Page limit, four contributions, every baseline/current result |
| Freeze | `freeze.txt` | Code, checkpoints, commands/seeds, two complete manifest hashes |
| Outputs lock | `outputs.zip`, `outputs_hash.txt` | Complete output coverage, exact archive hash |
| End-term | `report.pdf`, `code.zip`, same `outputs.zip`, `evaluation.zip`, `data_manifest.csv`, `demo.mp4`, `summary.md` | 8-page main + references + ≤4-page appendix; demo ≤4 min; summary ≤1 page |

Follow later explicit organiser submission instructions if they refine packaging. Keep supplementary evidence **inside** the appropriate permitted archive/report appendix, not as unrequested top-level files.

<a id="s14"></a>
## 14. Research decisions, failures and change control

### 14.1 Experiment specification before spending compute

Create one experiment card for every meaningful training or algorithm change:

```text
experiment_id:
research_question:
hypothesis_and_mechanism:
PS_measure_affected:
baseline_and_control:
single_factor_changed:
shared_model_data_seed_budget_conditions:
training_and_development_data_hashes:
held_out_generalization_axis:
primary_metric_and_direction:
secondary_metrics_and_failure_counts:
predeclared_quality_margin:
sample_size_and_reason:
compute_budget_and_stop_condition:
owner_reviewer_deadline:
result_artifacts:
confidence_intervals:
decision_promote_reject_or_revise:
what_remains_unknown:
```

A result is promotion-ready only when it improves the intended measure or teaches a defensible insight, does not hide a critical regression, and survives the correct comparison. A single winning generation is a demonstration example, not a measured result. Register the actual quality margin with native reviewers and LEAD before inspecting the decisive comparison; this document does not invent a universal acceptable error percentage.

### 14.2 Highest-value experiments for this architecture

| Experiment | Main question | Minimum controlled evidence | Stretch if compute permits |
|---|---|---|---|
| P1 denoising | Does DeepFilterNet improve usable Maithili speech/transcription without erasing words? | Paired original/denoised comparison on the same 100 calibration clips; native word/speaker checks and fixed-ASR CER/WER; rate-only control where relevant | Independent frozen-policy audit and matched downstream voice effect |
| P1 selection | Does language-aware confidence filtering improve usable training data? | Locked policy vs simpler filter; precision plus coverage | Speaker/district transfer and threshold frontier |
| P1 data-to-voice | Do improved transcripts help cloned Maithili speech? | Identical full voice recipe on baseline vs improved manifests | Multiple seeds and controlled data-budget curves |
| P2 source versus VC | Where are words and identity lost? | Same source before/after VC, original/adapted source with shared VC | VC content-encoder alternatives with same inputs |
| P2 language retention | Does Maithili adaptation damage H/T/E? | Shared recipe with/without legal replay | Language adapters vs fully shared decoder |
| P3 semantic learning | Does the trained mechanism reduce actual spoken entity errors? | Fixed Sarvam and plain student controls on shared voice | Hard-negative/span-loss/data-quality ablations |
| P3 generalization | Are improvements memorized templates? | Held-out domains/templates/entities | New name families, ID formats and speaker conditions |
| P3 latency | Can safe early emission reduce first-audio delay? | Full-context vs fixed-buffer vs learned-buffer at comparable quality | Larger teacher/smaller student frontier; stateful VC |
| P4 acoustic assessment | Can acoustic contrast evidence beat whole-sentence CER as a pronunciation proxy? | Same held-out clips, public proxy vs acoustic module | Unseen contrast and generator transfer |
| P4 feedback | Do evaluator-suggested fixes improve native judgments? | Independent listener audit before/after a selected fix | Held-out-generator robustness study |

The strongest lead story may be a careful negative result: for example, a smaller model lowers text latency but worsens spoken IDs after VC. The report must identify the mechanism with evidence rather than claim every added component improved everything. [PS pp. 4, 25]

### 14.3 Risks with observable triggers and assigned responses

| Risk | Trigger/evidence | Response | Owner |
|---|---|---|---|
| Denoising removes speech or changes speaker cues | Native paired review finds word/consonant/identity damage, or fixed-ASR errors worsen | Block full-pool processing; preserve raw controls, diagnose rate/delay/model settings and repeat calibration before promotion | DATA/LANG |
| Hindi replaces Maithili | Native audit finds morphology/language substitutions despite fluent ASR | Calibrate language-aware filters; adapt ASR on legal gold; preserve uncertainty | DATA/LANG |
| SSH resume mixes different recipes | Cached output input/model/code/config hashes differ from the frozen run | Refuse incompatible reuse; preserve the old run and start a versioned run under the declared recipe | DATA/OPS |
| SSH job stops or silently skips clips | Missing IDs, incomplete atomic output or source/result counts fail reconciliation | Validate durable progress, resume explicit pending/retryable IDs and report failure separately from quality rejection | OPS |
| ASR hallucinations look plausible | Words appear during silence or disagree with native labels | Add validated silence/reliability checks; retain raw output for audit | DATA |
| Precision improves but training collapses | Hours/speakers/rare-word coverage drops sharply | Test less aggressive threshold; compare voice outcome before promotion | DATA/TTS |
| Too little labelled Mai evidence | Filter/ASR choices rest on a few easy clips | Expand stratified native audit before full-scale promotion | LANG |
| P1 comparison confounded | Unequal updates/replay/VC or checkpoint selection | Rerun matched pair; label old study as exploratory | TTS/EVAL |
| Training memory failure | Long inputs fail despite short smoke success | Profile length buckets; adjust both matched recipes; add GPU/sharding if justified | TTS/OPS |
| Multilingual forgetting | H/T/E degrades after Mai tuning | Legal replay, adapters or routing experiment; verify all four languages | TTS |
| VC improves identity but corrupts words | Native/ASR source-to-converted regression | Change VC settings or adaptation; choose quality tradeoff explicitly | VOICE |
| Tamil CER cap dominates estimate | ASR fails to stop or repeats on one clip | Inspect audio/hypotheses; define complete-transcription dev protocol before freeze | EVAL |
| Sarvam baseline remains absent | No valid P3 baseline outputs by G1 | Prioritise suitable GPU/quantized open run; cut optional projects | LEAD/OPS |
| Teacher data changes facts | Native/semantic audits find value/ID changes | Reject/repair with traceable supervision; stop scaling bad data | READER |
| Reader memorizes templates | Good random-split scores, poor family-held-out results | Redesign split/curriculum; evaluate unseen entities | READER/EVAL |
| Correct reader text, wrong speech | Entity transcript is correct but listeners hear errors | Fix TTS realization/voice handling; do not credit text-only success | READER/VOICE |
| Streaming speaks too soon | Incorrect irreversible amounts/IDs at chunk boundaries | More context, trained readiness, or full-reply fallback before freeze | READER |
| P4 learns generator signatures | Random-split gain vanishes on held-out generator | Grouped splits, acoustic criteria and simpler model | EVAL |
| P4 minimal-pair defaults to target | High target frequency independent of actual audio | Contrast-balanced data and heard-word validation | EVAL/LANG |
| Contributed P4 set fails coverage | Fewer than required usable clips/words/pairs after labels | Repair per mid-term feedback; add genuine diversity and eligible pairs | EVAL |
| Speaker recruitment delays | No consented multilingual speakers by planned recording date | Recruit backups early; preserve requirements rather than substitute public speakers | LANG/LEAD |
| Deadline window too short | Measured total generation/upload exceeds I→O | Reduce unfrozen system complexity; reserve machines; rehearse exact variants | OPS |
| Missing final outputs | Coverage ledger has gaps | Treat as release blocker; use faithful frozen recovery, not silent exclusion | All owners |
| Storage/evidence lost | Remote outage or unverified copies | Hash-verified backups of metadata and trained weights; preserve original evidence | OPS |

### 14.4 Change protocol

1. Record the proposed change, reason, evidence, affected tasks and hypothesis.
2. Classify it as implementation repair, experimental variant, selected architecture change or baseline replacement.
3. Identify what becomes stale: data recipe, checkpoint, baseline control, scoring protocol, latency comparison or contribution format.
4. Version new artifacts; preserve old baseline results and provenance. Never reuse a frozen name for changed data/weights.
5. Rerun the affected controls. A new P1 training recipe requires its matched baseline; a new voice backend requires a fresh decisive P3 comparison.
6. Follow actual PS confirmation rules for lead/language/baseline changes. Do not seek permission for every ordinary batch-size experiment, but do not silently replace a binding approved baseline.
7. After freeze, preserve frozen behavior and consult organisers if an unavoidable change would alter it. Later research is separate from official outputs.

### 14.5 Scope that can be reduced when time is tight

| Preserve | Reduce before sacrificing required work |
|---|---|
| All four working parts and required baselines | Number of model families screened |
| Correct P1 matched control | Extra TTS scales/seeds beyond the decisive study |
| Team-trained P3 contribution and its control | Streaming, phoneme control, word repair and expressive style |
| Complete P4 output fields | Complex evaluator ensembles with no held-out gain |
| All contributed sets and consent | Decorative demos and unscored UI work |
| Freeze/rehearsal/coverage checks | Speculative training immediately before freeze |
| Honest metrics and evidence | Claims stronger than available labels or sample sizes |

No priority choice permits changing official test counts, fabricating scores or hiding missing outputs. A simpler functioning method with a controlled study is preferable to several unfinished research branches.

<a id="s15"></a>
## 15. Immediate work allocation and task completion checklist

### 15.1 First 72 hours after adopting this plan

| Owner role | Start now | Tangible handoff by the end of the block |
|---|---|---|
| LEAD | FND-01; assign owners and actual M/F dates; define one main P3 hypothesis | Dated board and scope; required/optional priorities |
| OPS | FND-02/03/04; recover originals; profile available GPUs; reserve Sarvam-capable machine | Verified evidence inventory, environment smoke results and capacity plan |
| DATA | P1-01/02/03 and early P1-05 denoising | Complete pool inventory, one SSH job manifest, 100-clip paired denoising/ASR gate, pinned recipe/resume check and gold audit plan |
| TTS | Inspect P1 receipts; P1-08 pilot preparation; assist P2-03 | Current training facts, viable matched-recipe candidates and forgetting test |
| VOICE | P2-01/02/04 on existing outputs | Tamil/Hindi stage diagnosis and reusable voice API |
| READER | P3-01/02; begin P3-03 pilot | Exact Sarvam run, first listening cases and legal training-data design |
| EVAL | P4-01, FND-05, measurement fixtures | Complete evaluator contract and split/metric definitions |
| LANG | TEST-01; P1 native labels; TEST-02/03/04 authoring | Recruited speakers, consent plan and reviewed draft contributions |

This is a parallel work allocation for human team members; it does not assume eight distinct people or eight GPUs. When one person holds multiple roles, schedule serial work and surface the resulting critical path.

### 15.2 Master task index

| Workstream | Task IDs | Main gate |
|---|---|---|
| Foundation | FND-01–FND-05 | G0 |
| P1 source/transcription | P1-01–P1-04 | G1 through G4 |
| P1 selection/training/evaluation | P1-05–P1-10 | G4–G5 |
| P2 voice system | P2-01–P2-06 | G1–G5 |
| P3 learned reading | P3-01–P3-11 | G1–G6 |
| P4 evaluator | P4-01–P4-08 | G1–G6 |
| Official contributed sets | TEST-01–TEST-06 | G2–G3 |
| Integration and submission | INT-01–INT-08 | G1 through P/D |

### 15.3 Weekly review: decisions, not activity counts

At each review, every owner brings:

1. The exact artifact/run that changed since the previous review.
2. The new measurement, uncertainty and failure breakdown.
3. The control proving what caused the change, or a statement that the result is exploratory.
4. GPU-hours consumed, planned next cost and measured ETA.
5. The next dependent owner and whether the handoff contract is met.
6. One promotion/rejection/clarification decision with its effect on the deadline.

Do not use “ran training,” “read papers” or “transcribed many clips” as completion statements. Translate them into results: a verified trained checkpoint, a specific design decision, or a coverage-reconciled SSH transcription run with measured transcription quality.

### 15.4 Project completion checklist

- [ ] Actual official dates and named task owners recorded.
- [ ] Original Week-1 evidence and trained-weight receipts recovered or limitations preserved honestly.
- [ ] P1 source and single SSH job manifest pinned; per-ID coverage reconciles exactly; ASR decisions and compatible resume reproducible.
- [ ] Native gold labels/orthography and independent audit exist.
- [ ] DeepFilterNet passes the 100-calibration paired gate; 100 audit clips stay sealed during tuning; original/derived hashes and denoising/ASR recipes are frozen.
- [ ] Improved P1 corpus matches actual training data; baseline retains prescribed cleaning only.
- [ ] Final P1 baseline/improved voice recipes are matched beyond just TTS.
- [ ] P2 supports H/T/Indian English/Maithili for unseen enrollments.
- [ ] P2 public baseline and per-part controlled comparisons run.
- [ ] Exact Sarvam baseline produces scored development outputs.
- [ ] P3 contains team-trained weights and a decisive controlled comparison.
- [ ] Facts/names and all three mixed-language questions are evaluated on actual audio.
- [ ] Any efficiency claim covers the complete system under comparable conditions.
- [ ] P4 returns three criterion scores and required heard-word decisions.
- [ ] P4 correlation, word and pairwise-ranking evaluation are implemented and tested.
- [ ] All four contributed sets meet official counts and formats.
- [ ] Consent, input/answer separation, own-contribution exclusion and data licences are checked.
- [ ] Per-item evidence, confidence intervals, errors and compute/frontier records support every headline.
- [ ] Clean-environment rehearsal and final-window capacity test pass.
- [ ] Code, model, prompt, command, seed and manifest hashes are frozen.
- [ ] Every required final input has system and baseline outputs; ZIP locked before answers.
- [ ] Final metrics recompute from locked outputs; reports and demo satisfy limits.
- [ ] Submission contains only accepted files; summary is understandable to non-specialists.
- [ ] Presentation rehearsed and consent deletion/publication obligations scheduled.

<a id="s16"></a>
## 16. Sources and targeted reading

### 16.1 Primary rules and existing implementation

- [Clarified PS](InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf): pp. 1–6 choices/P1; pp. 7–8 P2; pp. 9–10 P3; pp. 11–12 P4; pp. 19–21 evaluation/baselines/rules; pp. 22–25 scoring; pp. 26–27 deliverables; pp. 28–33 Appendices A–E.
- [Track 1 Q&A](Rime%20Lab%20Doubt%20Session_%20Track%201%20Q%26A.pdf): supporting clarifications; use the newer PS where they differ.
- [Submitted baseline](../../baselines/week1/submission/Baselines.md): architecture, actual first scores and checkpoint pins used as this document's starting point.
- [Baseline collection CLI](../../baselines/week1/reproduction/notebooks/rime_cli.py), [training CLI](../../baselines/week1/reproduction/notebooks/rime_training_cli.py), [training wrapper](../../baselines/week1/reproduction/notebooks/train_12gb.py), [synthesis](../../baselines/week1/reproduction/notebooks/synthesize_dev.py): reusable starting code, not proof that future recipes work.
- [Part 2 guide](../../baselines/week1/reproduction/notebooks/PART2_WEEK1_FIRST_SCORES.md), [Part 4 first-score implementation](../../baselines/week1/reproduction/notebooks/part4_first_scores.py), [Whisper scoring](../../baselines/week1/reproduction/notebooks/score_whisper_dev.py): existing development scaffolding. Complete the missing final contracts rather than assuming Week-1 scripts cover them.

### 16.2 Model and research reading assignments

External primary sources were checked while drafting on 28 October 2026. Live repository pages can change; archive the chosen revision before experiments. A paper supports an idea, not a claim that our implementation already achieves its results.

| Read | Owner | Concrete output of reading |
|---|---|---|
| [IndicConformer model card](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) | DATA | Exact ASR language/decoder interface, checkpoint/code pin and feature-access decision |
| [Indic Parler pretrained model card](https://huggingface.co/ai4bharat/indic-parler-tts-pretrained) | TTS | Tokenizer/conditioning/audio recipe and supported-language audit |
| [Parler training guide](https://github.com/huggingface/parler-tts/blob/main/training/README.md) | TTS/OPS | Compatible training, codec-cache and distributed-run plan tested against our pinned code |
| [Pinned Seed-VC README](https://github.com/Plachtaa/seed-vc/blob/51383efd921027683c89e5348211d93ff12ac2a8/README.md) | VOICE | Fine-tuning feasibility and measured identity/content/latency tradeoff |
| [Pinned Sarvam-m model card](https://huggingface.co/sarvamai/sarvam-m/blob/01534a53c46f2788e392dbb3d994e0fa8f04d3fd/README.md) | READER | Exact open-model runtime and thinking-disabled baseline implementation |
| [Qwen3-1.7B card](https://huggingface.co/Qwen/Qwen3-1.7B) | READER | Candidate template/tokenization audit and small supervised pilot |
| [QLoRA](https://arxiv.org/abs/2305.14314) | READER/OPS | Decide whether adapter/quantized training is appropriate; benchmark actual memory/quality |
| [Dakshina](https://github.com/google-research-datasets/dakshina) | READER/LANG | Licence/coverage/split audit for Roman/native-script supervision |
| [IndicXlit/Aksharantar](https://github.com/AI4Bharat/IndicXlit) | READER/LANG | Useful transliteration supervision and known context limitations |
| [STACL](https://aclanthology.org/P19-1289/) | READER | A fixed-lookahead comparison design; distinguish translation anticipation from safe spoken commitments |
| [UTMOS paper](https://arxiv.org/abs/2204.02152) | EVAL | Understand naturalness prediction, domain mismatch and an appropriate ablation |
| [SpeechMOS implementation](https://github.com/tarepan/SpeechMOS) | EVAL | Preserve the actual public predictor implementation and weight identity |
| [WavLM speaker-verification card](https://huggingface.co/microsoft/wavlm-base-plus-sv) | EVAL/VOICE | Correct 16 kHz embedding/cosine implementation and its limits |
| [PyTorch FSDP guide](https://docs.pytorch.org/tutorials/intermediate/FSDP1_tutorial.html) | OPS | Decide when model-state sharding is necessary and validate checkpoint/export compatibility |

For each research reading, submit a one-page note: relevant mechanism, closest existing method to our proposal, what we would change, experiment proving the difference, and one reason the idea might fail. Do not assign an unbounded literature survey with no design decision.

### 16.3 Exact Part 3 baseline prompt to preserve

The following is the Appendix C prompt text, with PDF line wrapping removed. Before freezing, compare the implementation file against the source PDF and save its hash. Replace only `{reply}`; all chat-template/decoding requirements are in P3-02. [PS p. 31]

```text
Rewrite the agent reply below so that a text-to-speech system can read it aloud correctly.

Rules:
1. Keep the meaning and the word order. Don't add, remove or translate anything.
2. Write Hindi words in Devanagari and Tamil words in Tamil script. English words may stay in Latin letters or be written as they sound in the reply's Indian script. A word may keep an English stem with a Tamil suffix, as in meeting-ல.
3. Write every amount, date, time and other number as the words a fluent bilingual speaker would say on a phone call, using Indian conventions such as lakh and crore.
4. Read IDs character by character: letters as English letter names, digits as number words, "@" as "at the rate" and "." as "dot".
5. Keep names as they are said, written in the script of the language they come from.
6. Output only the rewritten reply.

Reply:
{reply}
```

### 16.4 Version log

| Version | Date | Change |
|---|---|---|
| 1.1.1 | 1 November 2026 | P1-02 unknown-speaker metadata correction with a separate versioned selector, prior-exposure protection and union training exclusions; extraction identity, architecture and frozen baselines unchanged |
| 1.1.0 | 29 October 2026 | User-directed DeepFilterNet-first improved-data architecture with a 100-clip paired calibration gate and sealed 100-clip audit; updated diagrams, provenance interfaces, task ordering, processing failures and Hindi/unknown-language policy. Denoising implementation/pins remain pending; prescribed baseline and original audio unchanged |
| 1.0.2 | 29 October 2026 | User-directed switch from four transcription jobs to one resumable job on the existing SSH system; updated interfaces, P1-01/03/04, compute estimates, risks and handoff/checklist. Added the single-system execution contract. Data rules, models, task IDs, evaluation and matched baseline controls unchanged |
| 1.0.1 | 29 October 2026 | Repository references updated after restructuring; task definitions, research choices and submitted baseline retained |
| 1.0 | 28 October 2026 | Full architecture-specific execution plan based on submitted baseline, clarified PS, supplied organiser clarifications, current code and primary model documentation. Includes four-way transcription, scalable compute, assignable tasks and final delivery gates |

**Next revision should be driven by:** actual milestone dates, named owners, recovered original evidence, ASR pilot quality/throughput, the Sarvam baseline result and the selected final voice/reader recipes. Update the affected tasks and controls together.





