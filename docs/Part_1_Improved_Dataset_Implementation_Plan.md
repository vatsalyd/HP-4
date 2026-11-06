# Part 1: improved Maithili dataset implementation plan

**Team:** IIT_9984 · **Track:** 1 · **Lead research:** Part 3

**Plan version:** 1.4 · **Date:** 6 November 2026

**Execution:** one resumable denoise → segment → transcribe → rescore → parse → select job on the existing SSH system.

**Scope:** P1-01 through P1-07 in detail, with the P1-08 through P1-10 training/voice checks needed to establish that the dataset helped.

This is the detailed implementation sequence for the current architecture. It is subordinate to the [full execution spec](references/Track_1_Full_Execution_and_Team_Task_Spec.md#s7). Future filenames below describe planned work; their presence in this document does not mean those components exist. Implement and verify one task at a time.

**User-directed architecture update, 6 November 2026 (v1.4):** the Part 1 selection pipeline is now **resample to 48 kHz → DeepFilterNet → resample to 16 kHz → pyannote voice-activity detection → IndicConformer encoder with RNNT decoder → KenLM rescoring → deterministic parsing → language-aware selection**. Deterministic parsing is now explicit text cleanup only: strip Vaani annotation tags (`[UNK]`, `[NOISE]`, `[MUSIC]`, `[LAUGHTER]`, `[SILENCE]` and similar noise/unknown-audio markers), strip inline brackets/parentheses used as annotation, normalize Unicode (NFC) and whitespace, canonicalize punctuation and digits per the orthography guide. The Hindi/unknown-language rejection that v1.3 folded into parsing moves into the language-aware selection stage, which also hosts the keep/drop/repair policy. VAD now runs on 16 kHz clean audio downstream of DeepFilterNet (its native target), eliminating the earlier correctness risk of VAD on raw noisy source audio. All prior controls carry over unchanged: original audio is preserved; the baseline branch bypasses denoising and VAD and retains original audio; the **100-calibration-clip paired check** still gates full-pool denoising, now covering the full DFN → VAD → ASR → LM → parsing → selection chain plus a resampling-only bypass control; the **100 audit clips stay sealed** during tuning; a DeepFilterNet, VAD, ASR, LM or parsing failure cannot silently fall back to original audio; dev-reservation exclusions propagate through parent `source_id` and `audio_sha256` ancestry so neither DeepFilterNet derivatives nor their VAD children can enter training when the parent is reserved.

**User-directed update, 29 October 2026 (v1.2, retained):** preserve original audio first, then apply DeepFilterNet before IndicConformer transcription and calibrated Hindi/unknown-language rejection. Full-pool denoising is blocked until the paired **100-calibration-clip check** passes. The other **100 audit clips stay sealed** during calibration. See the [main denoising gate](references/Track_1_Full_Execution_and_Team_Task_Spec.md#p1-denoising-gate).

### Open architecture questions (v1.4 — pending user direction)

The user-supplied v1.4 pipeline is authoritative but leaves these points to decide before code lands; downstream text treats them as TBD, not as silently chosen defaults:

1. **DeepFilterNet variant.** The 16 kHz → 48 kHz → DFN → 16 kHz round-trip runs the 48 kHz model on upsampled telephony-band audio. A/B against DFN's native 16 kHz variant on the same gate; include a resampling-only bypass control so resampling effects are not credited to denoising.
2. **ASR architecture naming and CTC retention.** "Conformer / RNNT" is the Conformer-RNNT architecture of `ai4bharat/indic-conformer-600m-multilingual` (RNNT decoder on the Conformer encoder), not two separate stages. Decide whether to keep the CTC head for agreement signals or for easier KenLM rescoring (CTC + KenLM beam is simpler than RNNT + shallow-fusion KenLM).
3. **KenLM integration.** Pin a Maithili + code-mix source corpus, n-gram order, tokenization (Devanagari + Latin), fusion method (RNNT shallow-fusion with ILM estimation, or decode via the CTC head with KenLM rescoring), and LM weight. Report WER with vs. without LM on the gate.
4. **Deterministic parsing tag inventory.** v1.4 fixes the parser's *purpose* (strip tags/brackets/noise markers, normalize whitespace and Unicode); the exact closed set of Vaani annotation tokens to strip is still to be enumerated from the source inventory and locked by test fixture before this stage is merged.
5. **Language-aware selection.** This stage now carries the Hindi/unknown-language rejection, calibrated against the 100-clip native labels, and the keep/drop/repair policy. The specific evidence sources (character-script ratios, decoder disagreement, acoustic language-ID, native-calibration thresholds) and their fusion are still to be pinned.

**Resolved in v1.4 (no longer open):** VAD placement — VAD now runs after DFN on clean 16 kHz audio (pyannote's native target). Hindi/unknown-language rejection — moved out of parsing into language-aware selection.

Whisper remains the prescribed diagnostic CER scorer; the new pipeline's ASR is our *selection* ASR, not the scorer. See [the single-system contract](references/Track_1_Full_Execution_and_Team_Task_Spec.md#p1-single-system).

## Sources and labels

| Source | Authority in this plan |
|---|---|
| [Clarified PS, pp. 4–6](references/InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf#page=4) | Permitted pool, data restriction, baseline procedure, manifests, precision and voice evaluation |
| [Full execution spec, Sections 6–7](references/Track_1_Full_Execution_and_Team_Task_Spec.md#s6) | Foundation contracts, P1-01 through P1-10, controls and acceptance gates |
| [Single-system execution contract](references/Track_1_Full_Execution_and_Team_Task_Spec.md#p1-single-system) | User-directed single-SSH implementation decision |
| [Discord DC-03–05](references/discord_clarifications.md#dc-03) | Development-data restrictions, specified measures, no organiser-set development size |
| [Track 1 Q&A, Part 1](references/Rime%20Lab%20Doubt%20Session_%20Track%201%20Q%26A.pdf) | Accepted orthography, native scripts and English in Latin script |
| [Structure and integration](Structure_and_Integration.md) | Active code, configuration, data, run and test locations |
| [Recovered baseline evidence](Recovered_Baseline_Evidence_Status.md) | Verified historical baseline identity and measured first results |

**Required** means an official rule. **Implementation choice** means our chosen way to meet it. **Experiment** means an unproven option requiring evidence. The initial 200-clip development size, its split and sampling allocation are implementation choices, not PS quotas.

## 1. Target and present state

The target is a reproducible automatic procedure that selects clean Maithili speech and supplies text matching its spoken words. The final selected population must be usable by Indic Parler TTS and must be exactly the Part 1 data actually used for the final system's training. A native reviewer will not hand-correct every production item.

The data path is:

```mermaid
flowchart TD
    V[Permitted Vaani Maithili pool<br/>146 shards @ 16 kHz] --> SRC[Original source inventory<br/>source_id, source_sha256]

    SRC -->|baseline branch<br/>original audio, no DFN/VAD| BM[Prescribed baseline manifest<br/>frozen Week-1, 10,031 pairs]

    SRC -->|improved branch| DEV[200-clip dev pack<br/>100 calibration + 100 sealed audit]
    DEV --> GOLD[Native gold transcripts<br/>+ accepted orthography]

    GOLD --> GATE{100-clip paired calibration gate<br/>original vs DFN+VAD+ASR+LM+parsing vs resample-only bypass<br/>paired CER/WER + native word/speaker checks}
    GATE -->|fail / inconclusive| STOP[STOP full-pool run<br/>revise or request direction]
    GATE -->|pass| FREEZE[Freeze recipe:<br/>DFN + VAD + ASR + LM + parser hashes]

    SRC --> UP[Resample 16 kHz → 48 kHz<br/>pinned resampler + length check]
    FREEZE --> UP

    UP --> DFN[DeepFilterNet denoising<br/>produces source_sha256_dn]
    DFN -->|NaN / clipped / length drift| FAIL1[stage_status=dfn_invalid]
    DFN --> DN[Resample 48 kHz → 16 kHz<br/>clean audio at pyannote's native rate]

    DN --> VAD[pyannote voice-activity detection<br/>clean audio → segments<br/>segment_id = source_id#seg_n]
    VAD -->|empty speech| FAIL2[stage_status=vad_empty]

    VAD --> ASR[IndicConformer encoder<br/>+ RNNT decoder per segment<br/>ai4bharat/indic-conformer-600m-multilingual]
    ASR -->|empty hypothesis| FAIL3[stage_status=asr_empty]
    ASR --> LM[KenLM rescoring<br/>Devanagari + Latin code-mix corpus<br/>pinned n-gram + fusion method]

    LM --> DP[Deterministic parsing: text cleanup only]
    DP --> DP1[strip annotation tags<br/>UNK, NOISE, MUSIC, LAUGHTER, SILENCE, …]
    DP --> DP2[strip inline brackets / parentheses<br/>used as Vaani annotations]
    DP --> DP3[normalize whitespace<br/>collapse runs, trim edges]
    DP --> DP4[normalize Unicode NFC<br/>canonicalize punctuation and digits]

    DP1 --> SEL[Language-aware selection]
    DP2 --> SEL
    DP3 --> SEL
    DP4 --> SEL

    SEL --> SEL1{language_id_and_rejection<br/>Hindi / unknown ?}
    SEL1 -->|reject| REJ[rejection_reason=language_hindi<br/>or language_unknown]
    SEL1 -->|keep| SEL2[Automatic keep/drop/repair policy<br/>calibrated on dev]

    SEL2 --> MAN[Improved candidate manifest<br/>pipeline_manifest.csv<br/>+ provenance + exclusions]
    FAIL1 --> LEDGER[Per-stage failure ledger<br/>distinct from policy rejection]
    FAIL2 --> LEDGER
    FAIL3 --> LEDGER
    REJ --> LEDGER

    MAN --> AUDIT[100-clip sealed audit<br/>+ independent output-precision audit]
    AUDIT --> P1TTS[Matched Indic Parler TTS<br/>improved vs baseline branches]
    BM --> P1TTS
    P1TTS --> VCVC[Shared Seed-VC voice conversion]
    VCVC --> COMP[P1 voice-gain comparison]

    classDef baseline fill:#e8f0ff,stroke:#4472c4
    classDef fail fill:#ffe8e8,stroke:#c0504d
    classDef gate fill:#fff4d9,stroke:#bf9000
    class BM,P1TTS baseline
    class FAIL1,FAIL2,FAIL3,REJ,STOP,LEDGER fail
    class GATE,SEL1 gate
```

| Item | Current evidence/status |
|---|---|
| Original source pool | Previous baseline run scanned 259,081 rows in 146 shards; current SSH availability still needs preflight |
| Prescribed baseline | 10,031 unique pairs, 18.437197 hours, 927 speakers; immutable |
| Baseline precision | 29/50 = 0.58 from one native reviewer; preliminary historical estimate |
| Source preparation code | Implemented locally: offline preflight, original-byte extraction, progress/resume, development selection and review-pack export |
| Development selection correction | Separate `reselect_dev.py` handles `NA` and explicit unknown-ID placeholders without editing extraction identity; local checks do not establish a completed v2 SSH selection |
| Software validation | Local WAV/Parquet fixtures and subprocess handoff tested; this is not a completed run on the actual SSH pool |
| New native development labels | Not established by the preparation code; reviewers must supply them |
| DeepFilterNet stage and 100-clip paired gate | Planned; variant (16 kHz vs 48 kHz-upsample), eligible checkpoint/code/weight hashes, implementation and results remain pending |
| Resamplers at 48 kHz and 16 kHz boundaries | Planned; resampler library/quality and length-preservation checks pending |
| pyannote VAD stage (runs on clean 16 kHz audio after DFN, v1.4) | Planned; pyannote-audio version, model revision, segment-ID contract and minimum-segment-length policy pending |
| IndicConformer-RNNT + KenLM | Planned (v1.3); RNNT decoder, KenLM corpus/n-gram/fusion and model/env pins all pending |
| Deterministic parsing (text cleanup only, v1.4) | Planned; closed set of Vaani annotation tags to strip, bracket/punctuation rules and Unicode-normalization policy pending test fixtures |
| Language-aware selection (v1.4; carries Hindi/unknown rejection + keep/drop/repair) | Planned; evidence sources (script ratios, decoder disagreement, acoustic LID, native thresholds) and fusion pending |
| New ASR environment/weights/runner | Not implemented or pinned by source preparation |
| Automatic quality/language policy | Not implemented |
| Improved training manifest | Not built |
| Improved-data voice gain | Not measured |

**Do not substitute a new number for the submitted baseline results.** Future audits and matched control runs receive new active run IDs.

## 2. Boundaries that every phase preserves

1. **Required:** Maithili speech comes only from the pinned Vaani pool. Do not add external recordings, API-generated speech or new synthetic Maithili speech to training. Public pre-PS checkpoints may already include Maithili; that does not permit adding restricted speech during our training. Other-language speech and external text remain allowed. [Clarified PS, pp. 4–5](references/InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf#page=4)
2. **Required:** preserve the prescribed baseline population and cleaning procedure. Its seven cleaning steps are not a restriction on what the improved pipeline may recover from the permitted pool; they define the baseline only.
3. **Required:** native words use Devanagari; English words use Latin script. Follow accepted orthography without translating Maithili morphology into Hindi.
4. **Required:** the official 100 authored Part 1 sentences never enter training or tuning. The 200 development clips are a separate resource.
5. **Implementation choice:** all original audio is extracted before selection. Keep original files unchanged. Technical failures and later policy rejections are separate records.
6. **Implementation choice:** reserve all 200 development audio hashes, identical copies and their derived descendants from ASR fitting and the improved TTS training population. Calibration labels may calibrate the selection policy. ASR fitting, if later necessary, needs a separate legal training subset. **Prescribed baseline control exception:** the complete baseline population must remain unchanged, including any development overlap. Do not apply this new exclusion to the mandated baseline control; report the overlap and use separate unseen material for voice generalization claims.
7. **Required:** final baseline/improved voice branches differ only in Part 1 training data; match the remaining full recipe, including later training and voice conversion. [Clarified PS, p. 6](references/InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf#page=6)
8. **Repository rule:** existing `baselines/` files are read-only. New data, code, reports, models and controls live in the active workspace.
9. **Implementation choice (v1.4):** the active-selection pipeline is 48 kHz resample → DeepFilterNet → 16 kHz resample → pyannote VAD → IndicConformer-RNNT → KenLM → deterministic parsing (text cleanup only) → language-aware selection (Hindi/unknown rejection + keep/drop/repair). A failed or inconclusive 100-clip gate blocks full processing. Preserve original audio and compare against it; the baseline branch always bypasses DFN and VAD. Denoising, VAD, ASR, LM, parsing or selection failures cannot silently fall back to original audio or to an un-denoised transcript. Model transforms on audit audio may run under the frozen procedure later, but audit labels/outputs are not inspected to tune DFN, VAD, ASR, LM, parsing or selection.
10. **Implementation choice (v1.4):** every derivative carries its ancestry so dev reservations cannot leak. The DFN derivative of `source_id` records parent `source_id`, parent `source_sha256`, resampler config hashes, DFN config hash and its own `source_sha256_dn`. Each VAD child records all of the above plus (`start_ms`, `end_ms`), the VAD config hash and its own `segment_sha256`. The reservation ledger excludes by parent `source_id` and parent `source_sha256` ancestry; a reserved parent's DFN derivative and the VAD children of that derivative are all excluded.

The DFN-first then VAD-then-ASR data flow and its ID/hash ancestry are shown in [Section 1's pipeline diagram](#1-target-and-present-state) and this ancestry view:

```mermaid
flowchart LR
    subgraph SRC[Source row]
      SID[source_id = vaani_mai_s42_r117<br/>source_sha256 = abcd...]
    end

    SID --> DFN1[DeepFilterNet 48k round-trip]
    DFN1 --> D0[source_sha256_dn = mnop...<br/>bound to source_id and source_sha256]

    D0 --> VSEG[pyannote VAD on clean 16 kHz]
    VSEG --> S1[segment_id = source_id#seg_0<br/>start_ms=320, end_ms=4180<br/>segment_sha256 = efgh...]
    VSEG --> S2[segment_id = source_id#seg_1<br/>start_ms=4520, end_ms=9100<br/>segment_sha256 = ijkl...]

    S1 --> H1[ASR hyp + LM + parsed text<br/>bound to segment_id + segment_sha256]
    S2 --> H2[ASR hyp + LM + parsed text<br/>bound to segment_id + segment_sha256]

    RES[Dev-reserve ledger<br/>reserves parent source_id<br/>+ parent source_sha256] -.excludes DFN derivative.-> D0
    RES -.excludes VAD children.-> S1
    RES -.excludes VAD children.-> S2

    H1 --> AGG[Aggregate to source_id<br/>for apples-to-apples precision vs baseline]
    H2 --> AGG
```

## 3. Phase A — verify and extract the entire original pool

**Task:** P1-01, supported by FND-04. **Owner:** DATA. **Reviewer:** OPS.

**Status:** local implementation exists; actual source execution on SSH remains to be verified.

**Entry:** original source listing, accessible cached shards and enough storage/inodes.

### A1. Verify the source and storage

Use `ARTPARK-IISc/Vaani`, revision `9e6ed4f94f7060e633cbc500480623ae7521522c`, prefix `audio/Maithili/`. The expected SSH cache directory is:

```text
/home/iitm150/HP-4/.cache/huggingface/hub/datasets--ARTPARK-IISc--Vaani/snapshots/9e6ed4f94f7060e633cbc500480623ae7521522c/audio/Maithili/
```

Check all 146 filenames, readable links/files, Parquet schema, metadata row totals and per-shard SHA-256. Record the local source hashes and pinned cache path. Offline checks do not constitute a new remote authenticity check.

Check both bytes and free inodes. The cache, extracted originals, SQLite state, candidate derivatives and model artifacts need separate capacity. Measure one extracted shard; do not guess the full extracted size from the compressed download size alone.

### A2. Extract without transcript or language selection

Process every source row, including empty original transcripts and restricted markers. Copy embedded bytes exactly. Preserve the original transcript separately from any later normalized or ASR-generated text.

The raw source ID is `vaani_mai_s<shard-index>_r<shard-row>`. Store source shard/row, utterance ID, supplied speaker/language/district metadata, byte hash, file path and available audio metadata. Missing metadata stays unknown.

The current PCM WAV check establishes technical readability and frame consistency. It does not establish clean speech, Maithili membership or correct words. Unsupported/corrupt bytes remain preserved and flagged. Missing embedded bytes are recorded as extraction failures. Inspect these failures before deciding how to decode or exclude them; do not call an unsupported codec bad speech.

### A3. Prove resume and full coverage

Run one shard first, inspect space/timing and then resume the same job for the full pool. Keep one active writer, atomic files and the per-ID SQLite ledger. Retry missing work; do not overwrite a conflicting existing audio hash.

Publish a complete source inventory only after all source rows reconcile. Keep `source_failures.csv` separate. `asr_job_manifest.csv` initially contains technically validated inputs with ASR status `not_processed`; its contents are not the final selected corpus.

**Existing entry point:** [prepare_part1.py](../scripts/data/prepare_part1.py).

**Existing configuration:** [source_and_dev.json](../configs/part1_data/source_and_dev.json).

**Manual commands:** [SSH preparation runbook](Part_1_Data_Preparation_SSH.md).

**Artifacts:** `source_inventory.csv`, `source_failures.csv`, `asr_job_manifest.csv`, source summary, progress database, run identity and attempt receipts.

**Tests:** missing/extra shards, row-count mismatch, byte-preserving extraction, empty/tagged transcript retention, interruption/resume, source changes, output corruption, invalid paths and writer conflicts.

**Exit gate:** all 259,081 source rows accounted for; extraction/validation exceptions disclosed; complete inventory and source identities reproducible. An unresolved extraction error is not a deliberate language/quality rejection.

## 4. Phase B — label the 200 development clips

**Task:** P1-02, FND-05. **Owner:** LANG + DATA. **Reviewer:** EVAL.

**Status:** selection/export implemented locally; native labels, label validation and adjudication tooling remain to be completed.

### B1. Freeze the selection and its intended use

The current configuration uses seed **20261029** and this diagnostic target:

| Original transcript category | Calibration | Sealed audit | Total |
|---|---:|---:|---:|
| Empty | 75 | 75 | 150 |
| Nonempty without restricted markers | 20 | 20 | 40 |
| Restricted marker | 5 | 5 | 10 |
| **Total** | **100** | **100** | **200** |

The selector separates known speaker groups and identical audio across the two subsets. It reports actual counts, missing speaker metadata, duration ranges and available geographic coverage. When a category is short, the implemented selector fills from other categories in the same split and reports the deviation; it never silently shrinks either 100-clip subset.

**Unknown-speaker correction:** the user reported that missing Vaani IDs use `NA`, which the original selector treated as one known speaker. Use the separate [reselect_dev.py](../scripts/data/reselect_dev.py) and [manual reselection guide](Part_1_Dev_Reselection_SSH.md) to create `evaluation/dev/part1_maithili_200_v2`; preserve v1 and the extraction code/config/receipts. Explicit placeholders become unknown for grouping only; preserve original metadata. Group unknown clips by audio hash, keep known speakers separate and disclose that unknown identities may overlap. Actual unknown proportions must be inspected, not assumed balanced.

The versioned `dev_reserved_part1_maithili_200_v2.csv` reserves the union of v2 and supplied earlier selections, including identical copies; future ASR/improved-TTS exporters must consume it and propagate exclusions to descendants. The complete baseline control remains the explicit exception. Default prior-use status is `unknown`: previous clips and known speakers cannot enter the new audit unless prior selections are explicitly declared unused. Record every prior selection; do not claim a previously consulted audit is sealed. Reselection alone does not create native gold or prove a denoising benefit.

This sample deliberately overrepresents some categories. Its raw pass rate is not an unbiased whole-corpus or final-output precision estimate. Noise and true language cannot be assumed from the original metadata; reviewers establish those labels.

Record overlap with the immutable baseline by audio hash. Some development audio may already have appeared in historical baseline training. Do not claim this is an unseen-TTS voice test. Current speaker separation is between calibration and audit, not a claim that these speakers never appear elsewhere in the pool.

### B2. Obtain independent native judgments

Prefer two qualified Maithili reviewers. Record actual qualifications/counts rather than assuming independence. Each reviewer listens without the original transcript or ASR guess and supplies:

- Actual spoken words, with uncertainty retained where words cannot be recovered.
- Language: Maithili, Hindi, other or uncertain; otherwise valid Maithili may include Hindi/English words.
- Audio usability, overlapping speakers and relevant noise/clipping notes.
- Reviewer identity/qualification and item-level uncertainty.

Preserve the independent sheets. Resolve disagreements in a separate adjudication sheet; never overwrite the independent evidence. Unresolvable words remain uncertain and cannot become confident gold labels for ASR accuracy.

### B3. Write the orthography guide

Give native-approved examples for spelling variants, English insertions, loanwords, names, repetitions, disfluencies, incomplete words and numbers. State how diagnostic CER/WER handles punctuation, whitespace and Unicode normalization. Save original and normalized text separately.

Do not equate Devanagari with Maithili. Do not automatically translate unfamiliar Maithili words into Hindi or transliterate every Devanagari loanword into English. Accepted word spellings must represent the spoken word.

### B4. Implement and validate the review handoff

Planned work: `src/rime/part1_data/gold_labels.py`, with a thin command in `scripts/data/`. Validate unique IDs, exact audio hashes, split membership, allowed labels, reviewer metadata and completeness. Join by `source_id`, never by CSV row position. Produce versioned gold tables and a disagreement report.

Separate calibration gold from sealed audit gold in the evaluation workspace. The tuning runner must not read sealed audit answers. Protect `selection_private.csv` from use as an independent reviewer prompt. Preserve the old `dev_reserved.csv`, but make every later training exporter consume the active versioned union ledger named and hashed in `selection.json`, including its audio-hash/ancestry exclusions.

**Tests:** shuffled rows, duplicate/missing IDs, malformed labels, changed audio, incomplete reviews, disagreement preservation, unknown speakers and duplicate/derived-audio leakage.

**Exit gate:** 200 items accounted for, actual reviewer coverage disclosed, calibration labels available, sealed audit separated, accepted orthography documented. Expand native calibration evidence if necessary; the initial 200 is not a guarantee that every future classifier can be trained reliably.

<a id="p1-plan-denoising"></a>
## 5. Phase C — validate DeepFilterNet and freeze the ASR recipe on SSH

**Task:** P1-03, FND-03. **Owner:** DATA. **Reviewers:** LANG + OPS.

**Status:** planned; no actual ASR checkpoint SHA or environment lock has been selected by the preparation code.

### C0. Add DeepFilterNet and the 100-clip calibration gate

**Tasks/order:** the early denoising subtask of P1-05 plus the provisional P1-03 pilot. Start after original-source preservation, P1-02 native calibration labels and FND-03 setup checks. Prepare the denoiser, load a provisional ASR recipe through C1/C2, run C3's paired comparison, then pass the gate before C5 freezes the full production recipe. Remaining P1-05 alignment/quality work follows the pilot; completion of the whole P1-05 task is not a prerequisite for P1-03. This avoids a circular dependency.

1. Choose a public pre-PS DeepFilterNet checkpoint and verify its code/weight licences and release evidence. Record exact variant, code revision, weight/config SHA-256, input/output sample rate and actual tested environment. No variant/SHA is assumed in this plan. Use a tested isolated environment when dependencies differ from ASR or the existing training stack. [DeepFilterNet upstream documentation](https://github.com/Rikorose/DeepFilterNet)
2. Use exactly the existing **100 calibration source IDs**, not an easy replacement sample. Preserve original speech and its gold transcript. Generate denoised copies in `data/processed/part1_denoised_<version>/` with source/parent hash, derived path/hash, denoiser identity and per-item status. The 100 denoised copies remain versions of the same 100 items, not 100 additional independent observations.
3. Pin rate conversion, channel policy, delay compensation and length handling. Check actual checkpoint requirements; do not feed 16 kHz samples under a different rate label. Include a resampling-only bypass control when conversion is needed so resampling effects can be distinguished from denoising. Verify leading/trailing words remain intact.
4. Use the same provisional IndicConformer checkpoint, decoder and settings on each original/denoised pair, against the same native gold. Do not let one condition use a better ASR recipe. CTC/RNNT selection is recorded separately from the denoising comparison.
5. Prepare a new blinded paired-listening pack under `evaluation/dev/part1_denoising_calibration_<version>/`; do not overwrite the original native sheets. Listeners check spoken-word/consonant preservation, intelligibility, introduced artifacts and speaker-characteristic changes. Keep the private condition mapping by ID/hash and preserve independent judgments. Do not change original gold merely to accommodate lost words.
6. Predeclare and record the acceptance rule. Require observed transcription/usable-audio benefit without unresolved material word or speaker damage. Report paired differences and uncertainty, all 100 source items, scoreable metric denominators and failures; avoid invented target gains or unsupported significance claims. If the result is harmful or inconclusive, stop full-pool processing and revise using calibration data or obtain direction on an alternative. Do not silently bypass the stage.
7. Keep the **100 audit clips sealed** during this decision. They are not used to choose DeepFilterNet parameters, output format, a bypass rule or the ASR decoder. After the recipe is locked they may be processed for the independent audit without exposing their labels to tuning.

| Calibration evidence | Required comparison/report |
|---|---|
| Words and phonetic detail | Native original/denoised pair judgments; changed/missing consonants and words recorded |
| Speaker characteristics | Native check for introduced voice changes; disclose reviewer uncertainty |
| ASR accuracy | Paired CER/WER and exact-word errors with identical ASR settings and gold |
| Processing integrity | Sample rate, duration, delay, finite/readable output and stop/failure status |
| Cost | Denoising, conversion and ASR time/memory separately on SSH |
| Decision | Pinned settings, evidence and explicit pass/fail/inconclusive; no full run without pass |

Planned components: `src/rime/part1_data/denoise.py`, a thin denoising/calibration command, `configs/part1_data/denoising.json` and tested environment notes/lock. Keep them planned until real inference and paired calibration are verified. The existing extraction/200-selection CLI remains unchanged and does not perform denoising.

**Planned production handoff:** a new `denoised_manifest.csv` maps the original source IDs to derived audio and original-parent hashes. ASR consumes these promoted denoised inputs, and improved TTS pairs use the actual denoised derivative, so final manifest hashes identify what was trained on. Retaining original audio for TTS while denoising only ASR inputs would be a separate documented architecture choice, not an implicit fallback. The baseline control always retains its original audio.

**Gate tests:** real model loading/inference on SSH, raw/derived byte identity and IDs, sample-rate/delay/length correctness, missing/failed enhancement, changed-config resume rejection, shuffled paired-review mapping, all-100 coverage and reservation propagation through derived audio. Software tests alone cannot claim the native quality gate passed.

### C1. Prepare a separate ASR environment

Keep the working historical Parler/Seed-VC environments intact. Record Python, CUDA, driver, GPU, runtime/library versions and actual free memory. Check the model licence and release evidence, pin the exact model/code revision and hash downloaded weight/config/tokenizer files. `trust_remote_code=True` alone is not a pin.

The existing model choice is `ai4bharat/indic-conformer-600m-multilingual`. Its official card documents Maithili `mai`, CTC/RNNT decoding and 16 kHz waveform input; those supported interfaces do not establish accuracy on our pool. [IndicConformer model card](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual)

Planned implementation: `src/rime/part1_data/asr.py`, `configs/part1_data/asr.json`, an isolated tested lock under `environments/data/`, and a thin inference command. Do not populate these as if tested before actual loading/inference works on SSH.

### C2. Establish the waveform and ID contract

Read a verified original file and create an inference copy with the model's required rate/channel handling. Preserve original bytes/hash. Attach source ID and audio hash to every prediction. Handle long, empty, noisy and unsupported inputs explicitly; do not silently truncate speech or pad an empty file into a valid request.

Implement actual inference, save raw decoder outputs and preserve failures. Test the same waveform with repeated execution and document any nondeterminism. Do not promise batch support simply because the model loads; validate the actual custom interface first.

### C3. Compare decoders on calibration only

Run CTC and RNNT on the 100 calibration clips using the supported Maithili interface, pairing original and DeepFilterNet conditions under the same ASR settings. Compare both with native gold, not with each other as ground truth. Report:

- CER/WER on scoreable gold, with exact normalization and denominator.
- Exact word/transcript match and major omissions/insertions.
- Hindi substitutions and loss of Maithili morphology.
- English/name handling and repetition/hallucination errors.
- Language, noise and original-transcript category breakdowns.
- Unscoreable gold, inference failures and capped output counts separately.

Do not reinterpret diagnostic ASR CER as the official listener-based pair precision. Do not use Whisper auto-language Maithili results as an approved substitute for the prescribed H/T/E scoring configuration elsewhere in the PS.

### C4. Inspect available reliability information

Audit whether the pinned wrapper actually exposes CTC scores, token posteriors, timestamps or alignments. If it returns only text, record that limitation. Decoder agreement, text-duration plausibility and repetition are named proxy signals, not invented calibrated probabilities. CTC/RNNT agreement can preserve the same error in both decoders.

If a stop/length-cap signal is not exposed, report it as unknown rather than zero; inspect code/audio for suspicious short or repetitive predictions before asserting a complete transcription.

Use one decoder for the full run if it is adequate. Use both only if calibrated disagreement evidence warrants the extra cost, and freeze that two-decoder procedure as one recipe on the same SSH system. Do not combine inconsistent worker/model versions.

### C5. Measure capacity and prove recovery

Benchmark representative short, long and difficult clips on SSH. Measure completed audio seconds per wall-clock second, loading/I/O time, memory and failures. Test a deliberate interruption and matching resume. Check that changing an audio/model/config hash invalidates cached predictions.

Pass C0's 100-clip denoising gate, then select and freeze the combined recipe from quality and measured throughput. Record both models' code/weight/config hashes, `mai`, decoder, waveform/rate/delay preparation, dtype/batch behavior, normalization, seeds, environment and cache identity. Estimate each stage as `remaining_audio_hours × measured_RTF` plus overhead not already measured, then sum remaining denoising and ASR time. There is one SSH executor; do not divide by four or report ASR-only time as the full pipeline ETA.

**Fallback within the existing spec:** if native evidence shows poor Maithili transcription, adapt the same ASR using a separate legally labelled Vaani training subset, or evaluate a different eligible open ASR through the spec's change controls. Keep the 200 development items out of ASR fitting. Do not scale a known-bad recipe just because it runs quickly.

**Tests:** real SSH loading/inference, source-to-output ID/hash match, supported audio lengths, nonempty/failed outputs, language argument, repeatability, cache mismatch and interruption/resume. CPU/mock tests do not prove this GPU path.

**Exit gate:** passed 100-clip DeepFilterNet comparison, native-backed decoder decision, exact pins for both components, tested SSH environment, observed stage throughput and a reproducible combined recipe. No checkpoint SHA, accuracy target or ETA is invented in this plan.

## 6. Phase D — compute audio and pair-quality evidence

**Task:** P1-05. **Owner:** DATA. **Reviewers:** LANG + TTS.

**Status:** planned. The early DeepFilterNet comparison is executed in Phase C0 before full processing; remaining CPU feature work can run alongside full ASR after the pilot contracts are fixed.

### D1. Start with interpretable measurements

Measure readable/finite waveform status, duration, channel/rate, speech activity, silence, clipping and level statistics. Preserve feature values and failure reasons instead of storing a single unexplained quality score. If the source decoder cannot expose samples, record feature failure; do not call the clip silent.

Add music/overlap/noise detection only with a pinned component and native-calibrated evidence. Quiet speakers, accents, dialects or unusual pitch must not become automatic noise rejects by assumption. Avoid arbitrary duration/SNR thresholds that have never been tested on our labels.

### D2. Evaluate text/audio consistency

Compute repetition, empty/nonspeech hallucination indicators and text-duration plausibility. Compare original text, CTC/RNNT proposals and native calibration gold. Test alignment only if the selected interface/aligner supports Maithili and English insertions; an alignment forced to the wrong words is not proof of correctness.

Keep raw indicators separate from calibrated decisions. If a feature is unavailable or fails, propagate that state explicitly into the policy rather than substituting a reassuring default.

### D3. Introduce waveform changes only after a controlled test

The first candidate uses the DeepFilterNet derivative after C0 passes, with original audio retained as its parent/control. Any additional trimming, segmentation or overlap handling must demonstrate benefit separately. Do not quietly change this into conditional or ASR-only denoising; any bypass policy needs its own calibration and frozen definition.

For each derivative, record parent source ID/hash, start/end sample or time span, transformation/config hash, derived hash and the text aligned to that segment. Verify boundaries do not cut words. Avoid overlapping derivatives that repeatedly count the same speech. Development reservation must propagate through parent ancestry, even when the derived hash differs.

Compare original versus processed versions under the same review procedure. Denoising that removes a consonant or alters identity is not an improvement merely because background sound is quieter.

**Planned implementation:** early `denoise.py`/calibration support from C0, then `audio_quality.py`, `alignment.py` if validated, and `segmentation.py` only if promoted; thin data scripts, explicit configs and per-source feature/transform tables under active data/run locations.

**Tests:** empty/truncated/nonfinite audio, supported formats, rates/channels, unavailable features, boundary word cuts, valid timestamps, derivative hashes, overlap accounting and reservation ancestry.

**Exit gate:** passed required DeepFilterNet calibration gate, calibrated indicators, measured false rejection/retention and complete transformation provenance. Additional optional transforms may remain disabled.

## 7. Phase E — transcribe the full declared population

**Task:** P1-04. **Owner:** one named DATA run operator. **Reviewer:** OPS.

**Status:** planned; source extraction is not ASR transcription.

### E1. Freeze the actual ASR job inputs

Read the single prepared source manifest and the promoted denoising manifest; join by source ID and verify original/derived hashes. Reconcile technically validated inputs against source/enhancement failures. Resolve unsupported encoding through a tested decoder/adapter where feasible; preserve unresolved failures in the source ledger. Do not label these processing failures intentional quality filtering.

The intended scope is the full original pool, not just blank transcripts. First apply the passed DeepFilterNet procedure automatically on eligible source audio on SSH; then transcribe the derivatives for existing-transcript, empty-transcript and restricted-marker groups. The source manifest remains the raw input population and is not overwritten to pretend it contains processed audio. The final training manifest comes later.

### E2. Run one resumable executor

Use stable source IDs, one active writer and atomic per-stage/item checkpoint records. Denoising and ASR may run sequentially in their tested environments on the same SSH system. Internal duration buckets/batches may improve memory use, but every result must map back to the same source ID. Record original-parent hash, denoised/ASR-input hash, both recipe hashes, attempt, stage status, raw text and actual reliability information. Failed enhancement blocks that item's ASR path; do not silently substitute original audio.

Retry explicit pending/retryable failures under the declared policy. Keep attempt history; do not choose the nicest transcript from several runs. Incompatible model/code/config outputs require a versioned run and a recorded recomputation decision.

### E3. Reconcile and publish

Use disjoint processing states:

```text
assigned = completed + failed + not_processed
```

Apply this equation separately to denoising and ASR. The ASR-assigned population is the successfully denoised population; upstream enhancement failures remain explicit in the full source ledger rather than disappearing from the denominator. Report blocked/pending work and do not claim full-pool success while upstream failures are unresolved.

After selection is finished, completed ASR items must separately reconcile into retained or rejected outcomes. Pending selection is a pending state, not a rejection. Publish one canonical transcript table, failure ledger, coverage report and compute receipt. Sum successful and failed/retried GPU time.

**Planned artifacts:** `data/processed/part1_denoised_<version>/` with derived audio/manifest, `data/interim/part1_asr_<version>/asr_predictions.csv`, raw decoder records, and new `runs/part1_data/` run directories with both pinned component identities, per-stage/ID progress, attempts and measured compute.

**Tests:** interruption mid-item/shard, duplicate/unexpected IDs, shuffled output order, resume with a changed recipe, failed/capped outputs, complete population reconciliation and inability to read gold answers during inference.

**Exit gate:** every intended input has an explicit outcome; no unprocessed IDs are hidden in a supposedly complete job. Quality claims wait for later native audit.

## 8. Phase F — select Maithili and decide keep/drop/repair automatically

**Task:** P1-06. **Owner:** DATA + LANG. **Reviewer:** EVAL.

**Status:** planned; this is the main dataset-quality decision.

### F1. Establish language evidence

After denoising and transcription, treat the source `language` field as metadata, not a verified label. A forced `mai` ASR output or Devanagari text is not proof that the speaker used Maithili. Evaluate acoustic evidence, morphology/lexicon indicators, decoder disagreement and the optional labelled-data classifier described in the execution spec. Reject Hindi/other-language speech and unresolved unknown-language cases under the calibrated production policy; permit Hindi/English words inside otherwise valid Maithili. A restricted transcript marker alone does not establish unknown language.

Use native calibration labels to measure Hindi/Maithili confusion. Include otherwise valid Maithili with English/Hindi insertions. With only 100 calibration items, a learned classifier may be poorly supported. Start with validated conservative evidence, expand legal calibration labels where necessary and report uncertainty; do not declare universal language detection from this sample.

### F2. Preserve alternatives before choosing text

For every source keep the untouched original transcript, raw ASR output(s), normalized candidates and all feature identities. Select the text through one frozen rule. Suggested policy structure, with thresholds learned from calibration rather than filled in here:

| Case | Automatic outcome |
|---|---|
| Readable, usable, reliably Maithili; original text passes transcript checks | Keep original words with permitted orthographic/annotation normalization |
| Original empty; ASR words pass language, audio and reliability checks | Retain ASR transcript |
| Original present but mismatch detected; ASR replacement passes validated repair checks | Retain ASR-derived repair and record reason/source |
| Original has restricted markers but an automatic recovery passes the same checks | May retain recovered words; baseline exclusion still remains unchanged |
| Denoising fails or produces unusable/corrupted output | Processing failure with retry/report; no raw-audio fallback masquerading as a denoised success |
| Speech is Hindi/other, too unclear, or no candidate reliably matches words | Reject under the recorded policy |
| Processing/feature operation fails | Failure/pending retry; never convert it silently into a quality rejection |
| Language or transcript remains uncertain after available evidence | Conservative automatic rejection or other predeclared behavior, with uncertainty reason preserved |

Do not universally replace all existing text with ASR. Do not retain everything originally transcribed merely because it appeared in the baseline. Do not manually repair each production pair after seeing the audit.

### F3. Normalize without changing the language

Apply the accepted orthography deterministically. Record normalization version and every material repair. Whitespace/Unicode cleanup must not become removal of difficult words, morphology, repetitions actually spoken or code-switched content. Native-approved unambiguous rules may handle specific annotation artifacts; ambiguous language/script repair needs validated evidence or rejection.

### F4. Choose a precision/coverage operating point

Use calibration to compare candidate threshold settings. Report independent axes: exact pair correctness, retained hours, speaker coverage, duration distribution, available district coverage and observed difficult-word coverage. Do not assume a word list provides complete phonetic coverage.

Track false keeps and false drops by transcript category, language and available speaker/region groups. A strict policy can increase sampled precision while removing useful voices and sounds. Use a downstream voice pilot to resolve a real tradeoff, not retained hours alone.

Lock the policy before opening sealed audit labels. If the audit exposes a problem that triggers another development cycle, mark that audit spent and obtain a new independent assessment; do not retune on it while continuing to call it sealed.

**Planned implementation:** `language.py`, `text_policy.py`, `selection.py`; versioned selection config and feature/model receipts; one decision row per source with raw/selected text, evidence, status and reason.

**Tests:** Hindi/Maithili ambiguity, English insertions, accepted spelling variants, unavailable confidence, conflicting transcripts, empty output, annotation rules, deterministic decisions, failed-versus-rejected states and absence of human-only steps in the production path.

**Exit gate:** an automatic procedure can reproduce the decisions; quality/coverage choice is supported by calibration evidence and independent audit. No numerical confidence cutoff is assumed in advance.

## 9. Phase G — construct the improved corpus and TTS handoff

**Task:** P1-07, supported by FND-04/05. **Owner:** DATA. **Reviewers:** TTS + OPS.

**Status:** planned.

### G1. Enforce exclusions and deduplication

Remove reserved development audio and identical copies from the improved training population using hashes. Remove derived descendants through ancestry, not only the new derived hash. Keep the official authored test texts and contributed evaluation material outside training/tuning. The reservation ledger does not authorize removing pairs from the complete prescribed baseline control; its official population has priority over our new holdout convention.

Deduplicate exact audio in the selected training population. Preserve all original-source references in provenance rather than erasing duplicates from the raw inventory. For identical audio with conflicting candidate text, use the declared resolution/rejection policy; never choose the convenient transcript manually. Record near duplicates separately and promote a treatment only after validation.

Check overlapping segments and repeated parent speech. A large number of nearly identical segments is not independent extra training coverage.

### G2. Export the stable manifest

Use stable `pair_id`, selected `transcript`, `audio_path` and `audio_sha256`; sort by `pair_id`. Include duration, speaker and provenance fields needed by the training loader. The existing convention `mai_<audio_sha256>` identifies the actual training audio: denoised audio gets its derived hash/ID and original-parent lineage. Never put an original hash next to a denoised file, and never derive identity from current CSV order. Do not count original/denoised versions of the same parent speech as separate independent training pairs.

Keep the broad candidate table separate from the actual TTS population. The final `pipeline_manifest.csv` must equal the exact Part 1 population used for training. If length/quality handling removes items before training, publish the actual population and repeat affected comparisons before freeze; do not quietly let a loader shrink the corpus.

### G3. Make path and row conventions explicit

The new source inventory uses repository-relative audio paths and shard-local `source_row`. The frozen legacy baseline uses manifest-relative audio paths and its historical `source_row` is the global scan position. These are different contracts. Join by audio hash or explicit source coordinates; never equate those row numbers.

**Implementation choice for the new active manifest:** retain repository-relative audio paths, declare `path_base=repository` in a hash-bound manifest sidecar, and validate resolved paths/hashes before training. A new loader/adapter must explicitly support the baseline's `path_base=manifest` input as well. Preserve baseline CSV bytes and original metadata; do not rewrite them to make the new loader work. Compute a global source index from pinned shard offsets only if a consumer explicitly needs it.

Preserve originals in `data/raw/` and store the promoted denoised training derivatives in `data/processed/`, with explicit parent linkage. Do not hard-link a mutable training preprocessing output onto original audio. TTS resampling/codec caches have their own paths and transformation hashes. The baseline control continues to reference original audio through its own unchanged manifest.

Planned canonical artifacts under `data/manifests/part1_improved_<version>/`:

```text
pipeline_manifest.csv
pipeline_manifest.meta.json
provenance.csv
selection_decisions.csv
corpus_summary.json
coverage_report.json
training_exclusions.csv
```

The sidecar records path base, manifest SHA-256, source/denoiser/ASR/policy versions and reservation identities. `provenance.csv` links final pairs to source IDs/hashes, denoising/rate/delay transforms and any later segment spans. Missing speaker/district metadata is not fabricated.

### G4. Validate the downstream read

The future TTS data adapter must load both branches with explicit path bases, preserve pair IDs/text and resolve every file. Run actual audio loading and a codec/training batch after the recipe is chosen. Reject silent cropping, text truncation, missing paths, hash mismatch and hidden dataset filtering.

**Planned implementation:** `manifest.py` and `validate.py` under `src/rime/part1_data/`, with any shared path/ID adapter in `src/rime/common/` and the TTS consumer under `src/rime/part1_tts/`.

**Tests:** sorted unique pair IDs, unique training audio, transcript nonemptiness/script policy, original/derivative provenance, byte hashes, reserved/derived overlap, both path conventions, local/global source-row distinction and exact population equality at TTS handoff.

**Exit gate:** a versioned corpus with complete provenance and no training-data leakage; all rows are actually consumable by the intended TTS recipe. Candidate status alone is not proof of improved speech.

## 10. Phase H — audit quality and show the data helps the voice

**Tasks:** P1-10 for pair audit; P1-08, P1-09 and P1-10 for the matched downstream experiment. **Owners:** EVAL + LANG + TTS/VOICE.

### H1. Use two different audit resources honestly

The sealed 100-clip audit evaluates ASR/selection behavior on the diagnostic source sample. Report errors, false keeps/drops, subgroup coverage and uncertainty. It is not automatically the precision of the final selected population.

After selecting a complete candidate corpus, draw a new unbiased sample from its output pairs for native precision. Review the automatically selected text/audio without hand-repairing sampled errors. An initial internal sample of 200 pairs is a planning option; the organiser's later seeded 200 is a separate official sample. If the population is smaller, disclose the actual internal denominator and apply the official fixed-denominator rule only where the official protocol calls for it.

Check exact spoken words, clean audio and valid Maithili, allowing accepted spelling and Hindi/English insertions. With multiple listeners, preserve each judgment, average listeners within each pair and then average pair scores. Report reviewer counts, sampling method, failed items and uncertainty. Do not present the stratified source sample, a handpicked easy set or an automatic confidence score as this precision.

### H2. Keep controlled data comparisons

First compare the prescribed baseline and full improved selection with explicit counts/coverage. If resources permit, add the simpler-filter control and data-budget comparisons already described in the execution spec. Every comparison uses labelled active version IDs, not a replaced Week-1 baseline.

The research question is whether language-aware transcription/selection helps usable speech and the downstream voice. More hours, a high proxy score or a nice isolated recording is insufficient evidence by itself.

### H3. Establish a matched TTS recipe

Start both branches from `ai4bharat/indic-parler-tts-pretrained@faa38664b5cd23884dfa2a80ecd36a8c10f606e1`. Use the same tokenizers/codec, conditioning policy, waveform transforms, optimizer, trainable mask, seeds, non-Maithili replay, update budget and checkpoint-selection rule.

Use equal optimizer steps, not equal epochs on differently sized corpora. Record actual audio/examples seen and repetition in the smaller population. Higher-compute options in the full spec remain available for TTS/reader experiments; the current single-SSH restriction governs transcription.

Create new active control/improved runs under `runs/part1_tts/`; do not modify the frozen baseline files. The Week-1 trained voice may need a newly trained matched control when the final recipe changes. That is a new experiment using unchanged prescribed baseline data, not a rewrite of the original submission.

Apply no development-reservation row filter inside the shared TTS loader. The improved manifest already excludes reserved audio; the baseline manifest remains complete. Report any development overlap in the baseline branch and evaluate voice generalization on separate unseen sentences. This preserves the PS data-only comparison without silently changing baseline eligibility.

### H4. Evaluate the full voice path

Generate separate unseen development texts in both branches and use identical permitted enrollment clips/Seed-VC settings. Keep those development texts separate from the official 100 authored sentences. If a later component is trained using P1-dependent data, mirror that training recipe in the baseline branch too.

Listen for intelligibility, speaker identity and naturalness. Preserve failed/capped outputs in denominators. Maithili Whisper auto-detection CER remains a disclosed diagnostic proxy; native listening is essential. Do not call pleasant timbre a pass when words are wrong or speaker identity fails.

**Exit gate:** report whether the selected data improved the matched voice, uncertainty and failures. If it did not, investigate transcription/coverage/training mismatch and revise through a new development cycle rather than claiming success from corpus size.

## 11. Phase I — final freeze and official evaluation handoff

**Required:** freeze complete `pipeline_manifest.csv` and unchanged `baseline_pipeline_manifest.csv`, record both SHA-256 hashes in `freeze.txt` and include the complete manifests unchanged in `code.zip`. The improved manifest is exactly the Part 1 data used by the final system. [Clarified PS, pp. 5–6](references/InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf#page=5)

Freeze the production procedure, model/policy/config/code identities, split/reservation identities, transformations and matched voice recipes. Rehearse source-to-manifest reproduction, interrupted resume, coverage checks and later seeded export. Include all actual compute, including failed runs and controls.

After the organiser seed is released, use Appendix A's exact selection procedure for **200 pairs from each frozen manifest**. This is not our development selection seed/procedure. Missing positions below 200 count incorrect in the official precision check. Keep the sampled audio/text and pipeline identity in `outputs.zip`.

Part 1 results allocate 2.5 points to improved-pipeline precision and 2.5 to the official voice comparison. The baseline precision and voice-gain baseline are reported alongside the system; they are not a subtraction from the improved pipeline's precision score. Official voice uses the seeded 30 held-out sentences and enrolled speaker, with organiser-run listening tests. Our internal labels do not replace them. [Clarified PS, p. 6](references/InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf#page=6)

**Final acceptance:** immutable final manifests, identical training-use population, traceable permitted speech, eligible matched comparison, complete seeded outputs and reproducibility evidence. No pipeline rule is tuned after final freeze from the secret seed or evaluation answers.

## 12. File map and build order

### Already implemented locally

| Location | Function |
|---|---|
| [common/artifacts.py](../src/rime/common/artifacts.py) | Active-path guards, hashes, atomic writes and single-writer lock |
| [part1_data/preparation.py](../src/rime/part1_data/preparation.py) | Source preflight/extraction, progress, manifest export and development pack |
| [prepare_part1.py](../scripts/data/prepare_part1.py) | Manual offline SSH commands |
| [source_and_dev.json](../configs/part1_data/source_and_dev.json) | Pinned source counts, output locations and development selection |
| [Source preparation environment](../environments/data/README.md) | Existing-environment usage and actual validation limits |
| [Unit tests](../tests/unit/test_part1_preparation.py), [CLI handoff tests](../tests/integration/test_part1_preparation_cli.py) | Real local PCM/Parquet software fixtures; not real corpus evaluation |

### Planned modules, created only when their task is implemented

| Order | Task | Proposed active component | Required handoff |
|---:|---|---|---|
| 1 | P1-01 | Existing preparation code | Complete SSH source inventory and failure accounting |
| 2 | P1-02 | `part1_data/gold_labels.py` | Validated calibration/audit labels and orthography |
| 3 | Early P1-05 plus provisional P1-03 | `part1_data/denoise.py` and `asr.py`, isolated tested environments/configs | Paired 100-clip gate, then frozen denoising/ASR recipes; audit sealed |
| 4 | Remaining P1-05 | `part1_data/audio_quality.py`, optional validated alignment/segmentation | Versioned interpretable feature tables |
| 5 | P1-04 | Resumable denoising/ASR orchestration and per-stage ledger | Full derivative/ASR outputs, parent/input hashes and coverage |
| 6 | P1-06 | `part1_data/language.py`, `text_policy.py`, `selection.py` | Automatic decisions, calibrated policy and audit |
| 7 | P1-07 | `part1_data/manifest.py`, `validate.py` and explicit path adapter | Exact candidate training population and provenance |
| 8 | P1-08, P1-09 | `part1_tts/` training/data adapters | Matched actual training runs |
| 9 | P1-10 | `scripts/evaluation/` pair/voice audit | Native precision and matched voice evidence |

All proposed `part1_data/` and `part1_tts/` module paths are under `src/rime/`. Keep model/data configs under `configs/`, thin entry points under `scripts/`, tested dependency records under `environments/`, and unit/integration fixtures under active `tests/`. Runtime predictions, native labels, audio and weights remain outside Git. Do not create empty fake commands or claim unimplemented modules are runnable.

## 13. Assignments, gates and immediate next action

| Owner | Current assignment | Completion evidence |
|---|---|---|
| DATA + OPS | Run P1-01 on SSH using the existing runbook | Source counts/hashes, original audio, failure list and resumable progress |
| LANG + EVAL | P1-02 native labels and orthography | Independent 200-item accounting, calibration gold, sealed audit, disagreements |
| DATA + OPS + LANG | Early P1-05/P1-03 paired denoising/ASR pilot after calibration labels | Real 100-clip comparisons, native word/speaker checks, gate decision, pins and stage throughput |
| DATA + TTS | Remaining P1-05 feature work and training-handoff requirements | Validated features, denoised-audio format/length limits and parent provenance |
| DATA + EVAL | P1-04, P1-06 full inference and automatic selection | Complete outcome ledger, policy, precision/coverage evidence |
| DATA + TTS + OPS | P1-07 export | Exact usable corpus, exclusions, hashes and loader handoff |
| TTS + VOICE + EVAL | P1-08, P1-09, P1-10 matched training and voice validation | Paired receipts and complete comparison outputs |

Use the full spec's existing gates: foundation/data boundaries at G0; source/ASR pilot work at G1; selected data/recipe by G4; decisive comparisons by G5; rehearsal before final freeze. Exact official dates remain those announced by organisers; do not invent a new calendar deadline from this plan. Update capacity from measured extraction, ASR, labelling and training time. Human labels can be a critical-path dependency even when GPU capacity increases.

**Immediate next action:** if complete source extraction already exists on SSH, follow the [reselection guide](Part_1_Dev_Reselection_SSH.md), inspect v2 coverage and begin native calibration review. Do not re-extract merely to fix speaker grouping. If extraction is not complete, start with the [SSH preparation runbook](Part_1_Data_Preparation_SSH.md), verify cached source and storage, then finish the complete extraction before selecting development clips. The next coding task is label validation/adjudication, followed by the DeepFilterNet adapter and paired provisional-ASR test. Full-pool denoising/transcription waits for the 100-calibration gate; the other 100 audit clips remain sealed during selection.

## Completion checklist

- [ ] All original source rows accounted for; original bytes and source hashes preserved.
- [ ] Source-processing failures distinguished from deliberate selection rejections.
- [ ] 200 development clips exported; calibration/audit split, overlap and unknown metadata disclosed.
- [ ] Native gold/orthography validated; sealed audit protected from tuning.
- [ ] DeepFilterNet passes the paired original/denoised check on all 100 calibration source items; words, speaker cues, ASR errors and processing integrity recorded.
- [ ] Eligible denoiser model/code/weight hashes, rate/delay handling and explicit gate decision frozen; failures cannot silently bypass denoising.
- [ ] Actual IndicConformer recipe and SSH environment pinned after native-backed pilot.
- [ ] One resumable full-population ASR job reconciles every intended input.
- [ ] Language, audio and transcript reliability checked with calibrated evidence.
- [ ] Production keep/drop/repair rules automatic and reproducible.
- [ ] Development hashes, identical copies and descendants excluded from improved/ASR training; mandated baseline control remains complete with overlap disclosed.
- [ ] Final training data deduplicated, provenance complete and actual TTS population exact.
- [ ] Path conventions and local/global source-row meanings handled by explicit tested adapters.
- [ ] Sealed diagnostic audit and separate unbiased output-precision audit reported honestly.
- [ ] Matched baseline/improved voice experiment completed; no unsupported improvement claim.
- [ ] Final complete manifests frozen and official seeded sampling/output procedure rehearsed.
- [ ] Existing frozen baseline files unchanged and preservation checks passing.

**Change record:** version 1.1 adds the user-directed DeepFilterNet-first stage and the 100-clip calibration gate, updates paired-ASR evidence, ordering, lineage and final training-audio identity, and preserves the existing 200-item split, single SSH executor and prescribed baseline.

Version 1.2 adds the P1-02 unknown-speaker correction and versioned reselection/exclusion handoff. User-reported SSH statistics remain observations rather than newly measured local results. Architecture, original extraction identity, baseline definitions and the 100-calibration gate are unchanged.

Version 1.3 replaces the single-stage ASR architecture with the user-supplied pipeline: pyannote VAD → 48 kHz resample → DeepFilterNet → 16 kHz resample → IndicConformer encoder with RNNT decoder → KenLM rescoring → deterministic parsing (script normalization, inverse text normalization and Hindi/unknown-language rejection). All earlier controls carry over unchanged: original-audio preservation, 100-clip calibration gate, sealed audit, baseline bypass, no-silent-fallback failure rule, resampling-only bypass control (required by execution-spec §7.3), matched data-only control and pre-P3 voice checkpoint distinction. A new segment-ancestry rule propagates dev-reservation exclusions from parent `source_id` and `audio_sha256` through VAD children. Model pins, variant choices (DFN 16 kHz vs 48 kHz; VAD position; CTC retention; KenLM corpus/fusion) and per-substep parsing contracts remain open and are listed under "Open architecture questions" above. No new baseline *dataset* is required: the frozen Week-1 baseline manifest is still the comparison anchor, used for `system=baseline` rows in `results.csv` against the same v2 200-clip dev pack as the new pipeline, with new-pipeline segment decisions aggregated up to source-clip granularity for apples-to-apples precision reporting.

Version 1.4 moves pyannote VAD to **after** DeepFilterNet so it operates on clean 16 kHz audio (pyannote's native target), narrows deterministic parsing to explicit text cleanup only (strip Vaani annotation tags like `[UNK]`/`[NOISE]`/`[MUSIC]`/`[LAUGHTER]`/`[SILENCE]`, strip inline brackets/parentheses used as annotation, normalize whitespace and Unicode NFC, canonicalize punctuation and digits), and introduces an explicit **language-aware selection** stage that carries the Hindi/unknown-language rejection v1.3 had folded into parsing, alongside the keep/drop/repair policy. Ancestry now has two levels (DFN derivative and VAD children); the reservation ledger excludes both. All other v1.3 controls carry over unchanged. Section 1's pipeline diagram and the new ancestry diagram in Section 2 show the full data flow. The v1.3-open "VAD placement" question is resolved; four open questions remain (DFN variant, CTC retention, KenLM integration, parsing tag inventory) plus one new open question on language-aware-selection evidence sources.
