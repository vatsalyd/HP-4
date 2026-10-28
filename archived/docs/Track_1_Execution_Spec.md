# Track 1 execution specification

> **Revision notice — 23 October 2026:** This earlier planning document has not been fully migrated to the revised 33-page PS. Its old model-size caps, baseline-relative results formulas and conflicting evaluation details are superseded. Use the [new Track 1 guide](Track_1_Deep_Understanding_Guide.md) and [new Track 2 guide](Track_2_Deep_Understanding_Guide.md) for current rules and source precedence. Retain the material below as historical planning ideas only where compatible.

**Rime, Inter IIT Tech Meet 15.0 | Multilingual Indian voice system**

Version 1.1 · Prepared 20 October 2026 · Updated 21 October 2026 with organizer Q&A · Status: planning specification, not an implemented system

**Authority:** [Official problem statement](../Rime.pdf), referred to as **PS**, is authoritative. [Supporting breakdown](../Rime_Inter_IIT_15_Complete_Breakdown_and_Strategy.pdf), referred to as **BD**, supplies ideas, not rules. Page references use PDF page numbers. **Required** identifies a PS obligation; **Plan** identifies a proposed team decision; **Open** identifies an issue needing clarification. No claimed result, eligibility approval, calendar date, hardware availability, or model performance is assumed to exist.

Read PS together with the supplied organizer Q&A (**QA**). Clear answers qualify the specific issues addressed; ambiguous answers remain qualified. The [organizer clarification log](Organizer_Clarifications_Log.md) links the source and records every answer by PDF page, with implementation consequences. QA references below use its PDF pages.

Related documents: [Track 2 specification](Track_2_Execution_Spec.md) · [Track comparison and decision specification](Track_Comparison_Spec.md)

Preparation guide: [Prerequisites, technology stacks, skills, and research papers](Prerequisites_Tech_Stack_Skills_and_Research_Spec.md)

Research programme: [Research opportunities, experiments, and manual gaps](Research_Opportunities_and_Manual_Gaps_Spec.md)

## Navigation

1. [Outcome and scoring strategy](#1-outcome-and-scoring-strategy)
2. [Deadlines, ownership, and phase map](#2-deadlines-ownership-and-phase-map)
3. [Phase 0: eligibility and research commitment](#3-phase-0-eligibility-and-research-commitment)
4. [Phase 1: reproducible baseline foundation](#4-phase-1-reproducible-baseline-foundation)
5. [Phase 2: contributed test sets and mid-term](#5-phase-2-contributed-test-sets-and-mid-term)
6. [Phase 3A: Part 1 data pipeline](#6-phase-3a-part-1-data-pipeline)
7. [Phase 3B: Part 2 voice cloning](#7-phase-3b-part-2-voice-cloning)
8. [Phase 3C: Part 3 learned reading](#8-phase-3c-part-3-learned-reading)
9. [Phase 3D: Part 4 evaluator](#9-phase-3d-part-4-evaluator)
10. [Phase 4: controlled research and integration](#10-phase-4-controlled-research-and-integration)
11. [Phase 5: freeze and rehearsal](#11-phase-5-freeze-and-rehearsal)
12. [Phase 6: evaluation and outputs lock](#12-phase-6-evaluation-and-outputs-lock)
13. [Phase 7: final submission and presentation](#13-phase-7-final-submission-and-presentation)
14. [Exact measurement specification](#14-exact-measurement-specification)
15. [Capacity, risks, and clarifications](#15-capacity-risks-and-clarifications)
16. [Requirements and evidence ledger](#16-requirements-and-evidence-ledger)

## 1. Outcome and scoring strategy

### 1.1 The deliverable

Build four connected capabilities, with working scored baselines for all four:

| Part | Required behavior | Required languages | Integration dependency |
|---|---|---|---|
| P1: data | Automatically turn permitted raw speech into clean, aligned text-audio training pairs | One of Bhojpuri, Chhattisgarhi, Magahi, Maithili | Its exact frozen output trains P2 |
| P2: voice | Clone from at most 30 seconds of Hindi, Tamil, or English enrollment; speak in the same person's voice | Hindi, Tamil, Indian English, selected P1 language | Supplies the same voice system to P3 |
| P3: reading | A trained contribution reads raw bilingual agent text, facts, IDs, and names correctly and naturally | Hindi-English and Tamil-English | Uses P2 cloning and preserves identity through switches |
| P4: evaluator | CLI scores naturalness, pronunciation, speaker similarity, and identifies minimal-pair words | Hindi and Tamil | Can guide internal P2/P3 diagnostics; final scoring uses others' sets |

PS pp. 5-21. The P1 language's cloned voice is measured through P1 voice gain, not as a fourth language in P2's three-language mean.

**Definition of completion:** every required evaluation item has the prescribed system and baseline outputs, all required comparisons exist, frozen artifacts reproduce, and the submission meets every file and page limit. High average quality with missing outputs is incomplete.

### 1.2 Plan around the entire 100 points

| Criterion | Points | Evidence to produce | Owner |
|---|---:|---|---|
| Mid-term framing/prior work | 10 | Precise gap, closest work, falsifiable hypothesis, why it could work | Research lead |
| Mid-term baselines/evaluation | 5 | Every baseline running; controlled comparisons designed; category errors | Evaluation lead |
| Mid-term test sets | 5 | Complete valid sets, useful hard cases, P4 usable coverage | Language/data lead |
| Mid-term early results/revised plan | 10 | Actual measurements, failures, revised priorities linked to failures | All part owners |
| Final measured results | 20 | Official measures, CIs, levels, full coverage | Evaluation lead |
| Lead novelty/depth | 14 | One coherent method/insight studied deeply | Lead-part owner |
| Rest-of-system novelty/depth | 6 | Meaningful adaptations in other parts; integrated system | Integration lead |
| Rigour | 10 | Controlled comparisons for every part, ablations, categories, CIs, limitations | Research/evaluation |
| Reproducibility | 10 | Clean setup and reproduction from frozen code/artifacts | Release owner |
| Presentation | 8 | Clear explanation, evidence, knowledgeable answers | Whole team |
| Plain-language summary | 2 | One-page explanation with concrete example | Research lead |

PS pp. 32, 35-40. These are evidence targets, not promises of full marks. Negative findings can earn high research scores when the experiment and explanation are strong.

### 1.3 Results scorecard

| Part/measure | Weight | Better | Baseline | Ceiling |
|---|---:|---|---|---|
| P1 pipeline precision | 2.5 | Higher | Exact prescribed transcript-cleanup manifest | 1 |
| P1 voice gain | 2.5 | Higher | Preference null fixed at 0.5; comparison audio from matched data-only baseline | 1 |
| P2 speaker similarity | 2 | Higher | Approved public cloning baseline | Real reference recordings |
| P2 CER | 1.5 | Lower | Same approved baseline | Real reference recordings |
| P2 naturalness | 0.75 | Higher | Same baseline | Real reference recordings |
| P2 pronunciation | 0.75 | Higher | Same baseline | Real reference recordings |
| P3 facts/names | 3 | Higher | Prescribed Sarvam rewrite + pre-P3 voice checkpoint | Real reply recordings |
| P3 mixed-language reading | 2 | Higher | Same baseline | Real reply recordings |
| P4 human agreement | 3 | Higher | Approved public evaluator(s) | Inter-listener correlation |
| P4 word identification | 1 | Higher | Approved baseline with same output contract | 1 |
| P4 pairwise ranking | 1 | Higher | Approved baseline | 1 |

PS pp. 10, 13, 16-21, 33-35. P2's automatic measures plus P4 total **8.5 points**; P4 still depends on organizer human labels. The remaining **11.5 points** require direct listener judgments. BD's 7.5-point automatic subtotal is incorrect.

**Prioritization rule:** maintain complete output coverage first; protect the mandatory controlled comparisons and mid-term evidence next; invest remaining capacity in changes likely to move a measure across a level boundary or strengthen the lead research conclusion. Use held-out development evidence, not final evaluation items, to make those decisions.

The lead part is not automatically the part with the largest observed gain. Select the part where the team can explain a distinctive mechanism, test it, isolate its effects, and analyze failures.

## 2. Deadlines, ownership, and phase map

### 2.1 Binding dates and missing inputs

Exact milestone dates are announced on Discord, not in the PDF. The user will provide them later. **Do not interpret the preparation date of this spec as the PS release date.**

| Symbol | Meaning | Authority/status |
|---|---|---|
| R | PS release timestamp | Open; obtain organizer record |
| W | R + one week | Official confirmation deadline; clarify precise time/timezone |
| M | Mid-term submission cutoff | Official, pending Discord |
| Q | Test-set repair cutoff | Official, pending feedback/Discord |
| F | System freeze cutoff | Official, pending Discord |
| I | Evaluation inputs and seed release | Official, pending Discord |
| O | Outputs-lock cutoff | Official, pending Discord |
| A | Scoring answers release | Official, pending Discord |
| E | End-term cutoff | Official, pending Discord |
| P | Final presentation | Official, pending Discord |
| D | Consent deletion deadline | Official, pending Discord |

**Plan:** all internal dates are hard gates relative to these symbols. Day offsets mean calendar days. Use Asia/Kolkata for team planning, but preserve the organizer's original timezone and convert explicitly. Submit at least 24 hours before official cutoffs where the window permits. A question needing a judge answer is sent at least **three working days** before the decision; judges state a two-working-day response target (PS p. 4).

### 2.2 Staffing assumptions

Plan for 6-8 active contributors, not an official staffing requirement: P1 owner, P2 owner, P3 owner, P4 owner, evaluation/release owner, and language/data coordinator; research leadership may overlap one role. Hindi and Tamil competence plus competence in the P1 language are required operational capabilities. Record real names and backup owners later.

With four contributors, assign one part each, rotate release duty, and remove all optional extensions. With fewer, the week-one feasibility review must explicitly establish how all four parts and recording work can finish.

### 2.3 Phase deadlines

Workstreams overlap. Phase 3 begins as soon as its Phase 1 baseline runs; it does not wait until after mid-term.

| Phase | Hard internal deadline | Owner | Exit artifact / gate |
|---|---|---|---|
| 0: eligibility, access, choices | R+4d decision; R+5d approval requests; confirmation by W | Lead | Track/lead/language/baseline record; capacity estimate |
| 1: reproducible baselines | Earlier of R+10d and M-10d | Part owners + release | All baselines run; metrics and schemas validated |
| 2: contributions | Draft M-10d; recordings complete M-7d; QA M-4d; upload M-1d | Language/data | Four complete sets; consent ledger; mid-term artifacts |
| 3: component development | First adaptation by M-4d; final main candidates F-14d | Part owners | Integrated candidate and matched controls |
| 4: research and ablations | F-7d | Research/evaluation | Evidence matrix, fixed candidate choice, final manifests |
| 5: freeze rehearsal | F-5d clean rebuild; F-3d recovery drill; F-1d signed freeze package | Release | All hashes and commands validated |
| 6: official generation | Start at I; finish by O minus upload/QA reserve | Release/evaluation | One output/item; exact archive submitted before O |
| 7: final write-up | E-5d draft; E-2d audit; E-1d upload; P-2d rehearsal | Lead | Exactly prescribed final files |
| 8: closeout | D | Data custodian | Delete consent-covered recordings, clones and derived voice data |

If M-10d precedes the start, escalate schedule risk immediately. Compress experiments and optional scope, not official test-set requirements. If fewer than 14 days remain before F, prioritize the already running method, matched baselines, required ablations, and freeze rehearsal. No promise that every proposed experiment fits an unknown schedule is made.

### 2.4 Daily operating cadence

1. Each owner records yesterday's artifact, today's deliverable, blocked dependency, and expected finish.
2. Integration owner checks input/output contracts and checkpoint lineage daily.
3. Evaluation owner updates coverage and score evidence twice weekly, keeping measured values separate from projections.
4. At each gate, another person verifies the artifact. “Training started” does not satisfy “baseline running.”
5. Change log records decision, evidence, alternatives rejected, resource impact, and new deadline.
6. Reserve the last 20% of pre-freeze capacity for reproducibility and failure recovery; do not allocate it to speculative architecture work.

## 3. Phase 0: eligibility and research commitment

### 3.1 Execute in this order

1. Create a requirement ledger from Section 16; preserve the two PDFs and their SHA-256 hashes.
2. Obtain R and all available Discord dates. Record official rulings with links, dates, and the exact question answered. Do not treat a general chat suggestion as an approved exception.
3. Request Vaani access and download a small sample of each plausible P1 language. Test access to all candidate checkpoint files, not only their model cards.
4. Audit local compute: GPU model/count/VRAM, scheduled hours, CPU RAM, disk, download rate, access expiry, and availability during I-O.
5. Recruit consenting recording contributors early. Confirm native-language coverage and availability before choosing a language.
6. Run small inference and data-quality probes before committing to a model family.
7. Choose a lead hypothesis, language, scored baselines, and fallback architectures. Send approvals by R+5d so response latency does not consume the entire week.
8. Confirm the track and all required choices on Discord by W. Preserve evidence of confirmation and judge baseline approvals.

Track is binding once confirmed. Lead part or P1 language changes require judge approval before M; language changes must preserve at least two teams per language. Baseline replacement requires a stronger eligible baseline and judge approval before F (PS pp. 3-4, 31).

### 3.2 P1 language decision

| Language | Raw hours | Transcribed hours | Decision consideration |
|---|---:|---:|---|
| Bhojpuri | 490 | 27 | More seed transcripts; still test dialect fidelity and native support |
| Chhattisgarhi | 407 | 18 | Viable if team has linguistic coverage and clean seed yield |
| Magahi | 111 | 6.5 | Smaller download/processing opportunity; weak seeds and Hindi contamination risk |
| Maithili | 466 | 21 | Large pool; PS warns some labelled clips are closer to Hindi |

Figures are PS p. 7, not independently measured current dataset totals. Each language config is approximately 12-56 GB; do not equate hours with usable training hours.

**Plan decision weights:** native expertise 30%, seed quality 25%, prototype language discrimination 20%, model adaptation feasibility 15%, access/storage 10%. QA p. 2 states there is no minimum pool size or fallback. The earlier internal two-team feasibility gate is removed. Record small-pool/speaker-draw risk and source-target language distance; discuss them in the report. Organizers will consider language distance, but have supplied no numerical adjustment or guaranteed fallback score.

Sample at least 50-100 clips per candidate automatically across speakers/districts, inspect available transcripts and acoustic statistics, and record the usable fraction. Team linguistic inspection is developmental analysis, not official listening-score evidence. Use only pool speech for the selected language's training.

### 3.3 Lead-part choice

| Lead | Credible hypothesis | Main advantage | Main risk |
|---|---|---|---|
| P1 | Diversity-aware confidence filtering improves training utility at equal training steps | Precision and downstream causality in one study | ASR consensus can preserve shared errors; data starvation |
| P2 | Language-aware conditioning preserves identity without importing source-language pronunciation | Central shared model improvement | Training cost and difficult identity/pronunciation tradeoff |
| P3 | A small trained contextual frontend plus constrained fact expansion improves bilingual reading with lower latency | Clear ablations and directly audible failures | Can become an ordinary rules wrapper if learned contribution is weak |
| P4 | Acoustic contrast evidence improves pronunciation judgments across unseen synthesis systems | Strong phonetic research and lower full-TTS training burden | Human-label quality and cross-system generalization |

**Provisional default:** P3 if the team has strong text/linguistic engineering and a workable P2 backbone. This is a feasibility choice, not a claim that it earns more points. Example commitment: “We test whether a trained context-aware bilingual normalizer with constrained number/ID expansion improves factual reading and code-switch continuity over the prescribed prompted LLM, at lower end-to-end latency.”

By R+4d produce a one-page hypothesis card: closest prior approach, precise difference, expected mechanism, measurable failure condition, required controls, permitted data, and maximum experiment budget. Novelty requires literature inspection, not merely combining named models.

QA p. 1 confirms that improving a baseline is valid; a new architecture is not required. Correctness, a defensible contribution and controlled evidence determine the research plan. Provide a quality/cost Pareto analysis for each model, including supporting models, following the clarification log.

### 3.4 Baseline eligibility

P1 and P3 baselines are prescribed. P2 and P4 require evidence-based selection and judge approval.

- P2: public code/weights released before PS; at most 30-second cloning; Hindi, Tamil, English. If none qualifies, judges approve the closest one. A missing language is not self-authorized.
- P4: existing public evaluator for each criterion; it must ultimately return all required fields including minimal-pair predictions. Obtain approval for any wrapper or combination needed for word identification.
- Record repository, exact revision, license, release-date evidence, input requirements, three-language smoke-test outputs, hardware cost, and approval.

The [IndicF5 model card](https://huggingface.co/ai4bharat/IndicF5) lists Hindi and Tamil among 11 Indian languages but does **not** list English; it also needs reference audio and its transcript. BD's claim of fully established Hindi/Tamil/Indian-English baseline eligibility is not supported by that card. The [XTTS-v2 card](https://huggingface.co/coqui/XTTS-v2) likewise needs a language-support and license audit. Treat both as candidates, not approved defaults. Current repository availability does not establish release before R.

**Exit gate:** no unowned required part; approved or actively pending baseline record; available P1 pool and language expertise; one credible research hypothesis; provisional schedule fits measured compute.

## 4. Phase 1: reproducible baseline foundation

### 4.1 Repository and artifact contracts

The following layout and CLI are **proposed implementation contracts**, not existing code or organizer-mandated paths:

```text
configs/                 # immutable experiment configurations
src/part1/ src/part2/ src/part3/ src/part4/
src/evaluation/          # selection, metrics, bootstrap, score levels
schemas/                 # CSV/JSON schema validators
tests/protocol/          # required protocol fixtures
manifests/               # source, split, training and output inventories
prompts/                 # exact Appendix C baseline prompt and trained-data prompts
experiments/             # run records, ablations, failure analysis
release/                 # staged official artifacts only
```

| Interface | Inputs | Outputs | Invariants |
|---|---|---|---|
| `part1 build` | Frozen pool IDs + pipeline config | Final candidate training manifest | Stable IDs, exact audio provenance, no duplicates |
| `part1 baseline` | Original pool transcripts/audio | Prescribed baseline manifest | No discretionary cleanup |
| `part2 synthesize` | Text, target language, enrollment audio, frozen config | WAV + run record | Enrollment <=30s; no answer audio |
| `part3 synthesize` | Raw reply, pair, enrollment | WAV + intermediate text log | Same voice system lineage; learned weights logged |
| `part4 score` | PS manifest CSV | PS score CSV | Every criterion/item present; valid word prediction |
| `evaluate` | Locked outputs + released answers | Per-item evidence, aggregates, CI, levels | No generation performed here |
| `release validate` | Staged package | Coverage, hash, format report | Reject duplicates/missing IDs |

Use UTF-8 data files, stable ASCII IDs, explicit language tags, relative portable paths, and content hashes. Freeze schemas before separate owners build adapters. File names must not reveal hidden answer information.

### 4.2 Keep five checkpoint roles distinct

1. **Final voice system:** P2/P3 inference system.
2. **P1 voice-gain baseline:** same complete training recipe as the final system, with only P1 training data changed.
3. **P2 scored baseline:** strongest eligible judge-approved public clone.
4. **P3 pre-training voice checkpoint:** final system before any P3 weight updates, paired with the prescribed Sarvam frontend.
5. **P4 scored evaluator(s):** approved public evaluators.

They are not interchangeable. A change to P2 after constructing the P1 voice-gain control may require retraining the control. A change to P3 voice weights requires preserving the pre-P3 checkpoint. Plan this lineage before training.

### 4.3 Dataset boundaries

Maintain separate training, tuning, internal holdout, contributed-test, and official-evaluation namespaces. Disjointness checks operate on audio hashes, speaker identifiers, text identity, and source ancestry.

- Contributed sentences and recorded test speakers are withheld from model training and tuning.
- Published evaluation answers never become runtime inputs.
- For P1, training speech in the selected language comes only from the pinned Vaani pool. Other-language speech and permitted pre-PS checkpoints are allowed (PS p. 8).
- Public model pretraining may overlap a pool; disclose known provenance rather than claiming all pretrained systems are uncontaminated.
- P3 generated training data must obey its open-model and size restrictions across upstream generation steps.
- Keep signed forms in restricted team storage, separate from submission archives.

### 4.4 Baseline smoke tests and metric fixtures

Run at least: one P1 manifest build; all six cross-language enrollment-to-target directions among Hindi/Tamil/English; selected-language synthesis from each enrollment language; 10 replies per P3 language pair; and P4 scores including every criterion and target/contrast/unclear cases.

These are operational checks, not adequately powered research results. Save input hashes, intermediate outputs, timing, environment, model hashes, seed, exit code, and output hashes.

Build meaningful tests for:

- PS p. 45 bootstrap fixture: seed 123, `facts_and_names`, replicate 1, n=10 gives indices **0, 8, 1** for draws 0, 1, 2.
- UTF-8 sorting, pooled IDs, one-based replicate and zero-based draw counters.
- Lower-is-better CER level direction; exact-zero CI endpoints; ceiling already no better than baseline.
- Independent P1 precision resampling rather than fake pairing.
- P4 constant vectors, strict preference filters, ties, missing outputs and absent qualifying data.
- Transcript cleanup preserving words between markup tags while removing curly-brace contents.
- Missing output causes whole-part failure rather than averaging over surviving items.

**Exit gate:** every scored baseline can run from a clean command; metric test fixtures pass; initial `results.csv` contains measured values, not placeholders described as scores; bottlenecks and expected training/runtime cost are documented.

## 5. Phase 2: contributed test sets and mid-term

### 5.1 Recording workflow

1. Assign a coordinator and language reviewers. Identify adult speakers and explain Appendix D before recording. Speakers outside the eight-member roster are expressly allowed (QA p. 1); consent and speaker eligibility still apply.
2. Fill the exact Appendix D template, including organizer deletion date when known. Resolve that missing date before finalizing forms.
3. Obtain signature before recording. Use only consented voices for event cloning/demo.
4. Record in a quiet room without music or other voices; mono WAV, >=16 kHz, >=16-bit samples.
5. Check duration, clipping, channel count, text correspondence, room noise, file integrity, speaker ID, and split assignment.
6. Record retakes during contribution preparation when needed, log selection, and freeze contributed files at submission. This does not authorize selecting among multiple official model generations.
7. Exclude personal information and institute-identifying text/metadata.
8. Keep a consent inventory and withdrawal/deletion process; signed forms stay out of `test_set.zip`.

Official evaluation listeners are recruited and managed by organizers (PS pp. 29-30). Any internal perceptual development study is separate, never presented as official results, and its permissibility/scope should be clarified if recruiting external raters. Team QA does not substitute for organizer annotation.

### 5.2 Required contribution inventory

| Part | Exact obligation | Plan for useful coverage | QA deadline |
|---|---|---|---|
| P1 | 100 original Devanagari sentences, 5-20 words, `inputs/sentences.csv` with `sentence_id,text` | Everyday themes, varied grammar/phonemes, no copied public/Vaani text; no sharing | M-4d |
| P2 | 3 consenting multilingual speakers absent from public datasets; enrollment Hindi/Tamil/English respectively; each 10 references in each other language | 3 enrollment clips, 60 reference recordings; source-target balance; original 5-20-word everyday sentences | M-4d |
| P3 | 50 replies per language pair, <=40 words; every reply has >=1 fact/ID/name; accepted readings; name references; full-reply recordings | 100 reply recordings plus a recording for every included name; coverage matrix below | M-4d |
| P4 | 100-150 clips per language, <=20s; >=3 TTS systems plus humans; >=20 minimal-pair items per language | Plan 144 clips/language with repeated text across 4 sources and 30-40 minimal-pair items if valid | M-4d |

P2 enrollment recordings are 10-30s; reference audio belongs to `answers/`, enrollment and reference sentence text to `inputs/`. P3 raw replies belong to `inputs/`; accepted readings, name and full-reply reference audio belong to `answers/`. P4 all required audio including speaker references belongs to `inputs/`; `system_id`, `text_id`, ratings and heard-word labels belong to `answers/` (PS pp. 8-9, 12, 16, 18-20, 28).

**QA recording clarifications:** accented reference recordings are acceptable (p. 1); do not reject them solely for accent or alter their measured pronunciation ceilings. Speakers 2 and 3 may reuse Speaker 1's ten reference sentences where applicable to their language sets (p. 2). Text reuse does not reduce the required separate speaker/language recordings or permit audio reuse. Preserve original-text and split rules.

### 5.3 P3 coverage design

Plan 10 primary examples per category per language pair: amounts, dates/times, IDs, names, and compositional mixtures. Categories may overlap; keep the total exactly 50 per pair. Balance domains such as travel, banking, public services and appointments without introducing personal data.

Include:

- Lakh/crore and decimals/fractions; currency before/after number.
- Ordinal/cardinal dates and natural time expressions.
- Letter/digit mixtures, repeated zeros, UPI `@` and `.`, phone/PNR/vehicle forms.
- Hindi-English homographs and Tamil-English suffix attachment.
- Names with multiple plausible romanizations, each tied to accepted reference audio.
- Longer replies with multiple switches without exceeding 40 words.

List accepted readings under Appendix B, not a single preferred phrasing. Amounts must not change scale; punctuation is not spoken literally; every ID character must be read in order. Names are judged acoustically, not by spelling. Avoid malformed “trick” items that are impossible to interpret.

QA p. 2 accepts phone-number readings such as “double nine” and “triple five.” Validate their expanded digit sequence and order; include them in accepted readings and development fixtures. Do not reject them merely for compressing repeated digits into a spoken phrase, or automatically generalize this permission to other identifier types.

### 5.4 P4 coverage construction

A practical design is 36 text conditions rendered by three TTS systems and a human: 144 clips/language. It must actually satisfy duration, reference consistency and minimal-pair counts; the grid alone does not prove that.

QA p. 2 permits a commercial API as one of the three TTS sources, with report attribution. Save provider/model/version where available, settings/date and actual rendered audio. This permission concerns contributed P4 clips, not submitted systems or P3 training-data generators. Attribute providers while preserving team anonymity.

The same page says individual minimal-pair occurrences can count even when sentences repeat across systems, but explicitly asks teams to double-check this loosely worded answer. Track occurrences, unique sentences and contrast diversity separately. Prefer diverse surplus items; confirm QA-18 before relying on repeated sentences to meet the minimum. Human-agreement and ranking coverage thresholds remain unchanged.

Use matched texts and identical target-speaker reference audio for similarity comparisons. Include good, middling and imperfect clips so human ratings can vary. Avoid treating source system identity as the label; imperfect humans and good synthetic clips should remain possible.

Organizer annotation supplies two independent 1-5 ratings per criterion and heard-word judgments. Required metadata:

```text
answers/clip_metadata.csv: clip_id,system_id,text_id
answers/ratings.csv: clip_id,criterion,rater_id,rating
answers/heard_words.csv: clip_id,rater_id,heard_word
```

Do not fabricate organizer labels to populate unavailable files. Validate locally available structure and track annotation status.

After feedback, each criterion/language needs >=30 usable varying-rating clips for agreement; each language needs >=10 agreed minimal-pair items; each criterion/language needs >=10 usable ranking pairs. These counts depend on human judgments, not merely submitted counts. Repair by Q, internally Q-1d. Keep the revised contribution out of training.

QA p. 3 gives no formal dispute procedure for errors or poor contributions from other teams. Maintain an objective issue log (item ID, defect, evidence, impact, requested action) and an authorized escalation owner. Do not remove another team's items, edit references/ceilings or change frozen outputs without official direction. This differs from prescribed repair of the team's own contributed set.

### 5.5 Mid-term package and report

Exactly `report.pdf`, `results.csv`, `test_set.zip` at this milestone. Report <=6 pages plus references (PS p. 37).

Proposed six-page allocation: 0.75 problem/hypothesis, 0.75 prior work, 1.25 system and baseline definitions, 1.25 experiments/early results, 1 failure analysis, 1 evaluation design/revised plan. Adapt to actual evidence, not aesthetic symmetry.

`results.csv` should include part, measure, split, system, checkpoint hash, number of examples, value, units, direction, baseline, and CI when available. Label surrogate metrics as development diagnostics. Explain missing human official measures as pending rather than inserting estimated values.

**Exit gate:** another team member can unpack the test archive and validate counts/splits/durations; all baseline numbers are traceable; hard-case coverage is explained; the revised plan cites observed failures.

## 6. Phase 3A: Part 1 data pipeline

### 6.1 Source and immutable baseline

Use `ARTPARK-IISc/Vaani`, config `audio/<Language>`, revision:

```text
9e6ed4f94f7060e633cbc500480623ae7521522c
```

PS states CC-BY-4.0 and access request requirement. Preserve source IDs, original audio bytes and source transcripts.

Construct `baseline_pipeline_manifest.csv` exactly (PS p. 9):

1. Start with every pool clip with a non-empty transcript.
2. Drop any transcript containing `[unintelligible]`, `[inaudible]`, or `<UNKNOWN_SEGMENT>`, case-insensitive.
3. Remove all other angle/square-bracket tags, keeping words between paired tags.
4. Delete text in curly braces.
5. Delete `--`, collapse whitespace, drop transcripts now empty.
6. Keep each remaining clip once with original audio.

Do not denoise baseline audio, fix spelling, transliterate, normalize punctuation beyond this recipe, filter language, or choose a subset. Tests should cover paired tags, mixed-case rejection tags, braces, empty results, and duplicate source audio.

**Orthography and evaluation (QA p. 2):** define and version a transcription/orthography guide or cite published practice. Document variant spellings, dialect forms and loan words; use native words in native scripts, with English switches in Latin. For the offered P1 languages, the native-script path is Devanagari. Only spoken words count toward text correctness; noise tags are excluded from that text judgment. Keep tags separately as metadata where useful. This neither permits wrong/missing words nor removes the clean-audio condition. Apply the guide to candidate data and evaluation documentation; the prescribed baseline cleanup remains exact and unchanged.

Proposed manifest column names are `pair_id,transcript,audio_path,audio_sha256`; PS prescribes these contents but not all column spellings. Confirm any organizer parser convention. Sort by `pair_id`. The final pipeline manifest is exactly the P1 training data of the final model, not a cleaner reporting-only subset.

### 6.2 Pipeline implementation steps

1. **Inventory:** decode every candidate, log duration/rate/channels, checksum original bytes, identify corrupt files, and map speaker/district when available.
2. **Deduplicate:** detect repeated bytes and source ancestry; optionally fingerprint decoded audio. Different filenames do not create different examples.
3. **Language screening:** estimate target-language versus Hindi likelihood using eligible checkpoints or a model trained on permitted data. Validate against dialectal and code-mixed cases; mixed Hindi/English words alone do not invalidate target-language speech.
4. **Acoustic screening:** measure clipping, speech fraction, noise, overlapping voices, truncated starts/ends and silence. Prefer rejection over destructive enhancement when adequate material remains.
5. **Segmentation:** initially retain original clips; evaluate segmentation only if it improves alignment and clarify the non-overlap interpretation of “no repeated audio” with judges.
6. **Transcription:** start from an eligible pretrained ASR model; adapt on the cleaned pool transcripts with held-out speakers; compare an independent ASR family if affordable.
7. **Alignment:** align transcript to audio; flag implausible timing, missing speech, and unaligned words. Check the aligner supports the selected language/phonemes.
8. **Confidence score:** combine calibrated language, acoustic, transcription and alignment evidence. Log each feature and rejection reason.
9. **Diversity selection:** impose speaker/text/phoneme diversity checks so the highest-confidence subset is not only a few repetitive voices.
10. **Threshold sweep:** train matched small adaptation runs on 3 quality-yield operating points. Select using predeclared development criteria combining quality, coverage and voice utility.
11. **Finalize:** materialize exact selected audio, transcripts and source transformations; hash/sort the manifest; train final P2 and the matched baseline.

Do not adopt BD's numerical confidence thresholds or demand 0% ASR disagreement without validation. Agreement can reflect the same hallucination; strict consensus can eliminate rare words and genuine dialect. More clean hours are not automatically better than diversity, and fewer pairs do not guarantee better downstream speech.

### 6.3 Alternatives and tradeoffs

| Decision | Default plan | Alternative | Choose alternative when |
|---|---|---|---|
| Cleaning | Filter severe noise; preserve mild conversational variation | Denoise then transcribe/train | Controlled evidence shows net benefit without consonant/timbre damage |
| ASR | One adapted model plus inexpensive checks | Multi-family consensus | Extra precision exceeds lost yield and compute cost |
| Selection | Quality score with diversity constraints | Pure threshold/top-k | Small data budget demands simplicity and diversity loss is measured |
| Weighting | Hard-filter manifest | Quality-weighted sampling within manifest | Lower-confidence included pairs remain defensible under random precision sampling |
| Language | Native-aware target/Hindi discrimination | General multilingual LID alone | General LID is demonstrably calibrated on this pool |

### 6.4 Required voice-gain control

Both branches have identical starting checkpoint, other data, seeds, hyperparameters, training steps, checkpoint selection, inference settings and later training. **Only the P1 manifest differs.**

Use equal optimizer-step schedules, not equal epochs over differently sized datasets. Preserve identical code and sampling-policy configuration except the permitted manifest swap; report resulting exposure/hours. If P3 later updates voice weights, apply that same later procedure to both branches.

Save a machine-readable configuration diff showing only the allowed change. Do not compare your full final system against an old weak baseline with different tuning.

### 6.5 Experiments and acceptance

Required comparisons: prescribed baseline manifest versus full pipeline, with matched voice training. Research ablations: remove LID, remove confidence/alignment gate, remove diversity selection; choose the subset needed to explain the lead mechanism.

Report retained pairs/hours, rejection breakdown, speaker/district coverage, confidence calibration, transcription error categories, and downstream cloned intelligibility/identity. Quantity is explanatory, not an official scoring measure.

**Exit:** both manifests exist with no repeated audio; exact final training membership is traceable; two matched voice branches work; every pipeline stage is automated; the precision-versus-utility tradeoff has evidence. Freeze candidate manifests by F-7d.

## 7. Phase 3B: Part 2 voice cloning

### 7.1 Implementation sequence

1. Build a reproducible enrollment loader: validate duration, channel/rate; apply one frozen preprocessing policy. Never access target reference recordings at inference.
2. If the backbone needs enrollment transcript, derive it from permitted input audio using a frozen ASR path; include that component in the system, hashes and latency. Confirm input assumptions with judges.
3. Test all six cross-language directions among Hindi/Tamil/English. Add selected-language targets from all three enrollment languages.
4. Establish a language/script representation accepted by the backbone. Introduce phonemes only if the model can learn/use them; changing text to IPA is not a drop-in fix for an incompatible tokenizer.
5. Train selected-language adaptation using P1 data and permitted other-language data; create the matched P1 control concurrently.
6. Implement one focused identity/pronunciation intervention: speaker conditioning, language-conditioned adapter, or conversion stage.
7. Measure identity and intelligibility together, including low-quality/short enrollment and unfamiliar speakers. Check naturalness qualitatively during permitted development QA.
8. Preserve the candidate before P3 training, then integrate the P3 path.

**Enrollment adaptation is allowed (QA p. 2).** The method must be frozen and demonstrate cloning of new speakers. Follow the conservative [adaptation contract](Organizer_Clarifications_Log.md#4-enrollment-adaptation-implementation-contract): freeze starts, trainable mask/adapter, optimizer, steps, seeds and preprocessing before inputs; use only the supplied <=30-second enrollment and permitted derived inputs; reset state per unseen speaker and log any fixed per-speaker cache. No hidden references, output-selected stopping, manual per-speaker tuning or best-of-many synthesis. Include adaptation latency/GPU-hours; use the same recipe in both P1 data branches. Compare against no adaptation on held-out speakers. More expansive online-learning behavior needs a targeted ruling.

### 7.2 Architectural options

| Option | Benefits | Costs/failure modes | Evidence required |
|---|---|---|---|
| Direct multilingual cloning with adapters | Single synthesis path; reusable across parts | Language coverage, data need, accent/identity entanglement | With/without adapter, all target languages |
| Native TTS followed by voice conversion | Separates pronunciation and timbre; may rescue language support | Conversion can distort consonants, rhythm or naturalness; extra latency | Before/after conversion, intelligibility and identity together |
| Speaker-language disentanglement | Clear research hypothesis | Adversarial loss may discard useful identity; harder tuning | Sweep loss strength, speaker/language probes, controlled synthesis |
| Frozen backbone plus modest conditioning update | Low operational risk | May not adapt the P1 language sufficiently | Actual selected-language output quality and matched data control |
| Fixed enrollment-adaptation procedure, such as LoRA | QA-allowed; may improve unseen-speaker identity | Added latency, 30-second overfitting and state leakage | Same backbone with/without adaptation; reset/replay checks |

Do not optimize only against the official WavLM embedding. Use a separate development speaker representation or qualitative identity checks to reveal metric-specific artifacts. “Above human reference similarity” is an allowed scoring possibility, not proof of human-level voice cloning.

### 7.3 Development matrix and error analysis

Maintain speaker-disjoint tuning and internal holdout sets. Record enrollment language, target language, duration bucket, phonetic category, speaking rate, and enrollment noise. Report per-target-language official metrics and source-to-target diagnostics.

Failures to classify: identity drift, source-accent transfer, dropped/repeated words, wrong language, breath/noise copying, long pauses, tonal flattening, names, and P1-language Hindi substitution.

Proposed acceptance before F-14d:

- Every direction emits a valid waveform.
- No hidden answer dependency.
- Fixed baseline and proposed system run on the same items.
- A predeclared intelligibility guardrail is met before promoting a similarity-focused change.
- The P1 training substitution is the only difference in the voice-gain control.

Guardrail values are chosen from actual baseline measurements in Phase 1; they are not fabricated here. A failure to beat the baseline is a reportable research outcome, not a reason to alter official settings.

## 8. Phase 3C: Part 3 learned reading

### 8.1 Exact baseline

Use `sarvamai/sarvam-m` revision:

```text
01534a53c46f2788e392dbb3d994e0fa8f04d3fd
```

At least 4-bit precision. Freeze model and tokenizer revisions and chat template. Appendix C is the sole user message, with `{reply}` replaced by raw input; no system message; thinking off; greedy decoding, temperature 0, one beam, no repetition penalty, at most 1,024 new tokens. Pass only newly generated text with special tokens removed unchanged to the baseline voice system (PS pp. 14-15, 47).

Copy the prompt from the rendered PS, checking punctuation/line wrapping manually; PDF extraction contains typographic spacing artifacts. Save it in `code.zip`, hash it, and test the constructed conversation. Do not “improve” its wording or normalize its generated text before TTS.

The baseline voice checkpoint is the final voice model before P3 training. If P3 trains only a frontend, it may be the same voice checkpoint as final. The [Sarvam model card](https://huggingface.co/sarvamai/sarvam-m) documents thinking-mode configuration; the pinned PS settings govern the scored run.

### 8.2 Proposed learned frontend

1. Parse raw text into spans without losing characters or order.
2. A trained contextual component predicts language and span type: ordinary words, names, numeric expressions, IDs and mixed suffixes.
3. Constrained expansion preserves numeric value, scale, ID character order and punctuation semantics.
4. A trained rewrite/transliteration component resolves ambiguous ordinary words and produces the script/representation supported by the voice model.
5. Verify meaning-sensitive invariants before synthesis using a deterministic frozen check; unresolved inputs follow a predeclared inference path, not manual editing.
6. Synthesize through the same P2 voice system with one enrollment embedding/prompt across the reply.
7. Log span labels, expansions, frontend text, voice checkpoint and timing for diagnosis.

Rules can assist, but trained weights must contribute demonstrably. A static rule engine with a trained component that does nothing useful will not substantiate the research claim.

### 8.3 Data construction and split design

- Use permitted transliteration/code-mixing resources mentioned by PS (Dakshina, Aksharantar, LinCE, GLUECoS), after checking actual license and task relevance.
- Generate synthetic agent text/labels only with open models; every LLM used for P3 training-data generation must be <=24B parameters. Freeze generator checkpoint, prompts and settings.
- QA p. 1 answers the compound total/active-parameter and model-combination question only with “It doesn't matter.” It supplies no precise replacement limit. Conservatively use <=24B total parameters per generating LLM and log total/active counts and combinations; seek a targeted ruling only if the design relies on a broader reading (QA-04). Do not silently treat this as unlimited-model permission.
- Trace multi-stage generation. Do not indirectly feed P3 labels produced by a larger/closed teacher through another model.
- Separate template families, name lists, number formats and domains between training and holdout. Random sentence splits alone may leak template structure.
- Include ambiguous Hindi words, Tamil suffix attachment, numbers with zeros, mixed IDs, inflected names, and long switch sequences.
- Validate facts by deterministic semantic checks; review a stratified training sample for language errors. Do not use contributed or official answer readings as training labels.
- Track source and synthetic hours/text counts in provenance records.

### 8.4 Required ablations

| Experiment | Fixed elements | What it answers |
|---|---|---|
| Prescribed Sarvam baseline | Approved settings and pre-P3 voice checkpoint | Official comparison |
| Rules only | Same voice/data evaluation items | How much comes from deterministic expansion |
| Learned only | Same voice, learned training budget | How much comes from learned context |
| Learned + rules | Same voice | Interaction and complete method |
| Streaming lookahead variants, if claimed | Same model/data/hardware | Accuracy/latency tradeoff |
| Voice-weight update on/off, if used | Same frontend and starting model | Effect beyond frontend rewriting |

If the model changes the voice backbone, disentangle frontend and acoustic adaptation in controlled runs. Do not attribute improvements from a stronger voice checkpoint solely to text normalization.

### 8.5 Optional streaming branch

Start after full-sentence factual reading is reliable. Evaluate fixed lookahead budgets such as 0/3/8 words and full sentence; these are experiment choices, not requirements. Measure time to first audio and full latency for the **complete** system versus complete LLM+voice baseline on identical hardware, batch, inputs and enrollment caching policy.

Report cold/warm starts, p50/p95, model sizes, precision, batch size, tokens/second, real-time factor, memory, and reading errors. Lower frontend time alone is insufficient if the TTS path waits for the whole sentence. Speed earns novelty consideration only if results are not clearly worse (PS p. 15).

### 8.6 Acceptance and stop rules

Facts/names are worth 3 points; conjunctive mixed-language reading is worth 2. A reply passes the latter only if language sounds, speaker continuity and naturalness all pass. Their probabilities are not independent; do not multiply marginal pass rates as an exact score.

Promote changes only after checking wrong-digit rate, scale errors, names, homographs and switch-boundary artifacts on the held-out categories. Drop optional word repair, formal-to-spoken conversion and streaming if they threaten required output coverage or the controlled study.

**Exit:** trained checkpoint exists; its gain is isolated; exact baseline is preserved; all raw reply forms are accepted; no number/ID mutation goes unnoticed in development QA; final runtime is frozen before inputs.

## 9. Phase 3D: Part 4 evaluator

### 9.1 Required interface

Input CSV:

```text
clip_id,audio_path,language,text,reference_audio_path,target_word,contrast
```

Output CSV:

```text
clip_id,criterion,score,predicted_word
```

Criteria: `naturalness`, `pronunciation`, `speaker_similarity`. One row per clip/criterion. On minimal-pair items return the actual `target_word`, actual `contrast`, or `unclear`. Do not return literal `"target_word"` or `"contrast"`. Confirm row-placement conventions for `predicted_word` if the organizer requires one specific criterion row; internally ensure every minimal-pair item has one consistent prediction across its rows.

No criterion may depend on answer-side `system_id`, `text_id`, ratings or heard-word labels. Reference audio for speaker similarity is a permitted input.

### 9.2 Implementation plan

1. Wrap approved public evaluators to provide a complete baseline with identical input/output semantics.
2. Build a naturalness estimator using acoustic representations and a calibrated head. Keep its target distinct from pronunciation.
3. Build a speaker similarity path using enrollment/reference audio and a separately calibrated similarity head.
4. Build pronunciation evidence at word/phoneme level: align competing hypotheses, compare acoustic support and duration/voicing evidence, calibrate uncertainty.
5. For each minimal pair evaluate both candidate words without letting the intended transcript predetermine the answer.
6. Add `unclear` when acoustic evidence is insufficient, using a threshold calibrated on development data.
7. Evaluate generalization to an unseen TTS source, unseen speakers and unseen text.
8. Connect the evaluator to P2/P3 diagnostics, while avoiding evaluation leakage through shared test examples.

### 9.3 Phonetic coverage and alternatives

Use native review to choose language-appropriate contrasts: aspiration, dental/retroflex, gemination, vowel length, nasalization where relevant. Do not mechanically assume every contrast is phonemic in both Hindi and Tamil.

| Route | Advantage | Limitation |
|---|---|---|
| ASR decoded transcript | Cheap diagnostic | Language model can repair the very error being measured |
| Acoustic likelihood/CTC comparison | Tests competing sounds more directly | Alignment and acoustic model may still be language-biased |
| Dedicated minimal-pair classifier | Can target difficult contrasts | Needs representative examples; risks lexical memorization |
| Self-supervised audio representation + heads | Shares acoustic compute across criteria | Can learn source-system shortcuts |
| Multiple evaluator ensemble | Complementary errors | Higher cost; calibration and explanation become harder |

A continuous P4 score is permissible and useful; do not add arbitrary epsilon based on IDs to avoid ties. If a secondary acoustic feature is scientifically justified, include and ablate it as part of the frozen method.

### 9.4 Controlled study

Required: full evaluator versus same evaluator with contribution removed/replaced by a simple alternative, on the same held-out audio. Also compare the approved public baseline.

Suggested ablations: no phonetic contrast head, no uncertainty calibration, no language conditioning, single versus combined speaker representation. Report each criterion/language separately and leave-one-system-out behavior. Examine examples where ASR says the intended text but the acoustic contrast prediction is wrong or uncertain.

**Exit:** finite scores for every criterion/item; exact valid word labels; no metadata leakage; all Part 4 score rules tested; evidence explains which criterion improved and which did not.

## 10. Phase 4: controlled research and integration

### 10.1 Research evidence packet

Every experiment record contains:

```text
experiment_id; hypothesis; contribution switch; parent checkpoint hashes;
source/split/manifest hashes; training and inference config; seed;
GPU type/count/hours; selection rule; per-item outputs;
metrics and CI; error slices; decision; limitations.
```

Before running, state what would falsify the hypothesis. Avoid inventing a new explanation after every failed result without logging the change.

Minimum research packet:

- P1 data-only matched training comparison.
- P2 same starting system with/without identity/pronunciation intervention.
- P3 prescribed baseline plus controlled learned-contribution removal.
- P4 contribution removal on the same audio.
- Lead-part ablations that isolate the proposed mechanism.
- Per-model quality/cost Pareto analysis requested in QA p. 1: measured operating points, uncertainty, attributable cost and dominated/nondominated points. Keep fixed baselines at prescribed settings; the frontier supplements matched controls.
- Error analysis by language, source/target direction, input category and source system.
- Training-seed variability for the main lead comparison where budget permits; official bootstrap CIs do not measure training-seed uncertainty.

Use a predeclared seed set for research repetitions and disclose all runs. Do not select the best seed using final test results.

### 10.2 Integration order

1. Freeze P1 candidate membership sufficiently early to train both data branches.
2. Complete P2 adaptations and verify the P1 control matches every later procedure.
3. Snapshot pre-P3 checkpoint.
4. Attach/train P3; rerun the same downstream training on the P1 control if relevant.
5. Run P4 on development P2/P3 outputs for diagnostics.
6. Re-run all baseline/current coverage checks after any shared component change.
7. Select final candidate using development rules by F-7d and record why.

A tokenizer, sample-rate conversion, enrollment preprocessing or common vocoder change is a system change. It can invalidate older comparisons even if “model weights” did not change.

### 10.3 Internal score planning

For higher-is-better measures, level-4 point threshold is `b + 0.5*(c-b)` plus a clearly favorable CI. For CER the same equation decreases the target. Example only: b=0.70, c=0.94 gives x>=0.82 for the gap threshold; a CI including zero still gives level 1.

Preference measures with b=0.5 and c=1 require x>=0.75 plus significant improvement for level 4. Near a threshold, retain a margin for evaluation shift; do not assume a local g=0.51 will transfer.

### 10.4 Team-designed evaluation metrics

PS p. 2 expects teams to create their own evaluation metrics. The mandatory metrics remain the official scoring basis; the following **proposed diagnostic suite** adds information they do not expose. Implement at least one mechanism-relevant metric for the lead part, validate what it measures, and report it alongside official results.

| Diagnostic | Definition | What it reveals | Limitation / validation |
|---|---|---|---|
| Data utility per retained hour | At fixed training steps, plot downstream development improvement versus retained P1 hours; report the curve, not only its slope | Whether quality filtering buys useful adaptation rather than only a cleaner sample | Hours, diversity and repeated exposure interact; show equal-step and, optionally, equal-exposure studies |
| Language retention coverage | Fraction of predeclared speaker/district/phoneme strata represented in the retained manifest; list counts and unsupported strata | Whether high precision comes from discarding genuine linguistic diversity | Phoneme estimates depend on transcript quality; do not infer correctness from coverage alone |
| Fact preservation rate | Correctly preserved semantic fields / all labelled fields on a private bilingual text-development set; compare values, scale, date/time meaning and ordered ID characters | Frontend semantic errors before acoustic synthesis | Passing text does not prove speech correctness; pair with final speech error analysis |
| Full-reply semantic success | Fraction of development replies with every fact/name correct, reported alongside per-field accuracy | Catastrophic one-error-per-call failures hidden by average fact scores | Names require an appropriate reference; do not reuse contributed/official answers for tuning |
| Switch-boundary continuity gap | Average adjacent-window speaker-embedding cosine at language switches minus cosine at matched non-switch boundaries within the same utterances | Identity/quality discontinuity localized to switches | Windows must contain sufficient speech; phonetics affects embeddings; report missing windows and compare with human examples where permitted |
| Contrast sensitivity | For a held-out minimal-pair class, accuracy and confusion matrix among target, contrast and unclear, macro-averaged across contrast classes | Whether an evaluator catches rare phonetic distinctions rather than majority easy words | Requires reliable labels; report class sizes and native-language appropriateness |
| Confidence calibration error | Bin predicted word-correctness confidence on separate labelled development data; sum bin-frequency-weighted absolute confidence minus accuracy | Whether confidence thresholds correspond to actual reliability | Bin choice and small samples affect estimate; show reliability plot and counts |

Define normalization, units, exclusions and aggregation before looking at results. A metric with no eligible items is unavailable, not perfect. For boundary continuity, use a speaker representation independent of the official similarity model when possible; compare multiple window sizes and disclose sensitivity. Do not turn the diagnostic into a new unofficial score.

Validate a proposed metric through a controlled perturbation: swap one ID digit, introduce a known language-switch identity change, or remove a minimal-pair cue in permitted development material. Check that it changes in the expected direction without claiming that synthetic perturbations fully represent real failures. Include one counterexample where the metric can be misleading.

### 10.5 Work-package handoff board

These deadlines refine the phase map. Assign a named owner and evidence link for each row. They are internal targets subject to the schedule-feasibility rule in Section 2.

| Work package | Prerequisite | Hard target | Acceptance evidence |
|---|---|---|---|
| T1-W01 source/approval inventory | Source reading and access | R+4d | Eligibility table, source hashes, question log |
| T1-W02 contracts and baseline smoke run | Candidate checkpoints | Earlier R+7d or M-10d | Valid outputs for every interface |
| T1-W03 exact P1 baseline manifest | Pinned pool access | M-10d | Cleanup fixtures and complete inventory |
| T1-W04 P2 direction matrix | Working clone | M-7d | All directions including P1 language attempted; failures logged |
| T1-W05 fixed P3 baseline | Sarvam + pre-P3 voice model | M-7d | Prompt/settings hash and paired reply outputs |
| T1-W06 P4 baseline contract | Approved evaluator choices | M-7d | Scores and word labels on schema fixtures |
| T1-W07 contribution package | Consent and recording recruitment | M-4d | Counts, durations, splits, metadata and original texts validated |
| T1-W08 first lead adaptation | Baselines and permissible train split | M-4d | Actual trained checkpoint and first controlled result |
| T1-W09 final P1 membership and matched voice runs | Quality-yield study | F-14d candidate; F-7d final | Manifest/train-membership equality and branch config diff |
| T1-W10 complete integrated candidate | Four component implementations | F-14d | End-to-end matrix; no part missing |
| T1-W11 lead ablations and custom metric validation | Candidate and controls | F-7d | Evidence table with failures and uncertainties |
| T1-W12 clean reproduction | Fixed candidate selection | F-5d | Independent setup/run report |
| T1-W13 freeze audit | Reproduction and recovery drill | F-1d | Complete hashes, commands and accessible weights |
| T1-W14 official complete output inventory | Released inputs and seed | Before O reserve begins | Expected IDs equal actual IDs for every variant |
| T1-W15 final archive/report audit | Locked outputs and released measurements | E-2d | Limits, hash identity, evidence and anonymity pass |

**Exit:** no scientific claim lacks an experiment ID; no important control is deferred until after freeze; a reader can distinguish observed improvement, uncertainty and negative findings.

## 11. Phase 5: freeze and rehearsal

### 11.1 Freeze manifest

`freeze.txt` must identify:

- Exact code commit.
- SHA-256 for every model checkpoint in system and scored baselines.
- Exact generation commands and seeds.
- Both complete P1 manifest hashes.
- P1 precision and voice-gain baseline identities.
- P3 pre-training voice checkpoint, fixed Sarvam revision and prompt/template/tokenizer.
- P4 baselines and evaluator checkpoints.

Plan also to record configuration, preprocessing, tokenizer/vocoder, environment lockfile and sharded-checkpoint index/file hashes. A repository revision string alone does not replace checkpoint byte hashes.

If using enrollment adaptation, freeze its full procedure and initial checkpoint; per-speaker adapters may be derived at inference under that procedure. Log enrollment hashes, actual updates and adapter hashes. Freeze does not prohibit this QA-allowed method, but prohibits changing the method in response to evaluation outcomes.

### 11.2 Clean-room rehearsal

At F-5d a second member starts in an empty environment:

1. Follow README only.
2. Download linked checkpoint files and verify hashes/access.
3. Reconstruct pinned dependencies.
4. Run each proposed reproduction command.
5. Run a synthetic evaluation-shaped batch without answer files mounted.
6. Check exact expected IDs versus outputs, archive readability, durations and CSV fields.
7. Interrupt and resume a worker, verifying the deterministic recovery policy.
8. Recompute metrics from the same saved outputs; require exact deterministic agreement where possible and explain remaining numerical differences.

The official re-score tolerance is 2% relative, not permission to aim for loose reproducibility. Near-zero values need an organizer interpretation; exact replay is the operational target.

### 11.3 Recovery policy

Never plan to generate several candidate audios and choose one, change seeds/temperature after inspecting outputs, manually edit audio, or pad missing cases with unrelated waveforms. BD's retry-with-new-seed advice conflicts with one-output rules.

Before F, establish atomic output writes, deterministic input seeds, fixed chunk/batch behavior, OOM prevention, and a logged policy for restarting interrupted jobs under identical commands. Clarify any retry/automatic repair semantics with organizers before use. A runtime algorithm must be frozen and declared. QA-allowed enrollment adaptation executes that frozen algorithm; it does not authorize post-input experimentation or output-dependent tuning.

**Exit:** freeze package internally signed by owner and independent reviewer at F-1d; all models accessible; all mandatory outputs producible within the estimated I-O window.

## 12. Phase 6: evaluation and outputs lock

### 12.1 At inputs release

1. Verify frozen artifact hashes before loading.
2. Save an immutable copy of released inputs and the seed.
3. Enumerate eligible candidates excluding own contributions; validate pooled IDs.
4. Run exact hash selection; archive selected IDs and hashes.
5. Derive expected output inventory for each part and each system/baseline before generation.
6. Generate once per input with frozen commands, saving logs and atomic files.
7. Generate P1 200-pair samples from each frozen manifest, or all if fewer; keep pipeline labels for scoring.
8. Do not inspect or use `answers/` to produce outputs.

### 12.2 Coverage matrix

| Part | Required generation/scoring population |
|---|---|
| P1 precision | 200 manifest pairs per branch, or all if smaller |
| P1 voice | Seed-selected 30 other-team sentences or available accepted remainder, same selected pooled speaker, both voice branches |
| P2 | **All** other-team reference-sentence/speaker items; 25/language is only the listening subsample |
| P3 | 25 other-team replies per pair, 50 total when available; selected speaker; system + prescribed baseline |
| P4 | All required other-team evaluation clips, all criteria, minimal-pair predictions; system + approved baseline |

Native listeners may reject unintelligible/non-language P1 sentences before generation, with reasons and next-in-hash-order replacement; use all if fewer than 30 remain (PS p. 9). Do not apply your own subjective replacement rule.

### 12.3 Lock procedure

Plan I-O budget as measured inference + validation + upload + reserve. Finish generation by `O - max(6h, 25% of the window)` when feasible; if the window is shorter, reserve a measured upload/validation interval rather than pretending six hours exists.

Validate expected/actual IDs, duplicates, file readability, finite values, valid CSV/JSON, audio hashes, and no answer leakage. Build `outputs.zip` once; calculate SHA-256; write `outputs_hash.txt`; upload both before O; retain byte-identical copies and receipt.

Do not recompress the final archive later. Even identical contents can produce different ZIP bytes.

### 12.4 After answers release

Run only scoring on locked outputs. Preserve raw per-item evidence, masks, listener aggregates when released, bootstrap replicate differences, point estimates, ceilings, levels and score totals. Organizer listening measures remain organizer-produced. Report errors honestly; if verification is flagged, respond within 24 hours (PS p. 30).

## 13. Phase 7: final submission and presentation

### 13.1 Exact artifact checklist

| File | Required content / limit |
|---|---|
| `report.pdf` | <=8 double-column pages excluding references + <=4-page appendix |
| `code.zip` | Frozen source, selection/bootstrap/scoring code, README setup, one command/part, pinned dependencies, model links matching hashes, unchanged P1 manifests, P3 baseline prompt |
| `outputs.zip` | Byte-identical to outputs-lock archive; all systems/baselines and sampled P1 pairs |
| `evaluation.zip` | Measurements, automatic evidence, additional comparisons with provider/version/date/settings if any |
| `data_manifest.csv` | Every source, license, hours used; generated-data provenance |
| `demo.mp4` | <=4 minutes; consenting cloned speaker in P1 language and mixed-language reply, each beside baseline; one remaining failure |
| `summary.md` | <=1 page; plain language: problem, built system, findings, concrete example |

PS pp. 38-40. Submit freeze/output-hash files at their specified milestones; do not add unrequested top-level end-term files. The specs in this folder are internal planning documents and must not be uploaded as extra final deliverables.

### 13.2 Final report evidence allocation

Suggested eight pages: 0.75 motivation/contributions, 0.75 prior work, 2 lead method and shared architecture, 1 data/baselines/protocol, 1.5 all-part results, 1 controlled ablations, 1 failures/limits/reproducibility. Put essential controlled comparisons and results for every part in the main report. Move implementation details, extra slices and optional work to the appendix.

Use tables containing x, b, c, CI, g, level and points. Never present a diagnostic measure as a scored measure. Explain losses and unavailable evaluation data.

Include per-model Pareto evidence, all consumed GPU-hours (failures/baselines/controls included), the orthography guide or citation, language-distance/draw limitations, and commercial P4 source attribution. QA p. 1 specifies all five judges for both tracks: the track lead resolves within-track ties; all five decide final cross-track ties. No objective scope/effort normalization is supplied. Explain process and generalizable learning as well as delivery (QA p. 3).

### 13.3 Presentation and demo

Plan a four-minute demo with a short problem example, baseline/final P1 voice comparison, baseline/final mixed reply, P4 localized diagnostic, and one failure. Use the same intended content and loudness-conscious playback; avoid cosmetic processing that changes submitted evaluation outputs.

For the live presentation, prepare answers to: Why this baseline? What is learned? What changed in the control? Why does the mechanism work? Where does it fail? What do the CIs establish? How does the pipeline avoid Hindi contamination? Could the evaluator be exploiting system identity? What did compute buy?

Anonymize PDF metadata, paths, filenames, audio speech, screenshots, git remotes and credits. Use team ID; keep repositories private until results are announced. Delete consent-covered audio, clones and derived embeddings by D.

## 14. Exact measurement specification

### 14.1 Shared level conversion

Compute x and b on prescribed items, a 95% bootstrap CI of x-b, and `g=(x-b)/(c-b)`.

| Condition | Level |
|---|---:|
| Required output missing, or CI wholly worse | 0 |
| CI includes zero | 1 |
| Clearly better; g<0.25 | 2 |
| Clearly better; 0.25<=g<0.5 | 3 |
| Clearly better; g>=0.5 | 4 |

Points = weight × level / 4. If c equals b or b is already better than c, use level 2 when not clearly worse, otherwise 0; missing-output rules still take precedence. If x passes c with a favorable CI under an ordinary valid ceiling, level 4 is allowed. Do not clamp g to 1 before reporting.

One missing system or scored-baseline output zeros **all measures in that Track 1 part** (PS p. 34).

### 14.2 Selection and bootstrap

Selection hash input: `seed|selection|item_id`, UTF-8, literal separators, no spaces/BOM/newline. Seed is nonnegative decimal without leading zeros. Pooled IDs are `team_id/item_id`; local/team IDs contain only ASCII letters, digits, `.`, `_`, `-`; IDs are case-sensitive.

Sort full SHA-256 digests as unsigned integers, then ID UTF-8 bytes on a tie. Take first m.

| Selection key | Count |
|---|---:|
| `part1_sentences` | 30 |
| `part1_pipeline_pairs` | 200 |
| `part1_baseline_pairs` | 200 |
| `part1_speaker` | 1 |
| `part2_items_hi`, `part2_items_ta`, `part2_items_en` | 25 each for listening |
| `part3_speaker` | 1 |
| `part3_replies_hi-en`, `part3_replies_ta-en` | 25 each |

For bootstrap, sort eligible IDs by UTF-8 bytes. Ranking-pair ID is sorted pooled clip IDs joined with `~`. For r=1..1000 and j=0..n-1 hash `seed|bootstrap|measure|r|j`; draw position is full hash integer mod n. Resample evaluation units, not listeners. Compute x-b per replicate, sort, take zero-based indices 24 and 974 without interpolation.

| Measure | Exact key / resampling unit |
|---|---|
| P1 precision | `precision_pipeline`, `precision_baseline`; independent pair samples |
| P1 voice gain | `voice_gain`; sentence; b=0.5 fixed |
| P2 similarity | `part2_speaker_similarity/<language>`; item within each language |
| P2 CER | `part2_intelligibility/<language>`; item within each language |
| P2 naturalness | `part2_naturalness/<language>` |
| P2 pronunciation | `part2_pronunciation/<language>` |
| P3 facts | `facts_and_names`; reply |
| P3 mixed | `mixed_language_reading`; reply |
| P4 agreement | `part4_agreement/<team_id>/<language>/<criterion>`; clip per stratum |
| P4 word | `part4_word_identification`; agreed minimal-pair item |
| P4 ranking | `part4_pairwise_ranking/<criterion>`; qualifying pair per criterion |

Use identical draws for paired system/baseline values. P2 resamples each target language separately, then equally averages three languages. P4 agreement preserves fixed qualifying strata and averaging weights; ranking separately resamples naturalness and speaker similarity and averages them. A constant correlation vector in a replicate yields correlation 0, not a dropped replicate.

### 14.3 Per-measure computation

**P1 precision:** each listener marks correct only if spoken words match the transcript under the documented transcription/orthography convention, audio is clean, and speech is in the selected language rather than Hindi; Hindi/English words within a sentence are permitted. Noise tags do not count as spoken text (QA p. 2). Average listener correctness per pair, then pairs. >=2 organizer listeners per pair. Preserve the exact baseline cleanup and independent clean-audio/language tests.

**P1 voice:** 30 selected sentences, >=10 native listeners per sentence; enrollment heard first; both unintelligible/wrong-identity versions means loss for system. Average preference over listeners, then sentences.

**P2:** WavLM `microsoft/wavlm-base-plus-sv` cosine between enrollment and output, averaged per language then equally across Hindi/Tamil/English. CER uses `openai/whisper-large-v3`, forced sentence language, NFC normalization, lowercase, punctuation removal and whitespace collapse for both reference and hypothesis. Average item CER, not corpus edit distance divided by total characters. Record exact tokenizer/decoding/resampling implementations and seek rulings for unspecified details. Do not cap CER at 100%.

Naturalness and pronunciation use separate 1-5 ratings, >=10 native listeners per selected item, system/baseline/real blind. Average listeners per item, items per language, then languages. Real-reference ceilings use the same procedure.

**P3 facts/names:** average correctness over facts/names within each listener/reply, then listeners, then replies. Word order must match an accepted reading, ignoring spelling/script/spacing/punctuation; unlisted readings following Appendix B are valid. Names compare pronunciation to reference audio. Mixed-language score is the all-three-pass fraction. >=5 listeners per reply; ceilings from real replies.

**P4 agreement:** retain clips where the two criterion ratings differ <=1. Within each qualifying set/criterion/language compute Spearman against mean human rating. Average over sets for each criterion/language, then six combinations. Ceiling is inter-listener Spearman on the same clips. Qualifying strata require >=30 usable clips and nonconstant rater/mean vectors.

**P4 words:** only human-agreed target/contrast/unclear items; >=10 agreed items per language for set coverage; invalid word prediction is wrong, missing prediction is missing output.

**P4 ranking:** same text/language, different systems, strict same-direction preference from both raters; similarity pairs also share target reference. Each pair once; predicted tie is wrong. >=10 usable pairs per criterion/language for coverage; average naturalness and similarity accuracies.

**P4 unavailable-data fallback:** leave unavailable criterion/language strata out. If word or ranking has no qualifying data, move its points to agreement. If agreement has no qualifying data, divide all 5 points equally among available remaining measures. If none is measurable, award neutral 2.5 and report unavailable. This never excuses missing system outputs (PS pp. 20-21).

## 15. Capacity, risks, and clarifications

### 15.1 Measure capacity before scaling

For each model record peak VRAM, wall time, GPU count, audio seconds processed, and throughput. Define RTF = processing seconds/audio seconds. Approximate GPU-hours for inference = audio hours × RTF × GPUs used. Add training, repeated trials, controls, baseline generation, metric inference, downloads and packaging. Shared hardware creates queueing even when components are logically parallel.

QA p. 1 explicitly includes failed, baseline and control runs in total GPU-hours. Keep a cumulative ledger of all actual GPU work, including enrollment adaptation and evaluation; record CPU-only downloads/packaging and unspent reserve separately as schedule/resource costs. Retain attributable per-model costs for the Pareto analysis. Count shared cached work once in actual total, with reuse documented.

At 16 kHz mono 16-bit PCM, decoded audio is approximately 115.2 MB/hour before metadata; model checkpoints, resampled copies and features may dominate storage. Compressed dataset sizes differ. Reserve storage for raw data, processed manifests/audio, two P1 training branches, P2/P3 baselines, experiment outputs and immutable evaluation archives.

A 24B model at 4-bit has about 12 GB of raw parameter bits in decimal units; actual runtime needs extra memory for quantization metadata, activations and caches. Do not adopt BD's fixed GPU-fit assurances. Schedule based on measured runs, not parameter arithmetic alone.

### 15.2 Risk register

| Risk | Early trigger | Mitigation | Owner/deadline |
|---|---|---|---|
| No eligible P2 baseline | No three-language candidate demonstrated | Submit strongest audited candidates for judge decision | Lead, R+5d |
| P1 language unavailable/unsupported | Access or native review absent | Resolve before binding choice; change only with required approval | P1, R+4d |
| High precision, poor voice gain | Clean subset loses lexical/speaker diversity | Quality-yield sweep and matched downstream tests | P1/P2, F-14d |
| Shared backbone invalidates controls | Untracked later training | Automated lineage/config diff; rerun matched branch | Integration, every update |
| P3 contribution not learned | Rules dominate; no trained checkpoint | Train contextual component and isolate its effect | P3, M-4d |
| P4 source shortcut | Good within-source, weak unseen-source | Hold out synthesis system and text/speaker groups | P4, F-14d |
| P4 set lacks coverage | Organizer reports insufficient pairs/ratings | Repair by Q; preserve split isolation | Data, Q-1d |
| Missing output | Pilot crashes or incomplete inventory | Fix before F; reserve inference budget; deterministic job tracking | Release, F-3d |
| Overfitting official metrics | Similarity rises while clarity drops | Separate diagnostics and error review | Evaluation, F-7d |
| Permission/anonymity error | Untraceable recording or institute metadata | Consent and anonymization audit | Data/release, M-4d/E-2d |

### 15.3 Clarification queue

Send these through the team's authorized Discord operator; this spec does not send messages.

**Before W:** exact R/deadlines/timezone; P2 eligibility including English and enrollment transcript; P4 baseline implementation including word labels; checkpoint pre-release evidence. QA-13 resolves the pool question: no minimum pool or two-team gate.

**Before M:** permitted development listening scope versus organizer-only official tests; contribution folder conventions; consent deletion date; P4 predicted-word row convention and coverage repair procedure. Confirm QA-18 if relying on repeated minimal-pair occurrences. External speakers, accented references, P2 text reuse, P1 orthography/script/tag treatment and attributed commercial P4 sources are already clarified.

**Before F:** non-overlapping P1 segmentation and duplicate definition; exact fixed-model revisions/Whisper decoding/WavLM pooling; punctuation/whitespace CER implementation; zero-valued 2% relative verification; deterministic restart semantics and malformed input handling.

Do not block unrelated work while these are pending. Use conservative source-preserving defaults for unresolved implementation choices and document them.

**Conditional/unsettled:** QA-04 parameter counting/model combinations only if a design relies on a broader interpretation; QA-07 IP policy before ownership/licensing commitments; a formal disputed-contribution process if needed. Justify and record routine implementation choices, consistent with QA p. 3, instead of requiring blanket organizer approval.

## 16. Requirements and evidence ledger

| ID | Requirement | PS | Evidence / phase |
|---|---|---|---|
| T1-01 | Binding track, lead, baseline approvals, P1 language | 3-4,31 | Discord records / 0 |
| T1-02 | Four connected working parts | 5-6,34 | Coverage matrix / 4-6 |
| T1-03 | P1 only allowed target-language speech pool | 7-8 | Source ancestry manifest / 1,3A |
| T1-04 | Exact baseline cleanup and manifest freeze | 9 | Tests, hashes, unchanged CSVs / 3A,5 |
| T1-05 | Data-only voice-gain control | 10 | Config diff and checkpoints / 3A,4 |
| T1-06 | <=30s cloning, required languages | 11-13 | Direction matrix / 3B |
| T1-07 | Original consented P2 recordings | 12,48 | Test inventory/private consent ledger / 2 |
| T1-08 | Trained P3 contribution; exact baseline | 14-15,47 | Weights, ablations, prompt hashes / 3C |
| T1-09 | P3 open <=24B training generators | 15 | Data-generation ledger / 3C |
| T1-10 | P3 accepted readings and recordings | 16,45-46 | Contribution validators / 2 |
| T1-11 | P4 full CLI contract and coverage | 18-21 | Schema/tests/repair record / 2,3D |
| T1-12 | Inputs/answers isolation | 28-29 | Runtime without answer mount / 5-6 |
| T1-13 | Fixed tools, exact bootstrap | 30,42-45 | Protocol tests and evidence / 1,6 |
| T1-14 | Controlled comparisons every part | 36,40 | Experiment matrix / 4 |
| T1-15 | Freeze/one output/hash locks | 29,38-39 | Frozen files and upload receipts / 5-6 |
| T1-16 | File/page/duration limits | 37-39 | Final packaging audit / 7 |
| T1-17 | Provenance, consent, anonymity, deletion | 13,40,48 | Data ledger and closeout / all |
| T1-QA | Orthography/scripts/tags, adaptation, recording/source permissions, Pareto/compute and qualified ambiguities | QA 1-3; [answer register](Organizer_Clarifications_Log.md#2-complete-answer-register) | Guide, adaptation config, source ledger, frontier and ruling log / all |

**How to maintain this spec:** fill calendar dates, real owners, baseline approvals, compute measurements and experiment IDs as they become available. Preserve versioned changes. Separate PS requirements from team preferences in every amendment. A phase passes on evidence, not on confidence or elapsed time.
