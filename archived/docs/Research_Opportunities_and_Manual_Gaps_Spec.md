# Research opportunities and manual gap closure specification

> **Revision notice — 23 October 2026:** This research catalog predates the revised 33-page PS and has not been fully migrated. Its hypotheses may remain useful, but old model-size limits, Track 2 label restrictions, loop-gain scoring and contribution counts are superseded where they conflict. Use the [new Track 1 guide](Track_1_Deep_Understanding_Guide.md) and [new Track 2 guide](Track_2_Deep_Understanding_Guide.md) to validate a task before executing it.

**Rime, Inter IIT Tech Meet 15.0 | Research agenda, decisive experiments, and evidence needed to compete strongly**

Version 1.1 · Prepared 21 October 2026 · Updated with organizer Q&A · Status: proposed research programme; experiments and results have not been executed

**Authority:** the [official problem statement](../Rime.pdf), **PS**, governs. The [supporting breakdown](../Rime_Inter_IIT_15_Complete_Breakdown_and_Strategy.pdf), **BD**, supplies hypotheses, not additional permissions or requirements. Literature informs methods; it cannot override the PS. The exact implementation and scoring contracts remain in the execution specifications.

Read PS together with the supplied organizer Q&A (**QA**). The [clarification log](Organizer_Clarifications_Log.md) links the source and records each answer, scope and remaining ambiguity. Clear rulings update the research boundaries below; Track 1-specific permissions do not relax Track 2 constraints.

Companion documents: [Track 1 execution](Track_1_Execution_Spec.md) · [Track 2 execution](Track_2_Execution_Spec.md) · [Track comparison](Track_Comparison_Spec.md) · [Prerequisites, stack, skills, and papers](Prerequisites_Tech_Stack_Skills_and_Research_Spec.md).

For work to distribute before choosing a track, use the [non-coding team task list](Non_Coding_Team_Tasks_for_Track_Selection.md). It turns this research agenda into reading, comparison and planning assignments for both tracks.

This specification interprets **manual gaps** broadly: missing scientific evidence, work requiring native speakers or human judgment, unresolved implementation decisions, and missing organizer/team inputs. These need different closure mechanisms. An experiment cannot supply an official deadline, and manual correction cannot be used to bypass Track 2's label restrictions.

The catalogue covers the material research surfaces of both tracks. It does not claim that every idea is new, that the literature search is exhaustive, or that any method will outperform other teams. The intended advantage is faster discovery of real bottlenecks, stronger controlled evidence, and fewer untested assumptions.

## Navigation

1. [Research priorities and scoring value](#1-research-priorities-and-scoring-value)
2. [Rules that bound the research space](#2-rules-that-bound-the-research-space)
3. [Research workflow and acceptance standard](#3-research-workflow-and-acceptance-standard)
4. [Track 1 research catalogue](#4-track-1-research-catalogue)
5. [Track 2 research catalogue](#5-track-2-research-catalogue)
6. [Research shared by both tracks](#6-research-shared-by-both-tracks)
7. [Manual work and expertise gaps](#7-manual-work-and-expertise-gaps)
8. [Unresolved evidence and decision register](#8-unresolved-evidence-and-decision-register)
9. [Four flagship experiment designs](#9-four-flagship-experiment-designs)
10. [Measurement and statistical research](#10-measurement-and-statistical-research)
11. [Deadlines, capacity, and stopping rules](#11-deadlines-capacity-and-stopping-rules)
12. [Research papers and reading assignments](#12-research-papers-and-reading-assignments)
13. [Reusable research records](#13-reusable-research-records)
14. [Completion and review checklist](#14-completion-and-review-checklist)

## 1. Research priorities and scoring value

### 1.1 What should create a competitive advantage

The main opportunity is to make one clearly explained contribution work under the exact task constraints while completing all mandatory parts. A collection of impressive architectures without a valid control, robust evaluation, or complete outputs is a weak entry.

The rubric assigns **30 points to mid-term, 60 to the final submission, and 10 to presentation**. Within the final 60, results receive 20, lead novelty 14, remaining novelty 6, rigour 10, and reproducibility 10. A missing controlled comparison for the lead caps rigour at 2.5/10. Track 2 additionally loses loop-gain points without the required control. These are direct reasons to reserve capacity for experiments and reproduction. See PS pp. 32–40 and the companion scorecards.

Use three research priorities:

| Priority | Meaning | Resource rule |
|---|---|---|
| P0 | Required to establish eligibility, correctness, feasibility, or a credible baseline | Complete before optional model research |
| P1 | Plausible lead or supporting contribution with a testable route to relevant gains | Prototype, then fund according to evidence |
| P2 | Interesting but expensive, weakly coupled to scoring, or dependent on unresolved permissions | Park until the complete candidate and control are secure |

**Recommended initial shortlist, conditional on feasibility:**

| Track | First research question | Why it deserves an early pilot | Main disqualifying result |
|---|---|---|---|
| T1 P1 | Can language-aware quality selection improve usable data without eliminating dialect and phonetic coverage? | Precision and downstream voice gain are independently tested | Cleaner manifest produces a weaker voice model |
| T1 P2 | Can target pronunciation improve without losing enrolled speaker identity? | P2 is also an integration dependency for P1 and P3 | Identity loss or no cross-language generalization |
| T1 P3 | Can a learned reader preserve semantic fields while resolving mixed-script pronunciation? | Facts/names carry 3 points; mixed reading carries 2 | Normalized text looks correct but spoken content fails |
| T1 P4 | Can acoustic contrast evidence improve word identification and evaluator transfer? | Provides a relatively separable research path | Gains vanish on unseen synthesis systems |
| T2 captioner | Can field-specific uncertainty and grounded descriptions improve on real speech? | Describe quality and captioner loop gain both matter | Better self-consistency with worse real-audio evidence |
| T2 generator | Can attribute control improve while preserving intelligibility and delivery? | Description match is 4 points; control and loop measures add value | Numerical targets improve through perceptually damaging changes |

Track 1 should name one part as lead; Track 2 should name captioner or generator. Do not name “the loop” as a replacement for the required Track 2 lead choice. Investigate both tracks only until the binding track choice; thereafter prioritize the chosen track.

**Organizer research guidance (QA pp. 1, 3):** a baseline improvement is valid without a new architecture. Provide a Pareto frontier analysis for each model and count failed, baseline and control runs in total GPU-hours. This per-model evidence is separate from the project-priority table below and does not replace matched controls. All five judges assess both tracks; the track lead resolves within-track ties and all five decide final cross-track ties. No objective scope/effort normalization is supplied. Make correctness, process and generalizable learning visible.

### 1.2 Score-aware investment without false precision

For an ordinary higher-is-better measure, gap closure is `g = (x - b) / (c - b)`. Use the direction-aware official treatment for lower-is-better measures. The usual levels depend on whether the 95% interval excludes no improvement and whether gap closure reaches 0.25 or 0.50. Special ceiling/baseline cases must follow the PS. Each level step is worth `measure_weight / 4`.

For example, a one-level improvement on P3 facts/names is worth 0.75 results points; one level on Track 2 description match is worth 1 point. These are arithmetic sensitivities, not predicted gains. A method affecting several correlated measures must not count the same evidence as several independent successes.

For each proposed project, record:

1. The official measure or research-rubric criterion it can plausibly affect.
2. Its current measured bottleneck and remaining headroom.
3. A conservative, central, and optimistic outcome, with the uncertainty source.
4. The required model runs, human effort, engineering dependencies, and control cost.
5. What evidence would make the team stop, even if the idea is appealing.

Do not assign numerical success probabilities without pilot evidence. Rank projects using a small Pareto table: plausible benefit, evidence strength, cost, time to answer, and risk to mandatory delivery. A low-cost falsification experiment can be more valuable than a large training run.

### 1.3 Portfolio recommendation

Reserve capacity for one lead hypothesis, one fallback hypothesis in the same lead area, and limited supporting experiments. A provisional allocation of **40% lead research, 20% supporting work, 25% controls/evaluation/reproduction, and 15% recovery** is a planning starting point after baseline and contribution obligations are funded. It is not a PS requirement and must be replaced by measured capacity.

Do not interpret novelty as architecture size. A defensible contribution could be a better selection objective, language-aware representation, grounded uncertainty method, reliable comparison protocol, or a well-supported explanation of why an intuitive loop fails. A paper reproduction is useful preparation; describe novelty only after a prior-work comparison and controlled result.

## 2. Rules that bound the research space

### 2.1 Track 1 boundaries

| Area | Binding boundary | Consequence for research |
|---|---|---|
| P1 speech | Selected-language speech must come from the specified Vaani pool; no external or synthetic speech in that language | Synthetic selected-language TTS augmentation is not an available shortcut |
| P1 baseline | Prescribed transcript cleanup and original audio define an immutable baseline | Keep experimental cleaning in a separate pipeline manifest |
| P1 voice gain | Same complete training recipe, changing only P1 data | Data selection studies must carry their downstream matched training comparison |
| P2 | Enrollment at most 30 seconds; QA allows frozen-method adaptation for new speakers | Compare no adaptation with a fixed enrollment-adaptation recipe; count runtime cost and reset state |
| P3 | Learned weights must contribute; prescribed Sarvam baseline remains exact | A rule-only frontend is a control, not a sufficient final contribution |
| P3 generated training data | PS open-model/24B wording retained; QA-04 leaves parameter/combination scope ambiguous | Conservative <=24B total per generator; log total/active/combined counts and seek a ruling only for a dependent design |
| P4 | Separate naturalness, pronunciation, similarity and actual-word behavior | A generic quality score cannot substitute for all outputs |
| All parts | Public baseline/pretraining eligibility depends on release rules | A paper or model available today is not automatically competition-eligible |

The raw pool is not necessarily linguistically clean. In particular, the PS warns of Hindi contamination in candidate low-resource language data. Language labels and recognizer confidence need validation; neither constitutes ground truth by itself.

**Additional T1 clarifications (QA pp. 1-2):** a team may define/cite a consistent P1 orthography; native words use native scripts and English switches use Latin. Noise tags are excluded from spoken-word correctness, not from the independent clean-audio check; the baseline cleanup stays exact. There is no minimum pool or fallback, and language distance may be explained in reports without inventing a numeric adjustment. External speakers and accented references are allowed. P2 reference sentences may repeat across speakers; phone-number double/triple readings are accepted when digit content is preserved. P4 may use attributed commercial TTS sources; repeated minimal-pair occurrences are provisional and explicitly require a double-check before reliance. See QA-08 through QA-18 in the log.

### 2.2 Track 2 boundaries

Track 2 is unusually restrictive about how knowledge enters training. Every research card below inherits these limits:

1. Freeze Round 0 and the caption/target conversion rules before Round 1; retain the same conversion rules through the loop. Round 0 cannot be replaced after mid-term.
2. Complete at least two full `C(previous) → real labels → G(current) → simulations → C(current)` rounds. Submit the last complete matching pair, subject to the execution contract, rather than selecting an earlier round using human dev results.
3. After Round 0, training supervision must come from the team's own loop models, permitted public ASR, fixed tools, or permitted deterministic augmentation metadata. No human emotion/description labels enter training at any stage.
4. Human-labelled real-audio dev is frozen before Round 1 and reported each round. It must never choose training data, prompts, checkpoints, or indirectly tune the training process. Keep threshold selection, calibration, and candidate selection on a separate permitted automatic validation path.
5. External captioners are audit-only, not label producers. Do not use their judgments for training selection without explicit organizer clarification. The conservative plan is no such use.
6. Manual removals are restricted to corrupt/unreadable data, PII, or missing permission. Other selection is automatic and preregistered before the round. A human cannot listen and remove “bad emotions” from the training pool.
7. The matched control uses C0/G0-generated supervision throughout, with matching architecture, starts, training budget, seeds, selection procedure, and inference. Every additional research mechanism must be applied symmetrically where required.
8. A prescribed event insertion supplies operation metadata; it does not prove that a human hears that event, its emotion, or an intended timbre.

The scientific challenge is to obtain informative supervision inside these limits. A stronger external teacher or a native annotator repairing the labels would answer a different, potentially ineligible question.

### 2.3 Shared experimental boundaries

Official evaluation is organizer-managed. Internal human studies are development evidence only and must fit the clarified development-listening scope. Use separate consented material, blind presentation, and documented access. Do not treat official contributed items as training or tuning data.

After freeze, do not change methods from released inputs or outcomes. T1 may execute its pre-frozen enrollment-adaptation procedure using only permitted enrollment data; this is distinct from experimenting with the method after freeze. Generate one output per input under the frozen policy; no best-of-many selection, edited outputs, or seed shopping. Clarify deterministic restart semantics beforehand. Research involving reranking multiple generations, human repair, or iterative output selection is therefore excluded from the default plan.

## 3. Research workflow and acceptance standard

### 3.1 Every research project follows the same seven gates

| Gate | Required work | Exit artifact |
|---|---|---|
| G0: question | Identify a failure on a valid baseline; map it to PS scoring | Failure examples, frequency, affected slices, source rule |
| G1: prior work | Read closest papers and inspect implementations; distinguish borrowed method from proposed change | One-page prior-art comparison and eligibility record |
| G2: preregistration | Specify treatment, control, data partitions, budgets, primary measure, guardrails, stop rule | Hashed experiment record before results are observed |
| G3: inexpensive falsification | Run schema/proxy/representation experiment on a small legal sample | Pilot results, cost measurement, reason to scale or stop |
| G4: controlled training | Run treatment and matched comparator; preserve all run IDs and failures | Checkpoints, data lineage, complete metric table |
| G5: confirmation | Evaluate a held-out slice and repeat the most important comparison if feasible | Uncertainty, robustness, alternative explanations |
| G6: integration | Re-run dependent parts, freeze-compatible inference, and reproduction | Accepted candidate or documented negative result |

**Evidence states:** proposed → protocol-ready → pilot-supported → replicated/confirmed → integrated → frozen. A reading note never qualifies as pilot-supported. A good development result never qualifies as an official result.

### 3.2 Common promotion and rejection rules

Before running a comparison, define `delta_useful`, the smallest improvement worth its integration cost, and `epsilon_guardrail`, the maximum acceptable deterioration in each protected measure. Derive them from baseline variability, rubric sensitivity, and task consequences. Do not fill them with invented universal values.

Promote an idea when it has a meaningful positive effect on its primary development measure, respects guardrails, survives a relevant held-out slice, and fits the remaining schedule including its control. Retain promising but uncertain results as exploratory; do not silently change the primary measure after seeing outcomes.

Reject or narrow an idea when improvement disappears under equal data/compute, depends on a single speaker or seed, worsens a mandatory output, needs prohibited supervision, or cannot be reproduced. A null result can remain useful evidence if its experiment had enough sensitivity to rule out a practically important effect.

For Track 2, human report-only results describe outcomes but do not trigger promotion, rejection, sample selection, prompt revision, or checkpoint choice. Make these decisions using the preregistered permitted automatic path. Human reporting can support the final scientific conclusion after decisions are locked.

### 3.3 Cost and owner notation

**S** means an analysis or small pilot, often 1–2 owner-days once infrastructure exists. **M** means a training/annotation study, often 3–5 owner-days. **L** means multiple full runs, architecture work, or sequential rounds, commonly a week or more. These are scope estimates, not GPU-hour promises. Benchmark wall time, VRAM and audio throughput before allocation.

Owners below are roles: **DATA**, **VOICE**, **TEXT**, **EVAL**, **CAPTION**, **GEN**, **LOOP**, **LANG**, and **RESEARCH**. Assign real names and backups when the team information is supplied. One person may hold several roles; the schedule must then serialize that person's work.

## 4. Track 1 research catalogue

### 4.1 P1: language-aware data construction

#### A01 — Distinguish the selected language from Hindi contamination

**Priority/owner/cost:** P0→P1; DATA + LANG; M. **Value:** P1 precision and downstream voice gain.

**Hypothesis:** combining acoustic language evidence with transcript and lexical evidence will reject contamination more accurately than a single language classifier, while retaining legitimate loan words and dialect variants.

**Experiment:** create a separate legal development audit stratified by source region, transcript availability, duration and classifier disagreement. Ask competent native reviewers to distinguish selected language, Hindi, mixed, and uncertain cases under a written guide, within the permitted internal-study scope. Define/cite the team orthography first (QA p. 2), so spelling variation is not mistaken for a language error. Compare audio-only, text-only, and fused confidence at matched retained hours; include a simple filter control.

**Evidence:** precision/coverage curve, confusion by dialect, uncertain fraction, retained speakers and hours, then the data-only voice-gain comparison. **Tradeoff:** stricter thresholds can erase the very accents and phonemes needed by the voice model. **Stop:** no benefit beyond a simple filter, unresolved native expertise, or gains explained entirely by retaining less data. Read L01 and L02; neither supplies a ready-made language boundary for this PS.

#### A02 — Recover transcript alignment without hallucinated corrections

**Priority/owner/cost:** P1; DATA + TEXT; M. **Value:** P1 exact text/audio precision.

**Hypothesis:** agreement between an eligible ASR path, alignment evidence and the original transcript can identify repairable pairs better than ASR confidence alone.

**Experiment:** compare retain/drop, ASR rewrite, and conservative repair policies on disjoint development audio. Audit substitutions that normalize a dialect into Hindi, repetitions, omitted fillers, names, and partial words. Keep original transcripts and every edit with producer identity. If segmenting, first resolve the PS's non-overlap/duplicate interpretation.

**Evidence:** spoken-word correctness under the documented orthography, word deletion rate, alignment coverage, language drift, retained hours, and downstream voice gain. Exclude annotation/noise tags from text correctness (QA p. 2), while retaining clean-audio evaluation and unchanged baseline cleanup. **Alternative:** retain only already-transcribed high-quality clips, trading volume for lower hallucination exposure. **Stop:** an apparent CER gain results from a recognizer agreeing with its own rewritten transcript rather than better audio/text fidelity. L03 motivates error-specific pseudo-label filtering; transfer to these languages must be demonstrated.

#### A03 — Optimize useful coverage rather than maximum cleanliness

**Priority/owner/cost:** P1; DATA + VOICE; L. **Value:** the tension between P1's two 2.5-point measures.

**Hypothesis:** a quality threshold combined with speaker/phonetic coverage constraints yields more useful training data than selecting the cleanest clips alone.

**Experiment:** compare quality-only, random-at-equal-hours, and quality-plus-coverage subsets. Use automatic linguistic/representation bins with audited limitations. Match downstream initialization, update count, seed, all later training and checkpoint selection. Run a small threshold curve before a full voice training comparison.

**Evidence:** retained-hour utility, speaker concentration, rare-phone proxy coverage, precision, and voice gain. **Tradeoff:** coverage quotas can force low-quality samples into the set; use a minimum quality floor rather than unconditional quotas. **Stop:** diversity measures increase but downstream held-out speech does not improve. This is a potential lead contribution only if the downstream mechanism is evidenced, not merely a new filtering formula.

#### A04 — Denoising, segmentation and source diversity without destroying voice cues

**Priority/owner/cost:** P2 after A01/A02; DATA + VOICE; M–L. **Value:** P1 precision and P2 integration.

**Hypothesis:** limited source-preserving cleanup improves intelligibility, but aggressive enhancement or short segmentation harms timbre and prosody.

**Experiment:** compare original audio, conservative cleanup and one stronger enhancement setting on the same source IDs. Measure clipping, residual noise, missing phonemes, duration changes and speaker embedding shifts; audit a blind development subset. Evaluate non-overlapping segmentation separately if approved. Deduplicate acoustically as well as by file bytes to detect re-encodings.

**Evidence:** downstream quality and identity at equal training steps, not an enhancement-model score alone. **Alternative:** drop noisy clips and spend compute on broader source coverage. **Stop:** synthetic artifacts or identity loss exceed the preregistered guardrail. Preserve the immutable official baseline manifest; no cleanup may leak into it.

### 4.2 P2: cross-language identity and pronunciation

#### A05 — Separate speaker identity from source-language accent

**Priority/owner/cost:** P1; VOICE; L. **Value:** P2 similarity, pronunciation and CER, with P1/P3 dependencies.

**Hypothesis:** conditioning identity separately from target-language realization reduces source-accent transfer while retaining the enrolled voice.

**Experiment:** start with the eligible baseline and compare ordinary adapters, explicit target-language conditioning, and one disentanglement mechanism. Use a held-out speaker-by-source-language-by-target-language matrix. Probe speaker and language information separately, but treat probe accuracy as diagnostic rather than proof of disentanglement.

**Evidence:** fixed WavLM similarity, fixed Whisper CER, native pronunciation and naturalness development judgments where permitted, with joint Pareto plots. **Tradeoff:** suppressing language information may remove identity-bearing phonetic habits. **Stop:** only the embedding metric improves, or pronunciation gains require a different speaker. L04 and L05 motivate factorization/adversarial ideas; their published results do not establish HI/TA/Indian-English performance here.

#### A06 — Use the short enrollment budget intelligently

**Priority/owner/cost:** P0→P1; VOICE + DATA; S–M. **Value:** robust P2 identity under at most 30 seconds.

**Hypothesis:** deterministic quality-aware pooling of the provided enrollment is more stable than unweighted pooling, especially with pauses, clipped speech, or uneven loudness.

**Experiment:** compare full-reference pooling, speech-only pooling, and quality-weighted pooling on 10/20/30-second development references. Hold the underlying speaker and target text fixed; distinguish genuine duration effects from recording quality effects. Include multiple recording sessions where available.

**Evidence:** similarity variance, CER, short-reference failures, inference latency and native identity judgments. **Alternative:** simple full-reference conditioning often offers a stronger reliability baseline than complex chunk selection. **Stop:** gains depend on manually choosing the best reference segment. The final policy must be frozen, automatic and use only supplied enrollment; this is not permission to search multiple generated outputs.

**QA-enabled adaptation extension:** compare the same backbone with no adaptation and with a predeclared LoRA/adapter update on the <=30-second enrollment. Freeze initialization, trainable mask, optimizer, steps, seeds and stopping policy; reset per new speaker. Evaluate held-out speakers and accented references, log adapter hashes, and include adaptation latency/GPU-hours in the frontier. Analyze whether gains come from speaker learning or reference cleanup. Match the P1 data-control branches' recipe. The detailed [adaptation contract](Organizer_Clarifications_Log.md#4-enrollment-adaptation-implementation-contract) is an implementation interpretation of QA p. 2, not permission for output-selected tuning.

**Small-pool sensitivity:** report source/target language distance and variation across development speakers. No minimum pool or fallback exists (QA-13), so do not assume an organizer-provided rescue or invent a distance-based scoring correction.

#### A07 — Preserve identity across mixed-language transitions

**Priority/owner/cost:** P1 supporting A05/A09; VOICE + TEXT; M. **Value:** P3's joint mixed-reading criterion and P2 transfer.

**Hypothesis:** language-aware conditioning with a shared speaker path reduces audible voice changes at switch boundaries compared with separate per-language synthesis or naive chunk stitching.

**Experiment:** construct development replies with matched content but varied switch location and density. Compare one-pass synthesis, a simple segmented baseline, and the proposed shared conditioning. Keep enrollment and text normalization fixed. Inspect local windows around boundaries and whole-reply success.

**Evidence:** boundary timing, speaker representation discontinuity, lexical errors and blind language/voice/naturalness judgments. **Tradeoff:** shorter chunks improve pronunciation routing but break prosody; long chunks preserve flow but confuse language assignment. **Stop:** local scores improve while whole-reply naturalness drops. Do not treat three marginal success rates as the official joint success probability.

#### A08 — Adaptation efficiency and catastrophic forgetting

**Priority/owner/cost:** P1 supporting; VOICE + EVAL; M–L. **Value:** keeping all target languages viable while specializing.

**Hypothesis:** targeted adapters or selective layer updates retain multilingual ability better than full fine-tuning at a comparable training budget.

**Experiment:** compare a frozen foundation plus adapters, a small full-tuning run if feasible, and language-balanced sampling. Match effective updates and record trainable parameters, audio exposure and memory. Test all required directions after each major adaptation, not only the low-resource target.

**Evidence:** language-macro scores, worst-language regression, seed variation, wall time and peak VRAM. **Tradeoff:** small adapters may underfit pronunciation; full tuning can forget English or Tamil and consume the control budget. **Stop:** the gain is confined to a tuning language while a required language violates its guardrail. Use L06 as an implementation starting point, not proof that low rank is optimal for speech.

### 4.3 P3: learned reading of mixed language and semantic fields

#### A09 — Learned normalization with explicit semantic invariants

**Priority/owner/cost:** P1 lead candidate; TEXT + LANG; M–L. **Value:** facts/names 3 points and mixed-language reading 2 points.

**Hypothesis:** a trained reader constrained by typed semantic spans preserves amounts, dates, times, identifiers and names better than unconstrained rewriting, while remaining natural.

**Experiment:** tag input spans by meaning, train a compact permitted reader, and compare it with the exact Sarvam baseline, rules only, learned only, and learned-plus-invariants. Freeze the voice model for the frontend comparison. Separate unseen templates, values, names and combinations across train/dev/confirmation partitions.

**Evidence:** semantic field preservation, full-reply success, native accepted readings and spoken realization. **Tradeoff:** overconstraining strings can produce unnatural speech; a natural paraphrase may silently change meaning. **Stop:** benefit comes entirely from rules or text metrics while learned weights add no demonstrated value. L07 motivates a grammar tool; L08/L09 inform transliteration, not a complete normalization solution.

#### A10 — Context-sensitive script, language and name pronunciation

**Priority/owner/cost:** P1; TEXT + LANG; M. **Value:** P3 names and switch correctness.

**Hypothesis:** token context and language boundaries resolve Latin-script ambiguity better than transliterating every token independently.

**Experiment:** build a development ambiguity inventory covering Romanized Hindi, English homographs, Tamil/English mixed scripts, inflections, place names and person names. Compare script-only routing, dictionary/rule routing, and a learned context model. Hold out whole name families and lexical stems, not just sentence strings.

**Evidence:** intended-language accuracy, phonetic acceptability, error by name origin, and whole-reply outcomes. **Alternative:** a small native-reviewed lexicon is useful for recurring patterns but must not memorize final items. **Stop:** improvements vanish on unseen names or the system translates English words that should remain English. Acceptable pronunciation variants require language expertise; ASR agreement alone cannot decide them.

#### A11 — Counterexample curricula for rare semantic failures

**Priority/owner/cost:** P1 supporting A09; TEXT + EVAL; M. **Value:** catastrophic factual errors that ordinary CER can obscure.

**Hypothesis:** training with targeted near-miss examples improves robustness to dangerous confusions more efficiently than uniformly expanding text data.

**Experiment:** generate legal open-model training examples containing minimal changes such as amount magnitude, decimal placement, time interpretation, reordered ID characters, and similar names. Compare uniform sampling against a preregistered curriculum at equal example/update budgets. Validate generated targets before use under the Track 1 data rules.

**Evidence:** per-field confusion, out-of-template performance, false corrections of already-correct text, and audio realization. Include accepted phone double/triple forms (QA p. 2); compare expanded digit meaning rather than requiring a single surface wording. **Tradeoff:** heavily synthetic templates can become unnatural or overweight rare formats. **Stop:** gains are template memorization or routine sentences deteriorate. L10 shows related code-switching augmentation work in ASR; using it for reading is a new task adaptation requiring its own evidence.

#### A12 — Prosody and optional streaming under meaning constraints

**Priority/owner/cost:** P2; TEXT + VOICE; L. **Value:** naturalness and the PS's conditional efficiency opportunity.

**Hypothesis:** a learned phrase boundary policy can reduce latency without splitting semantic units or corrupting cross-language prosody.

**Experiment:** compare full-reply synthesis, fixed punctuation chunks, and the learned policy on the same hardware and complete pipeline. Include amounts, IDs and language switches crossing candidate boundaries. Measure first audible output, full completion time, peak memory and quality together.

**Evidence:** p50/p95 latency plus preserved facts, identity and naturalness. **Tradeoff:** buffering improves context but reduces streaming benefit. **Stop:** latency wins require weaker output quality, omit frontend costs, or threaten baseline/control completion. Do not introduce post-freeze word repair or manual splicing; any permitted inference method must be frozen and satisfy one-output rules.

### 4.4 P4: evaluators that transfer beyond familiar generators

#### A13 — Criterion-specific acoustic evidence instead of one generic score

**Priority/owner/cost:** P1; EVAL; M. **Value:** 3-point human-agreement measure.

**Hypothesis:** separate heads and inputs for naturalness, pronunciation and speaker similarity transfer better than relabeling a single MOS score.

**Experiment:** compare a generic evaluator, a shared encoder with criterion heads, and simple criterion-specific baselines. Use eligible training labels and keep contributed tests separate. Hold out entire synthesis systems and speakers. Test whether text or speaker reference actually changes the relevant prediction.

**Evidence:** criterion/language Spearman, calibration diagnostics, constant-vector frequency and unseen-system gap. **Tradeoff:** shared representations save data but allow one criterion to dominate. **Stop:** gains exist only under random clip splits or the similarity head ignores its reference. VoiceMOS and UTMOS motivate evaluation design and baselines; their evidence does not establish Hindi/Tamil validity here [L11, L12].

#### A14 — Identify the word actually spoken using phonetic contrasts

**Priority/owner/cost:** P1 lead candidate; EVAL + LANG; M–L. **Value:** word identification, pronunciation evaluation and a clear mechanism claim.

**Hypothesis:** local acoustic contrast evidence plus an explicit unclear decision is more reliable than unconstrained ASR or trusting the requested text.

**Experiment:** construct native-validated Hindi/Tamil contrast sets spanning relevant consonant/vowel distinctions. Align the target region without revealing the correct answer to the prediction path. Compare ASR-only, acoustic likelihood contrast, and a learned contrast head. Include the alternative word, unrelated speech and genuinely ambiguous audio.

**Evidence:** word macroaccuracy, confusion by contrast, unclear precision/recall and unseen-speaker/system transfer. **Tradeoff:** alignment error can dominate the classifier; accepting too many unclear labels reduces accuracy. **Stop:** the model repeats target text regardless of audio. Actual-word output and its row convention must follow the organizer contract.

**Contribution implication (QA p. 2):** commercial TTS can increase source diversity with attribution and retained rendered audio. Minimal-pair occurrences may count across repeated sentences, but the Q&A explicitly asks for confirmation. Record both occurrence coverage and unique contrast/sentence coverage; avoid treating repeated text as independent evidence of lexical generalization.

#### A15 — Learn within-text rankings that resist source shortcuts

**Priority/owner/cost:** P1 supporting; EVAL; M. **Value:** pairwise ranking and human agreement.

**Hypothesis:** a pairwise objective improves relative quality discrimination when text and reference are controlled, without sacrificing absolute score behavior.

**Experiment:** compare pointwise regression, pairwise ranking and a combined loss on permitted training labels. Construct pairs with the same text/language and valid shared speaker reference where required. Hold out generator families and recording conditions, not just clips.

**Evidence:** strict ranking accuracy, agreement correlation, ties, per-system bias and source-classification probes. **Tradeoff:** ranking objectives can learn order but lose interpretable scale; pointwise objectives can learn dataset-specific listener offsets. **Stop:** rankings depend on synthesis-system identity or comparison pairs violate the official eligibility rules. Do not evaluate on hand-picked pairs where only one system is obviously broken.

#### A16 — Reliability under noise, listener variation and domain shift

**Priority/owner/cost:** P1 supporting; EVAL + LANG; M. **Value:** robust P4 agreement and honest uncertainty.

**Hypothesis:** domain-balanced training and uncertainty-aware diagnostics reduce overconfident failure on unseen systems and dialects.

**Experiment:** compare a simple evaluator against one regularization or domain-generalization method. Vary speaker, channel, synthesis family and language independently where feasible. Record listener disagreement without removing difficult cases from the final metric population.

**Evidence:** out-of-domain gap, worst-slice accuracy, confidence/reliability plots and official-style score coverage. **Tradeoff:** enforcing invariance can remove real quality cues; low confidence does not excuse missing required scores. **Stop:** uncertainty becomes a way to hide difficult clips or learned calibration is assessed on the same labels used to fit it. L05 and L13 provide methodological starting points, not guaranteed speech-specific solutions.

## 5. Track 2 research catalogue

### 5.1 Captioner and supervision quality

#### B01 — Quantify the Round 0 caption-to-schema information bottleneck

**Priority/owner/cost:** P0; CAPTION + LOOP; S–M. **Value:** all downstream Describe learning.

**Hypothesis:** conversion omissions and unsupported defaults can be as limiting as the captioner itself.

**Experiment:** before Round 1, audit schema coverage, invalid fields, missing event times, default AVD frequency, and descriptor vocabulary using automatic fixtures and permitted source outputs. Compare candidate deterministic conversions only before their required freeze. Never invent event timing or emotional strength absent from the source evidence.

**Evidence:** field-level source coverage, schema validity, deterministic behavior and explicit unknown/default accounting. **Tradeoff:** a more expressive mapping may overinterpret vague language; a conservative mapping produces sparse labels. **Stop:** further mapping complexity adds unsupported semantics. After freeze, treat mapping defects as reported limitations or seek an official ruling; do not silently revise the conversion each round.

#### B02 — Weight uncertain fields rather than accepting or rejecting entire clips

**Priority/owner/cost:** P1 lead candidate; CAPTION + LOOP; M–L. **Value:** Describe AVD/composite and their loop gain.

**Hypothesis:** field-level reliability prevents one dubious emotion or event label from discarding otherwise useful content, and reduces propagation of confident errors.

**Experiment:** compare all labels, clip-level filtering, and field-weighted learning under the same budget. Derive reliability only from permitted automatic signals; preregister the policy before the round. Compare confidence, stability under valid augmentations, and label-frequency constraints separately.

**Evidence:** retained fields/hours, class coverage, automatic validation, label drift, and the frozen human report-only results for final analysis. **Tradeoff:** self-agreement may reward a consistently wrong teacher. **Stop/selection:** use permitted automatic criteria only; human dev cannot tune thresholds or weights. L02, L13 and L14 motivate noisy-label and consistency methods, whose assumptions must be checked rather than imported.

#### B03 — Write distinguishing descriptions grounded in delivery

**Priority/owner/cost:** P1 lead candidate; CAPTION; M–L. **Value:** 3-point four-way retrieval.

**Hypothesis:** describing observable delivery contrasts is more useful than generic positive adjectives or transcript paraphrases when all four candidates share a sentence.

**Experiment:** use legal automatically generated training contrast groups and compare unconstrained descriptions with grounded attribute-to-description generation. Keep descriptions within 60 words. Test sensitivity to removing the audio, changing delivery, and keeping lexical content fixed. Any new model supervision must come from allowed loop sources.

**Evidence:** lexical leakage, unsupported-claim rate under permitted automatic checks, diversity of descriptions, and frozen report-only retrieval evidence if the approved dev protocol supports it. **Tradeoff:** templates are reliable but repetitive; fluent generation can hallucinate. **Stop:** descriptions identify words or speakers without distinguishing delivery. Retrieval chance is 0.25, but the scored baseline is C0 performance, not chance.

#### B04 — Treat AVD as ordinal, language-dependent evidence

**Priority/owner/cost:** P1; CAPTION; M. **Value:** AVD agreement and loop gain.

**Hypothesis:** an ordinal objective captures relationships between integer AVD levels better than treating them as unrelated classes or unconstrained continuous values.

**Experiment:** compare categorical, bounded regression with valid integer decoding, and ordinal losses using exactly the same permitted pseudo-labels. Evaluate arousal, valence and dominance separately for Hindi and Tamil. Keep any conversion defaults and inference rounding fixed as required.

**Evidence:** legal validation loss, level collapse, rank behavior, class occupancy and per-round report-only correlation. **Tradeoff:** pseudo-label precision may be too weak to support nuanced ordinal learning. **Stop:** improvements are merely predicting the dominant/default middle level. Human dev cannot choose the loss, temperature, thresholds or rounding policy; preregister selection using the permitted automatic path.

#### B05 — Ground non-speech events in time

**Priority/owner/cost:** P1; CAPTION + GEN; M–L. **Value:** event F1 inside the Describe composite and loop gain.

**Hypothesis:** temporal training with known permitted augmentation boundaries improves event localization beyond clip-level descriptions.

**Experiment:** compare clip-level prediction, frame/segment detection, and grounded training using eligible event sources or approved deterministic augmentation. Keep event-type provenance explicit. Include overlap, very short events, events near speech boundaries and clips without events.

**Evidence:** type accuracy, one-to-one IoU≥0.5 matching, false positives, boundary error and transfer to unmodified real-audio reporting. **Tradeoff:** inserted events may teach edit boundaries or source recording artifacts. **Stop:** a detector identifies splice signatures but fails genuine events. Do not use an outside event captioner to manufacture prohibited labels; resolve any uncertain source/augmentation permission before using it.

#### B06 — Separate timbre from speaker, channel and emotion shortcuts

**Priority/owner/cost:** P1 supporting; CAPTION; M. **Value:** timbre component and description specificity.

**Hypothesis:** learning from controlled legal variations reduces the tendency to equate a microphone or speaker with a timbre label.

**Experiment:** compare ordinary multi-label prediction with an invariant/contrastive variant on the same loop labels. Hold out source recordings and speakers; vary benign channel conditions separately. Never assume a gain change creates warmth or pitch shifting creates happiness.

**Evidence:** allowed-label validation, output diversity, speaker/source dependence and frozen real-audio report-only results. **Tradeoff:** removing speaker information can remove genuine timbral evidence. **Stop:** apparent accuracy comes from source memorization or unsupported deterministic emotion/timbre labels. Official timbre references use the raters' agreed tags; do not rewrite that rule to increase apparent performance.

### 5.2 Generator controllability and intelligibility

#### B07 — Distinguish requested numerical controls from realized audio

**Priority/owner/cost:** P0→P1; GEN + EVAL; M. **Value:** 2-point control and 1.5-point control loop gain.

**Hypothesis:** explicitly modeling target error or using a bounded frozen control path yields more reliable pitch/rate/loudness than text instructions alone.

**Experiment:** compare description-only conditioning, learned control conditioning, a simple deterministic correction baseline, and their permitted combination. Measure exactly with the specified 16 kHz, pYIN, trimming and loudness stack. Apply the same correction design to main/control as required; record pre- and post-correction measurements.

**Evidence:** official tolerance pass rates, continuous normalized errors, uncomputable cases, CER and artifacts. **Tradeoff:** optimizing pitch/rate/loudness can damage delivery or intelligibility. **Stop:** gains disappear after equalizing correction across branches, or the control works only by altering how the metric is calculated. Any multi-pass correction or regeneration policy needs an explicit compatibility check with frozen one-output rules.

#### B08 — Control emotion and delivery without reducing them to pitch and volume

**Priority/owner/cost:** P1 lead candidate; GEN; L. **Value:** 4-point description match.

**Hypothesis:** structured delivery conditioning learned from legal loop labels improves perceptual matching beyond a numerical-control baseline.

**Experiment:** keep text fixed and compare description-only, structured delivery, and numerical-only conditions at matched training budget. Vary one requested attribute at a time, then test combinations. Log whether automatically measured control is achieved independently of any generated semantic description.

**Evidence:** automatic proxy stability and intelligibility for selection; frozen report-only human evidence for interpretation. **Tradeoff:** noisy pseudo-emotion labels can teach generic exaggerated speech. **Stop:** all emotion labels produce essentially the same delivery, or improvement exists only in a self-evaluator from the same loop. L15 motivates language-guided generation; the PS's label-source rules govern its adaptation.

#### B09 — Preserve text while changing delivery

**Priority/owner/cost:** P0→P1; GEN + TEXT; M. **Value:** CER, loop CER and understandable preference comparisons.

**Hypothesis:** explicit content protection or a permitted content-consistency objective reduces skipped/repeated words under expressive generation.

**Experiment:** compare the generator without protection, balanced content/delivery training, and one allowed ASR-based diagnostic or training signal. Log the exact public ASR producer if its transcripts enter training. Include long text, names, numerals and fast/slow targets in separate development slices.

**Evidence:** fixed Whisper CER, repetitions/deletions, content stability across delivery conditions and language gap. **Tradeoff:** excessive content loss may collapse expressivity; recognizer bias can reward unnatural articulation. **Stop:** ASR performance improves while the intended text is perceptually worse, or expressive controls disappear. Official human evidence remains report-only and cannot select the checkpoint.

#### B10 — Model interactions between attributes and target feasibility

**Priority/owner/cost:** P1 supporting; GEN + EVAL; M. **Value:** joint controllability and robust description matching.

**Hypothesis:** most difficult failures occur in combinations, such as rapid speech plus quiet delivery, rather than isolated controls.

**Experiment:** preregister a small factorial or fractional-factorial grid of target settings within legal ranges. Use identical texts and seed schedules across conditions. Estimate interaction effects and distinguish generator failure from a target becoming unmeasurable under the official stack.

**Evidence:** joint success, worst combination, normalized target error and CER. **Alternative:** a bounded deterministic conditioning policy may be more stable than a broad controller. **Tradeoff:** complete factorial exploration is expensive; use a screening design and reserve independent confirmation cases. **Stop:** an interaction-aware method only memorizes the tested grid. Final inference must handle supplied targets rather than silently substituting easier ones.

### 5.3 Recursive learning and controls

#### B11 — Target useful weaknesses using allowed automatic signals

**Priority/owner/cost:** P1; LOOP + CAPTION + GEN; L. **Value:** the reason simulations should improve the next captioner.

**Hypothesis:** automatic selection of uncertain but realizable conditions teaches more than uniform simulations or simply choosing the hardest conditions.

**Experiment:** compare uniform targets, uncertainty-only targets, and uncertainty-with-realization checks at equal generation/training budgets. Define the selector before each round using allowed signals. Record rejected examples and reasons automatically. Mirror the selection mechanism in the matched control, with C0/G0 as its supervision sources.

**Evidence:** coverage, realization rate, downstream automatic validation, per-round drift and compute per accepted example. **Tradeoff:** hardest targets may be impossible for G, while easiest targets reinforce existing strengths. **Stop:** targeting reduces diversity or mostly generates failed conditions. Never derive targets from the required human-dev confusion matrix. L14 suggests confidence/consistency ideas; it does not solve the realization problem.

#### B12 — Preserve real-data anchors and prevent recursive drift

**Priority/owner/cost:** P1; LOOP; L. **Value:** sustained gains over at least two rounds.

**Hypothesis:** real-pool anchoring and diversity-aware automatic sampling reduce collapse toward frequent labels and synthetic artifacts.

**Experiment:** compare fixed legal real/synthetic mixture schedules and one preregistered diversity constraint. Hold total updates and budget fixed. Track label distributions, speaker/source concentration, rare conditions and prediction entropy each round. Use the same mixture/selection logic in the control.

**Evidence:** main-minus-control changes, automatic validation, per-round report-only metrics and drift diagnostics. **Tradeoff:** more real data can preserve diversity but also preserve C0 errors; more synthetic data can amplify loop artifacts. **Stop/round policy:** use preregistered automatic criteria and required round completion, never the best human-dev round. L16 motivates collapse monitoring but does not prove that this specific speech loop will collapse.

#### B13 — Detect agreement between two wrong models

**Priority/owner/cost:** P1; LOOP + EVAL; M–L. **Value:** credible loop-gain claims and rigour.

**Hypothesis:** adding independent observable checks makes cycle consistency more informative than C and G agreeing with each other alone.

**Experiment:** compare a cycle-only diagnostic with content checks, measured acoustics, known augmentation metadata and coverage checks. Use no forbidden outside captioner supervision. Construct legal synthetic failure fixtures in which C and G can agree while the requested condition is not realized.

**Evidence:** detection of mutually reinforced errors, disagreement between automatic indicators, and frozen real-audio report-only outcomes. **Tradeoff:** available independent checks cover acoustics/content better than subjective emotion. **Stop:** the proposed confidence score is only another function of the same teacher's predictions. The speech-chain literature [L17] motivates coupled learning, not the claim that closed-loop agreement guarantees truth.

#### B14 — Make loop gains affordable without changing the causal question

**Priority/owner/cost:** P1 enabling; CAPTION + GEN + LOOP; M–L. **Value:** completion of two rounds, control, and reproduction.

**Hypothesis:** permitted adapters, selective updates or a smaller student can preserve task performance at a budget that enables proper controls.

**Experiment:** benchmark memory/throughput first, then compare one efficient path with the smallest feasible reference path. If architecture or precision changes, maintain matching main/control architecture, initialization and accounting; resolve interface/conversion parity before use. Do not swap out fixed R0.

**Evidence:** training and inference cost, output validity, language/attribute coverage and matched-control deltas. **Tradeoff:** distillation can retain teacher mistakes and narrow descriptions. **Stop:** efficiency requires unmatched controls or misses a necessary output field. L06 is an implementation reference; no model-size shortcut removes provenance or round-completion obligations.

## 6. Research shared by both tracks

### C01 — Diagnose when automatic metrics disagree with task success

**Priority/owner/cost:** P0→P1; EVAL + LANG; M. Use separate development material to inspect fixed Whisper CER, speaker embeddings and learned quality estimates against permitted native judgments. Partition disagreement by language, names, noise, emotion and synthesis family. The output is a metric failure taxonomy and at least one additional diagnostic, not a modified official scorer. In Track 2, human-labelled analyses remain report-only and cannot guide training decisions. The advantage is knowing what a metric can support before making a claim; the risk is overfitting to a convenient proxy.

### C02 — Research transfer across speakers, dialects and generators

**Priority/owner/cost:** P1; EVAL; M. Compare random splits with speaker-, source-, lexical-template- and generator-held-out splits on permitted development data. Deduplicate across partitions before model training. Report macro and worst-slice behavior with slice counts. An improvement that survives only random splits is weak evidence for organizer data. Use source-domain labels for diagnostics only where allowed; do not infer unsupported emotional labels from them. Stop adding slices when the sample is too small to support conclusions; mark these as descriptive observations.

### C03 — Learn which experimental budget is sufficient

**Priority/owner/cost:** P0; RESEARCH + EVAL; S–M. Pilot training variance, paired effect variance and human-study uncertainty where allowed. Simulate the chance of detecting `delta_useful` using the correct experimental unit. Decide whether another seed, more speakers, more items, or another architecture answers the most important uncertainty. Preserve the official bootstrap exactly; additional uncertainty analyses are research diagnostics. Do not count many correlated clips from one speaker as independent replications. L18 provides a starting point for choosing significance procedures appropriate to the design.

### C04 — Optimize total inference cost while preserving output behavior

**Priority/owner/cost:** P0→P2; EVAL + model owners; S–M. Benchmark batching, audio decoding, caching, device transfers and permitted precision choices under the full required output volume. Measure tail latency and failure rates, not only short warm-model throughput. Validate any optimization against the same output/metric contract before freeze. Track 2 main/control parity and fixed-model settings take precedence. A throughput improvement is valuable if it protects outputs-lock completion; it is not automatically a novel research contribution. QA p. 1 additionally requests a Pareto frontier analysis for each model: compare measured quality/cost operating points and log all consumed GPU-hours, including failed, baseline and control runs. Keep frontier analysis separate from causal controls, and keep T2 human-dev evidence report-only.

### C05 — Make negative findings scientifically informative

**Priority/owner/cost:** P1; RESEARCH; S. Predefine alternative explanations for each lead experiment: insufficient data, label noise, control mismatch, weak measurement, optimization failure or a false hypothesis. Use targeted ablations to distinguish the most plausible ones. Report all attempted settings and the resolution of each explanation. Avoid calling a noisy null result proof of equivalence. A well-supported boundary condition can improve the research story; there is no guaranteed novelty score for failure alone.

### C06 — Audit novelty, evidence and reproducibility as research outputs

**Priority/owner/cost:** P0→P1; RESEARCH + EVAL; S–M. Compare the proposed method with its nearest existing work on objective, supervision, architecture, data and evaluation. State exactly what was borrowed and what changed. Reproduce the central table from saved artifacts using a different team member and fresh environment. Record whether discrepancies come from data selection, stochastic training or scoring. Stop a novelty claim when the difference is only configuration or an untested intuition. Strong engineering remains valuable and should be described honestly.

## 7. Manual work and expertise gaps

### 7.1 Human work register

These are proposed work packages, not a claim that the team currently lacks every capability. **R** is release, **W** the first-week confirmation, **M** mid-term, and **F** freeze. Deadlines are internal offsets unless explicitly official. Role ownership must be converted to names later.

| ID | Manual gap / why automation is insufficient | Required action and closure evidence | Owner / hard planning gate |
|---|---|---|---|
| H01 | Reliable P1 language judgment | Recruit competent native reviewers; document dialect familiarity; resolve a pilot disagreement inventory | LANG; R+4d feasibility |
| H02 | Orthography and loan-word interpretation | Define/cite a versioned convention; native-script/Latin-English policy, spelling variants and spoken-word/tag distinction; preserve uncertain language labels (QA p. 2) | LANG + DATA; before A01 thresholds |
| H03 | Transcript truth in noisy spontaneous speech | Independently audit a stratified development sample; retain original and corrected versions with reasons | LANG + DATA; before scaling A02 |
| H04 | Accepted pronunciation of names | Build native-reviewed development name families and permissible variants; separate from final references | LANG + TEXT; before A10 training |
| H05 | Semantic reading conventions | Document amount/date/time/fraction/ID meanings; accept phone double/triple forms preserving digit order (QA p. 2) | LANG + TEXT; before A09 data generation |
| H06 | Hindi/Tamil phonetic contrasts | Validate that each contrast is meaningful and audible; reject invalid minimal pairs from internal training design | LANG + EVAL; before A14 training |
| H07 | Speaker identity versus accent judgment | Design blind prompts that distinguish “same voice” from “same accent”; pilot within permitted scope | LANG + VOICE; before A05 human study |
| H08 | Recording consent and privacy | Obtain Appendix D consent; track allowed use, withdrawal and deletion privately; do not publish identity forms | recording coordinator; before recording |
| H09 | Recruiting varied speakers | External speakers and accented references are allowed (QA p. 1); arrange consented qualified speakers and replacement capacity without assuming roster-only recruitment | recording coordinator; recruitment before M-10d |
| H10 | Producing distinct delivery takes | Coach understandable differences without changing sentence content; check the required group structure | LANG + recording coordinator; complete by M-7d |
| H11 | Recording quality and exact text | Check clipping, room noise, duration, script match and speaker/reference assignment; repeat recordings before submission | recording coordinator + EVAL; M-4d |
| H12 | Independent annotation procedure | Write a guide, blind model identity/order, collect independent judgments, log disagreement and adjudication separately | EVAL + LANG; before any approved internal study |
| H13 | Track 2 report-only dev construction | Freeze groups, annotations and access policy before R1; prove that training selection cannot read labels | EVAL + LOOP; before R1 |
| H14 | Avoiding accidental human supervision in T2 | Review removal reasons, hand-written labels, target-selection decisions and threshold changes; distinguish design knowledge from per-example label feedback | LOOP + independent reviewer; each pre-round gate |
| H15 | Semantic inspection of descriptions | In T2, conduct only within the report-only/audit boundary; record unsupported claims without feeding fixes into training | EVAL; per-round reporting |
| H16 | Listening-study fatigue and language competence | Pilot session length, breaks, headphone checks and language qualifications; record exclusions by predeclared rule | EVAL + LANG; before study launch |
| H17 | Prior-work interpretation | Assign a reader and reproducer; inspect limitations and compare the nearest method, not only abstract claims | RESEARCH; lead choice by W |
| H18 | Baseline and license eligibility | Record release dates, model/code revisions, access, licenses and judge approvals where needed | RESEARCH + release owner; before W / before use |
| H19 | Control and cost review | Compare configs, lineage, later training and selection; include enrollment adaptation where used; check failed/baseline/control compute and per-model frontier evidence | EVAL + model owner; before long runs and F-7d |
| H20 | Failure taxonomy and causal interpretation | Review representative permitted errors, classify alternative causes, and distinguish observation from explanation | RESEARCH + relevant owner; weekly |
| H21 | Final research claim review | Challenge every “better,” “robust,” “novel,” and “generalizes” statement against evidence and uncertainty | independent reviewer; E-2d |
| H22 | Reproduction and recovery | Have a teammate run the central result and output-lock rehearsal without verbal assistance | release owner + backup; F-5d / F-3d |

Official evaluation raters are organizer-managed. The H-register does not authorize recruiting an unofficial replacement panel or using human labels where Track 2 forbids them. Resolve the internal-study scope with organizers through the team's authorized channel; this document sends no messages.

### 7.2 What can be automated after humans define the contract

| Work | Automate | Retain human responsibility |
|---|---|---|
| Audio QA | Decode checks, duration, sample rate, clipping flags, hashes | Consent, actual language, meaningful delivery, ambiguous content |
| Data provenance | Producer IDs, field sources, hashes, duplicate search, lineage validation | Whether a source is permitted and whether an explanation is truthful |
| P3 invariants | Typed field extraction, exact ID order, regression fixtures | Meaning of ambiguous forms and valid native readings |
| Recording contribution coverage | Counts, same-text grouping, speaker/sentence disjointness | Native fluency and whether takes differ perceptually |
| Experiment accounting | Config diffs, budget logs, missing runs, metric aggregation | Causal validity and appropriate interpretation |
| Literature review | Metadata collection and paper indexing | Understanding methods, limitations and novelty distinctions |
| Report QA | Link checks, anonymity scans, table consistency | Honest claims, fair examples and compliance interpretation |

Automation should make human work auditable. It should not silently turn model predictions into ground truth or convert prohibited manual judgments into an apparently automatic training pipeline.

### 7.3 A minimal manual audit protocol

For permitted development audits, first define the population, sampling rule, labels, uncertainty option and expected use. Select examples before reviewing model identity. Preserve individual judgments before adjudication. Measure agreement and review disagreements to improve the guide; reserve fresh examples for final audit so guide refinement does not contaminate every item.

A pilot of roughly 50–100 stratified items can reveal systematic mistakes and annotation burden; this is a proposed operational pilot, not a powered final study or an official sample-size replacement. Expand based on the confidence needed and the available native-review capacity. Record time per item to budget the remaining work.

For Track 2, adapt this protocol only to the required frozen report-only dev and permitted audits. Its labels and findings must not choose training data, prompts or checkpoints. Keep permitted automatic validation in a different location with explicit access paths. Shared team knowledge is also a leakage route; a folder restriction alone is insufficient if reviewers tell trainers which emotional categories to target.

## 8. Unresolved evidence and decision register

### 8.1 Empirical gaps that research should close

All entries begin **unresolved** until the team supplies the indicated evidence. Cross-references identify the experiment rather than assume an answer.

| ID | Unknown that can change the plan | Closure evidence | Decision affected / deadline |
|---|---|---|---|
| U01 | Which P1 language is feasible with actual expertise and usable speech? | Pool sample audit, native availability, download/storage pilot | Language choice; R+4d |
| U02 | How much selected-language data is actually correct? | Stratified precision and uncertainty by source | A01/A03 thresholds; before full data build |
| U03 | Are transcript errors, language errors or audio defects dominant? | Error decomposition on independent audit | P1 lead mechanism; before W where possible |
| U04 | Does filtering help the final voice model? | Matched data-only training experiment | P1 contribution claim; F-14d candidate |
| U05 | Which eligible P2 baseline actually supports all required targets? | Runnable checkpoint, enrollment contract, language outputs, approval | Baseline choice; before W |
| U06 | Is identity loss caused by reference quality or language entanglement? | A05/A06 factorial pilot | P2 research direction; before main adaptation |
| U07 | Does P3 failure originate in text conversion or acoustic realization? | Frozen-voice frontend study plus fixed-text voice study | Allocation between TEXT and VOICE; before main P3 run |
| U08 | What error families dominate factual failures? | A09/A11 type-stratified audit | Curriculum design; before training |
| U09 | Does P4 transfer to unseen synthesis systems? | Leave-system-out confirmation | Evaluator selection; F-14d |
| U10 | Are minimal-pair errors due to alignment or classification? | Oracle-region diagnostic versus predicted-region result on permitted dev | A14 architecture choice; before scaling |
| U11 | How much information survives T2's fixed conversion? | B01 field coverage/default statistics | Captioner feasibility; before R1 |
| U12 | Is pseudo-label confidence informative or merely self-agreement? | Permitted stability/coverage checks; report-only human analysis kept separate | B02 design; selection policy before each round |
| U13 | Does G realize the conditions used to train C? | B07/B11 measurable checks and realization ledger | Simulation policy; before each round |
| U14 | Does the loop beat repeated training from C0/G0? | Complete matched-control comparisons | Central loop claim; F-14d |
| U15 | Are descriptions about delivery or lexical content? | Same-text contrast tests and audio-removal diagnostics | B03 research claim; before F-7d |
| U16 | Is numerical control bought at the cost of intelligibility? | Pre/post control error and CER Pareto curve | B07/B09 integration; F-14d |
| U17 | Are rare labels disappearing across rounds? | Distribution/coverage drift and source concentration | Preregistered automatic round policy; each round |
| U18 | What compute is needed for complete main/control/reproduction? | Measured pilot throughput, peak memory and failure reserve | Scope and architecture; R+4d and after each scale change |
| U19 | How variable is the central result? | Seed and grouped-sample uncertainty, confirmation split | Claim strength; F-7d |
| U20 | Can every official output finish inside the lock window? | Full-volume rehearsal, p95 cost and recovery drill | Freeze admission; F-3d |

### 8.2 Questions that research cannot settle

The team must obtain an official ruling for ambiguous rules; papers and experiments cannot grant permission. Consolidate these with the clarification queues in the execution specs instead of sending duplicate requests.

| ID | External gap | Needed closure / gate | Safe independent work while pending |
|---|---|---|---|
| O01 | Actual release, milestone dates, timezone and consent deletion date | Written schedule; before calendar commitment | Use relative gates; prototype and measure capacity |
| O02 | Internal development listening and T2 dev annotation scope | Organizer clarification; before recruitment/annotation dependent on it | Design guides, forms and automatic fixtures |
| O03 | T1 P1 segmentation and duplicate-audio interpretation | Ruling; before segmenting training manifest | Keep original clips and source hashes |
| O04 | T1 P2 baseline language/enrollment-text eligibility | Approval/clarification; before W | Smoke-test candidate interfaces without claiming eligibility |
| O05 | P4 baseline/actual-word row convention and coverage repair | Written contract; before evaluator packaging | Implement an internal adapter with explicit provisional schema |
| O06 | T2 audit-only signals, event augmentation provenance and confidence-dependent control membership | Ruling; before relevant round | Use conservative permitted sources and preregister simple selection |
| O07 | T2 student/precision/conversion parity | Ruling; before architecture/precision change | Benchmark unchanged baseline and estimate costs |
| O08 | T2 exact bootstrap tokens, grouping strata, event ties and unavailable-measure treatment | Official metric clarification; before scorer freeze | Build configurable fixtures and preserve raw outputs |
| O09 | Fixed ASR/speaker revisions, decoding details, Unicode conventions and zero-valued relative tolerance | Official scorer settings; before F | Implement the stated PS settings and label remaining defaults |
| O10 | Deterministic restart, correction and malformed-input behavior | Ruling; before recovery drill | Test atomic writes and detection without generating alternate outputs |
| O11 | IP ownership explicitly unsettled (QA-07) | Organizer policy before ownership/licensing commitments | Preserve source, authorship and license records |
| O12 | P4 repeated minimal-pair occurrences explicitly provisional (QA-18) | Confirm before relying on repetitions for the minimum | Build a diverse surplus and track unique sentences/contrasts |
| O13 | Total/active/combined parameter interpretation vague (QA-04) | Targeted ruling only for a design depending on broader permission | Use open <=24B-total-per-generator P3 plan and log model combinations |
| O14 | No formal procedure for other teams' defective contributions (QA-19) | Define an evidence/escalation process; obtain direction before changing evaluation treatment | Preserve inputs, outputs and objective issue logs |

**Resolved, not pending:** outside speakers, accented references, team P1 orthography, native/English script split, spoken-word-only tag treatment, no minimum pool/fallback, frozen-method speaker adaptation, phone double/triple readings, P2 sentence reuse, commercial P4 contribution sources, shared judging, baseline improvement without new architecture, and all-run GPU accounting. See the clarification log; retain the narrower open questions above. General organizer discretion does not make experimental labels or final-output editing permissible.

Pending **user/team inputs** are actual member availability, language coverage, GPUs/VRAM/hours, storage/network, budget, and official dates. The user has said these will be supplied later. Do not substitute invented resources. Record them in the existing readiness/decision worksheets when available, then rebase this research schedule once.

### 8.3 Gaps that must not be “filled” with fabricated evidence

Do not fabricate expected benchmark scores, listening results, native proficiency, model-release eligibility, consent, judge approvals, or competitor performance. Empty result tables are preferable to invented evidence. Distinguish a hypothesis from an observation, a development result from an official result, and a paper's result from the team's reproduction.

## 9. Four flagship experiment designs

These are concrete starting protocols for choosing a lead. Run only the one or two that fit the chosen track and actual capacity. The sample sizes and schedules below are planning designs, not official evaluation replacements.

### 9.1 T1 flagship: quality and coverage for low-resource speech

**Question:** can a language-aware quality/coverage objective improve downstream speech while maintaining precision?

1. Freeze a source-disjoint development audit and the immutable official baseline manifest.
2. Build three pilot subsets: random legal data, quality-only data, and quality-plus-coverage data. Match retained hours for the causal selection comparison.
3. Measure selection statistics before training: language precision, transcript precision, source/speaker concentration, duration and phone-proxy coverage. Report the proxy's errors.
4. Train each pilot with the same initialization, architecture, optimizer, updates, seed and selection rule. Keep all non-P1 data and later training identical.
5. Evaluate the same held-out texts/speakers, reporting language and quality slices. Use permitted internal listening only within clarified scope.
6. Run the most promising permitted candidate and the required exact P1 baseline-data control through the complete final training recipe. The equal-hours pilot is an additional ablation, not a replacement for this official comparison.
7. Confirm that the result survives changes in source or speaker. If budget permits, repeat the central treatment/control pair with another predeclared seed.

**Key alternative explanation:** selected hours or repetition frequency, rather than coverage, explains the gain. Address with the equal-hours ablation and record unique audio exposure. **Decision:** adopt only if precision and downstream utility satisfy the preregistered criteria. **Evidence packet:** manifest diffs, one selection curve, one downstream table, failure taxonomy, run costs and reproducible commands.

### 9.2 T1 flagship: learned semantic preservation in mixed-language reading

**Question:** do learned contextual decisions add value beyond deterministic protection rules?

1. Define a semantic inventory spanning amounts, dates, times, IDs and names, with Hindi-English and Tamil-English variants.
2. Create disjoint template, entity and composition partitions. Include a natural-use sample and a separately labelled stress sample so the stress distribution does not masquerade as typical use.
3. Implement the exact prescribed Sarvam baseline with the pre-P3 voice checkpoint.
4. Compare rules-only, learned-only and learned-plus-invariants using one fixed voice checkpoint for the mechanism study. Then preserve the exact prescribed baseline pairing for the official comparison.
5. Evaluate textual semantic fields and generated speech separately. A correct rewrite with a mispronounced ID is still a failure of the complete system.
6. Add a no-context ablation to isolate contextual language decisions; add unseen-name tests to detect lexicon memorization.
7. Repeat the decisive comparison on the independent confirmation partition. Log every normalization and generator version.

**Key alternative explanation:** the rule engine does all useful work. **Decision:** claim learned contribution only if learned weights improve a relevant outcome under a controlled comparison. **Evidence packet:** semantic confusion matrix, full-reply success, boundary examples, matched audio examples, and exact baseline settings.

### 9.3 T2 flagship: field confidence and grounded simulation

**Question:** can uncertainty weighting plus realizable targeted simulations improve the captioner over C0/G0-only supervision?

1. Freeze R0, conversions, required human report-only dev, legal automatic validation and access controls before R1.
2. Preregister field reliability and target selection from allowed automatic signals. Include coverage constraints and a fixed policy for insufficient accepted samples.
3. Run a miniature legal end-to-end loop to validate lineage and cost; do not call it a completed official round unless it satisfies the actual protocol.
4. Run main and matched control for two complete rounds with the same architecture, starts, budgets, sampling procedure and seeds; only the prescribed supervision source differs.
5. For an affordable mechanism ablation, remove field weighting while keeping the same eligible data and budget. If this changes accepted sample counts, record the predetermined accounting policy and any required ruling.
6. Measure distribution drift, retained field counts, realization, automatic validation, and complete per-round report-only outcomes. Do not revise the next round using human-dev observations.
7. Explain whether improvement came from better labels, more useful simulations, or both. If one combined experiment cannot separate them, narrow the claim or add a targeted ablation.

**Key alternative explanation:** extra compute, architecture, or independent manual feedback explains the gain. **Decision:** follow the preregistered automatic selection/round policy and submit the required last complete pair. **Evidence packet:** round lineage graph, control config diff, per-field statistics, four loop-gain measures, and a candid account of unresolved subjective-label uncertainty.

### 9.4 T2 flagship: controllability with preserved delivery and content

**Question:** does learned structured control add useful behavior beyond deterministic pitch/rate/loudness correction?

1. Freeze a permitted development target grid and texts; separate single-attribute and interaction cases.
2. Establish G0 measurements with the exact official numerical stack and fixed ASR.
3. Compare learned conditioning and a simple deterministic correction baseline, with any correction method applied symmetrically to main/control. Resolve iterative-correction semantics before adopting it.
4. Save audio and measurements before/after correction for development analysis. These are research artifacts; final evaluation still follows its one-output contract.
5. Track numerical tolerance success, continuous target error, CER, undefined measurements and delivery diversity. Never convert a missing pitch estimate into a convenient success.
6. Complete the actual two-round main/control pipeline. A standalone good generator does not establish loop gain.
7. Use the frozen human-dev reports to explain subjective results after selection decisions are locked; do not choose parameters from those reports.

**Key alternative explanation:** deterministic DSP explains all improvement. **Decision:** make a learned-control claim only when an equal-DSP comparison supports it. If only engineering improves, retain useful legal engineering but report its nature accurately. **Evidence packet:** pre/post correction Pareto curves, interaction table, content failures, control parity and full loop results.

## 10. Measurement and statistical research

### 10.1 A metric contract for each hypothesis

Each experiment needs one primary development outcome, a small set of guardrails, and diagnostics explaining the mechanism. Keep official scores separate from proxy measures.

| Research surface | Primary evidence to seek | Guardrails | Useful diagnostic |
|---|---|---|---|
| P1 selection | Precision plus downstream matched-data voice benefit | Coverage, language fidelity | Retained-hour utility and source concentration |
| P2 identity transfer | Joint identity/pronunciation evidence | CER and naturalness | Reference-duration and language-pair effects |
| P3 reading | Spoken semantic correctness and whole-reply success | Meaning preservation, identity, naturalness | Error type and switch-boundary failures |
| P4 evaluator | Official-style agreement/word/ranking measures | Coverage and unseen-system behavior | Calibration, reference sensitivity, unclear errors |
| T2 captioning | Automatic permitted validation for selection; frozen real-audio reports for interpretation | Valid schema, diversity, grounding | Default rates, contradictions and field drift |
| T2 generation | Exact control/CER metrics for selection; report-only delivery evidence | Intelligibility and valid outputs | Continuous target error and realization |
| T2 loop | Main versus matched control across required measures | Complete rounds and legal provenance | Benefit per round, source coverage and compute |

### 10.2 Paired evidence and independent experimental units

Compare systems on the same items wherever the question allows. Keep speaker/session/source/group structure in the analysis. Track 2's four-take groups must remain grouped in the official bootstrap; do not resample each take as if independent. Track 1 pipeline precision compares independently sampled manifests as prescribed, so do not impose a paired analysis where there is no valid pairing.

Implement the exact official deterministic selection and 1,000-replicate bootstrap from the execution specs, including measure keys and the stated interval indices. Resolve unspecified details through the clarification register. Do not substitute a library bootstrap or a convenient random seed and call it official.

Additional hierarchical bootstrap, sensitivity analysis, or repeated-seed estimates can improve the research explanation. Label these separately and explain their estimand. More item resamples do not estimate variability from retraining a model with another seed.

### 10.3 Power, sample size and repeated experimentation

Start with a pilot to estimate variability and determine whether the effect of practical interest is detectable. For internal human studies, account for speaker/item/listener clustering and the allowed recruitment scope. The official sample sizes are fixed by the PS; research sample-size planning does not change them.

For many exploratory variants, use a separate confirmation partition and report the number of tried variants. Avoid repeatedly looking at the same holdout and treating it as untouched. In Track 2, the confirmation/selection path must itself use eligible automatic evidence; the human report-only set remains outside tuning.

A two-seed repetition is better than no repetition but does not establish a precise training-variance distribution. If compute permits only one full seed, state that limitation and emphasize strong controls and independent item/source checks. Do not imply that a single successful training run guarantees robustness.

### 10.4 Diagnostic definitions to implement explicitly

- **Semantic field preservation:** fraction of evaluated fields whose meaning is retained; report the all-fields-correct reply rate separately. Keep a type breakdown so many easy fields cannot hide rare ID corruption.
- **Retained-hour utility:** downstream improvement and quality/coverage plotted against retained real audio hours. Avoid a single ratio near zero that becomes unstable.
- **Simulation realization:** fraction of requested automatically verifiable attributes actually achieved, with unsupported subjective fields marked unverified. Requested emotion is not realized emotion by definition.
- **Label drift:** changes in label frequencies and source coverage across rounds; Jensen–Shannon divergence can summarize distribution change, but change alone is neither improvement nor collapse.
- **Unsupported description rate:** fraction of claims lacking specified evidence under the permitted audit protocol. Use human labels only in the allowed report-only role for Track 2.
- **Language gap:** per-language metric differences and the worst-language result alongside the official macro average. Do not optimize the easiest language and hide the other.
- **Coverage/failure rate:** fraction of required items with valid outputs, including constant predictions, uncomputable measurements and malformed records. Apply official missing-output penalties exactly.

### 10.5 Failure modes that can produce a convincing but false result

| Apparent result | Hidden explanation to test | Required remedy |
|---|---|---|
| Better CER after transcript cleaning | The recognizer prefers its own hallucinated labels | Native/source-preserving audit and independent content evidence |
| Better speaker similarity | Embedding responds to channel or accent, not identity | Cross-session and native identity checks where permitted |
| Better P4 agreement | Train/test share synthesis systems or listeners | Held-out system/speaker analysis |
| Better Track 2 consistency | C and G reinforce the same false condition | Observable realization checks and report-only real-audio evidence |
| Better loop score | Main has more updates or different DSP | Matched budget/config audit |
| Better human preference | Order, loudness, familiarity or leading question bias | Blind randomized study with preregistered instructions |
| Better average | One language/speaker dominates | Macro and slice results with counts |
| Better chosen checkpoint | Repeated peeking or forbidden human-dev selection | Preregistered eligible selection, complete run log |
| Better frozen evaluation | Multiple outputs generated and best one retained | One-output policy, immutable logs and hashes |

## 11. Deadlines, capacity, and stopping rules

### 11.1 Relative hard gates

Actual dates remain pending. **R** release; **W=R+one week** official confirmation; **M** mid-term; **F** freeze; **I/O** input release/output lock; **E** final report; **P** presentation. These offsets are proposed internal deadlines aligned with the execution specs, not additional organizer dates.

| Gate | Research work that must be complete | Mandatory decision |
|---|---|---|
| R+2d | PS source map, research catalogue triage, initial eligibility and data access checks | Remove ineligible ideas |
| R+4d | Track feasibility, language/compute pilot, baseline runnable path, shortlisted lead | Choose feasible track and provisional lead |
| R+5d | Necessary clarification/approval requests prepared through authorized operator | Escalate only genuinely blocking unknowns |
| W | Track/lead/baseline commitments; T1 language | Confirm according to PS |
| Earlier of R+10d or M-10d | Baseline measurements and central experiment preregistration | Fund one lead and one fallback |
| Before T2 R1 | R0, conversions, report-only dev, lineage, automatic selection policy and control recipe | No round starts with unresolved forbidden supervision |
| M-7d / M-4d / M-1d | Contributions recorded / audited / submitted; early results assembled | Protect mid-term delivery |
| F-21d, if schedule permits | Lead pilot and cost estimate; fallback pilot available | Stop expensive unsupported branches |
| F-14d | Complete integrated candidate and mandatory controls; T2 two complete rounds | Protect final completeness |
| F-7d | Decisive ablations and confirmation; all research claims classified | Stop adding experiments that threaten reproduction |
| F-5d | Independent reproduction | Fix only concrete failures |
| F-3d / F-1d | Recovery and full-volume rehearsal / internal freeze package | Admit only validated artifacts |
| I to O | Frozen inference only | No research-driven changes or output selection |
| E-5d / E-2d / E-1d | Draft evidence story / claim and artifact audit / upload | Report completed evidence honestly |
| P-2d | Rehearsed explanation of controls, findings and limitations | Finish a concise defensible presentation |

If these offsets collide or precede release, do not pretend they remain feasible. Compress scope before reducing control quality: remove P2 projects, reduce model variants and choose a simpler legal candidate. The hard external deadline remains binding. Rebase the internal schedule against the actual calendar when supplied and explicitly identify any infeasible dependency.

### 11.2 Capacity worksheet

For each project fill `failed_run_GPU_hours`, `baseline_GPU_hours`, `control_GPU_hours`, `cumulative_actual_GPU_hours`, `operating_point_attributable_cost`, `owner_hours`, `reviewer_hours`, `native_review_minutes`, `GPU_type`, `peak_VRAM`, `GPU_hours_per_run`, `number_of_treatment_runs`, `number_of_control_runs`, `audio_generation_hours`, `storage_GB`, `queue_delay`, and `reproduction_cost`.

Compute a **wall-clock critical path**, not just total GPU hours. Two Track 2 rounds have sequential label/generate/train dependencies even if GPUs are available. Shared owners also create serial dependencies. Include failed-run recovery, data movement and the final inference reservation.

Default reserve policy: do not spend capacity allocated to the required control, full-volume inference or one reproduction on an optional extra model. The 15% recovery allocation in Section 1 is a starting point; increase it if the infrastructure pilot shows unstable jobs or slow downloads.

**Per-model frontier gate:** preregister feasible operating points with the main experiment, publish initial cost/quality evidence at M, and finish the analysis by F-7d. Keep all failed runs in the cumulative total. Report unspent reserve separately; do not present planned capacity as consumed GPU-hours. Follow the [shared Pareto procedure](Organizer_Clarifications_Log.md#3-required-quality-versus-compute-evidence), including T2 selection restrictions.

### 11.3 Explicit stop and fallback rules

| Trigger | Required response |
|---|---|
| No valid baseline or source eligibility | Stop claims and long runs; close the P0 gap |
| No evidence of useful effect after a well-designed pilot | Archive the negative result; try the preselected fallback or narrow the hypothesis |
| Prohibited label/source needed | Remove that dependency; do not rebrand it as an audit |
| Main/control diverge in an uncontrolled way | Repair the experiment or label it confounded; do not use it to prove the claimed mechanism |
| Native expertise unavailable | Reduce claims and choose a feasible language/lead before binding deadlines; do not substitute invented judgments |
| Complete candidate/control not ready by F-14d | Stop P2 scope and prioritize required outputs and controls |
| Experiment unfinished at F-7d | Freeze the best legally selected complete implementation and report incomplete work as such |
| T2 human-dev results tempt a change | Preserve the firewall and existing selection policy; report the observation without tuning from it |
| Reproduction failure | Investigate before freeze; a promising score does not waive reproducibility |

“Stop” refers to the optional research branch. It does not permit omitting mandatory parts, returning an incomplete Track 2 round pair, or replacing official baselines with easier alternatives.

## 12. Research papers and reading assignments

### 12.1 How these sources were used

The links below are primary paper/publisher pages, checked during preparation or the preceding preparation-spec work. This is an actionable reading list, not a completed systematic review or reproduction. The recommendations and experiments in this document are proposed adaptations; published success on another language, modality or dataset is not evidence of success here.

For each assigned paper, produce a one-page note: problem, supervision, mechanism, closest baseline, essential ablation, compute/data requirements, limitations, eligible implementation availability, and the exact change proposed for this PS. Inspect full methods before implementation. Record the paper version and model release separately; publication does not confer checkpoint eligibility.

### 12.2 Targeted paper map

| ID | Primary paper | What to extract / linked research | Limitation to check |
|---|---|---|---|
| L01 | [IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages (2024)](https://arxiv.org/abs/2403.01926) | Language diversity, spontaneous speech and data construction; A01–A04 | Dataset context does not authorize external P1 selected-language speech |
| L02 | [Confident Learning: Estimating Uncertainty in Dataset Labels (2019; revised 2022)](https://arxiv.org/abs/1911.00068) | Label-noise estimation and out-of-sample confidence; A01, B02 | Class-conditional assumptions may fail for structured captions; confidence is not truth |
| L03 | [Self-Training for End-to-End Speech Recognition (2019/2020)](https://arxiv.org/abs/1909.09116) | Error-aware pseudo-label filtering and teacher diversity; A02, B02 | ASR transcript results do not establish affect-label reliability |
| L04 | [NaturalSpeech 3: Zero-Shot Speech Synthesis with Factorized Codec and Diffusion Models (2024)](https://arxiv.org/abs/2403.03100) | Factorization of content, prosody, timbre and acoustic details; A05, B08 | Full architecture can exceed budget; Indian-language transfer needs evidence |
| L05 | [Domain-Adversarial Training of Neural Networks (2015/2016)](https://arxiv.org/abs/1505.07818) | Domain-invariant representation objectives; A05, A16, B06 | Invariance may remove task-relevant speaker or delivery information |
| L06 | [LoRA: Low-Rank Adaptation of Large Language Models (2021)](https://arxiv.org/abs/2106.09685) | Parameter-efficient adaptation and matched-budget alternatives; A08, B14 | Rank/layer choices and audio-model applicability require pilots |
| L07 | [Pynini: A Python library for weighted finite-state grammar compilation (2016)](https://aclanthology.org/W16-2409/) | Controlled normalization grammars and explicit string constraints; A09 | A grammar library alone does not satisfy P3's learned contribution |
| L08 | [Processing South Asian Languages Written in the Latin Script: the Dakshina Dataset (2020)](https://aclanthology.org/2020.lrec-1.294/) | Romanization variation and transliteration evaluation; A09/A10 | Transliteration accuracy is not spoken name correctness |
| L09 | [Aksharantar: Open Indic-language Transliteration datasets and models for the Next Billion Users (2023)](https://aclanthology.org/2023.findings-emnlp.4/) | Coverage and model/data design for Indic transliteration; A10 | Verify language, license, split leakage and contextual ambiguity |
| L10 | [Improving Low Resource Code-switched ASR using Augmented Code-switched TTS (2020)](https://arxiv.org/abs/2010.05549) | Task-specific code-switch augmentation; A11 | This is an ASR study, not proof of P3 reading gains; P1 speech restrictions still apply |
| L11 | [The VoiceMOS Challenge 2022](https://arxiv.org/abs/2203.11389) | Unseen-system/speaker/listener evaluation and MOS prediction difficulty; A13–A16 | Challenge labels and domains differ from Hindi/Tamil task criteria |
| L12 | [UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022](https://arxiv.org/abs/2204.02152) | Strong/weak evaluator design and evaluation baselines; A13 | MOS prediction is not actual-word identification or speaker similarity |
| L13 | [On Calibration of Modern Neural Networks (2017)](https://proceedings.mlr.press/v70/guo17a.html) | Reliability, confidence evaluation and calibration; A16, B02 | Human-labelled calibration data is not available for T2 training/selection |
| L14 | [FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence (2020)](https://arxiv.org/abs/2001.07685) | Confidence/consistency supervision; B02/B11 | Image augmentations do not transfer directly; audio transformations can change emotion and timbre |
| L15 | [Natural language guidance of high-fidelity text-to-speech with synthetic annotations (2024)](https://arxiv.org/abs/2402.01912) | Description-conditioned synthesis and synthetic annotation design; B08 | Use only PS-permitted supervision; do not import an external annotation pipeline blindly |
| L16 | [AI models collapse when trained on recursively generated data (2024; check publisher correction)](https://www.nature.com/articles/s41586-024-07566-y) | Recursive-distribution failure and diversity diagnostics; B12 | Different models/data settings; not a proof that the PS loop inevitably collapses |
| L17 | [Listening while Speaking: Speech Chain by Deep Learning (2017)](https://arxiv.org/abs/1707.04879) | Coupled perception/production learning and cycle design; B13 | ASR/TTS coupling differs from affective captioning/simulation |
| L18 | [The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing (2018)](https://aclanthology.org/P18-1128/) | Match statistical procedures to the experimental question; C03, Section 10 | Official PS selection/bootstrap remains binding |

The [preparation specification](Prerequisites_Tech_Stack_Skills_and_Research_Spec.md) contains the broader paper and implementation library, including Whisper, WavLM, F5-TTS, kNN-VC, QLoRA, NISQA, Qwen3-Omni and their task relevance. Read fixed baseline model documentation as well as papers; runnable interfaces, revisions and output contracts are execution requirements.

### 12.3 Literature search gaps still requiring a deliberate review

The team should complete these targeted searches before claiming originality. “Gap” here means a gap in the team's evidence, not a proven absence of published work.

| Review topic | Search question | Required output |
|---|---|---|
| Dialect-aware low-resource filtering | Which methods distinguish related Indian languages without discarding mixed speech? | Closest 3–5 methods, language coverage, available data and A01 comparison |
| Data value for TTS | What links cleaning/coverage to downstream voice quality under equal training budgets? | Selection objectives and missing ablations for A03 |
| Cross-language speaker disentanglement | Which methods explicitly separate identity, accent and content, and on which languages? | Architecture comparison and minimal feasible A05 adaptation |
| Contextual reading and transliteration | Which approaches preserve semantic values and resolve mixed-script ambiguity jointly? | Coverage matrix for A09/A10, including failures |
| Pronunciation evaluators | Which methods identify an actual competing word rather than score requested text? | Acoustic evidence, alignment dependence and A14 baselines |
| MOS/evaluator domain generalization | How are unseen systems, listeners and languages evaluated? | Split recommendations and nearest A13/A16 controls |
| Audio-caption grounding | How are unsupported descriptions and same-content delivery contrasts evaluated? | Allowed B03 diagnostics, without importing forbidden labels |
| Weakly supervised affect learning | How are ordinal affect and uncertain multi-label attributes treated? | Noise assumptions and B02/B04 losses |
| Temporal event learning | Which methods localize sparse non-speech events with weak or synthetic timing? | Legal sources, artifact checks and B05 baseline |
| Recursive learning | Which conditions make teacher/student or generator/evaluator cycles useful or unstable? | B11–B13 hypotheses and independent evidence design |
| Controllable expressive TTS | Which methods jointly control delivery, acoustics and content? | B07–B10 ablations and feasibility tradeoffs |

Search official proceedings, author repositories and publisher/arXiv versions. Follow both references and newer citing work. Keep a search log with query, date, exclusions and the nearest competing explanation. Treat recent models as reading candidates until their release/eligibility is verified against the PS release date.

## 13. Reusable research records

These are internal templates. They are not extra official deliverables and should not be added to the submission bundle unless the required code/report structure calls for their evidence.

### 13.1 Research card template

```text
research_id:
title:
track_and_lead_relation:
owner_and_backup:
status: proposed | protocol-ready | pilot-supported | confirmed | integrated | frozen | stopped
PS_requirement_and_official_measure:
observed_failure_and_frequency:
closest_prior_work_and_exact_difference:
hypothesis_and_mechanism:
primary_development_outcome:
delta_useful_and_rationale:
guardrails_and_epsilon:
data_sources_and_label_producers:
train_validation_confirmation_partitions:
human_data_permissions_and_firewall:
treatment_and_control:
matched_variables_and_intended_difference:
seeds_updates_audio_hours_compute_accounting:
selection_rule_and_stop_rule:
estimated_owner_GPU_and_native_review_cost:
preregistration_hash_and_timestamp:
run_ids_including_failures:
results_with_uncertainty_and_slice_counts:
alternative_explanations_tested:
decision_and_remaining_uncertainty:
integration_dependencies_and_deadline:
artifact_paths_and_reproduction_command:
```

### 13.2 Manual gap closure record

```text
gap_id:
type: empirical | human-expertise | engineering | organizer-ruling | team-input
why_it_matters:
current_evidence:
missing_evidence_or_decision:
owner_and_reviewer:
legal_method_to_close:
prohibited_shortcuts:
deadline_and_blocked_dependency:
independent_work_while_pending:
closure_artifact_and_date:
residual_uncertainty:
```

### 13.3 Weekly research review

Each owner submits one short record containing the question answered, complete run table, decisive examples, control validity, resource consumption and next decision. The review asks:

1. What did the experiment establish, and what remains conjecture?
2. Could data leakage, compute, a source shortcut, or selection bias explain it?
3. Does it affect an official measure or strengthen a concrete research claim?
4. Is the next experiment the cheapest way to resolve the main uncertainty?
5. Is the complete candidate, mandatory control and freeze schedule still protected?

For Track 2, keep report-only human outcomes out of the training-decision agenda. Use separate reporting records and the predetermined automatic decision procedure. After methods and decisions are locked, the final analysis may explain the human outcomes without pretending they were a tuning resource.

## 14. Completion and review checklist

This specification is ready for planning use. The research programme itself is complete only when the selected projects satisfy the following evidence checks:

- [ ] Each chosen research area has an owner, a nearest-prior-work note, a legal data path and a concrete hypothesis.
- [ ] P0 gaps have been closed or explicitly assigned a blocking decision; organizer rulings are distinguished from research results.
- [ ] Every lead claim has a matched comparison, and the required per-part/loop controls are complete.
- [ ] Human work has consent, competence, scope, sampling and independent-judgment records where applicable.
- [ ] Track 2 report-only data and external-auditor information have not entered training, targeting, prompt selection or checkpoint selection.
- [ ] Development diagnostics do not replace official scoring, sample selection, reference rules or output coverage.
- [ ] All attempted variants, negative results and material limitations are recorded.
- [ ] Each model has measured quality/cost evidence and an honest frontier analysis; total consumed GPU-hours includes failed, baseline and control runs.
- [ ] Resolved Q&A permissions are implemented consistently; QA-04/QA-18 qualifications and unsettled IP are not presented as settled rules.
- [ ] The central claim survives an appropriate held-out test or is explicitly labelled exploratory.
- [ ] Claimed novelty is narrower than or equal to the actual evidence and distinguishes borrowed methods.
- [ ] The final candidate fits full-volume inference and has passed independent reproduction and recovery rehearsal.
- [ ] Actual team resources and calendar dates have replaced pending inputs before operational commitment.

The most valuable completed output is a traceable chain from a PS failure mode to a legal hypothesis, a controlled experiment, a measured result and a defensible decision. Keep that chain visible throughout implementation and reporting.
