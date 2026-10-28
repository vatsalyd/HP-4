# Prerequisites, technology stack, skills, and research specification

> **Revision notice — 23 October 2026:** This earlier specification has not been fully migrated to the revised 33-page PS. Recheck model eligibility, resource/workload estimates and Track 2 data/training restrictions against the [new Track 1 guide](Track_1_Deep_Understanding_Guide.md) and [new Track 2 guide](Track_2_Deep_Understanding_Guide.md). Earlier size caps and conflicting rules below are superseded; model suggestions still need current license, revision and language checks.

**Rime, Inter IIT Tech Meet 15.0 | Preparation and capability plan for both tracks**

Version 1.1 · Prepared 20 October 2026 · Updated 21 October 2026 with organizer Q&A · Status: readiness specification, not a claim that the team or software environment already meets it

**Primary authority:** [Official problem statement](../Rime.pdf), abbreviated **PS**. The [supporting breakdown](../Rime_Inter_IIT_15_Complete_Breakdown_and_Strategy.pdf) provides ideas, subject to the official rules. PS references below use PDF page numbers.

Read PS together with the supplied organizer Q&A (**QA**). The [clarification log](Organizer_Clarifications_Log.md) links the source and distinguishes resolved permissions, provisional answers and team implementation choices. Shared rulings apply to both tracks; T1-specific permissions do not change T2 supervision restrictions.

Companion specifications:

- [Track 1 execution](Track_1_Execution_Spec.md)
- [Track 2 execution](Track_2_Execution_Spec.md)
- [Track comparison and selection](Track_Comparison_Spec.md)
- [Research opportunities, experiments, and manual gaps](Research_Opportunities_and_Manual_Gaps_Spec.md)

This document identifies what the team must understand, what it must be able to implement, which tools are fixed by the PS, which stack choices remain open, and which papers support useful experiments. Paper links and primary documentation were checked during preparation. These are annotated reading recommendations, not claims of independent reproduction of the papers.

## Navigation

1. [How to use this specification](#1-how-to-use-this-specification)
2. [Minimum readiness to attempt the PS](#2-minimum-readiness-to-attempt-the-ps)
3. [Shared theoretical prerequisites](#3-shared-theoretical-prerequisites)
4. [Shared engineering prerequisites](#4-shared-engineering-prerequisites)
5. [Track 1 skills and capability tests](#5-track-1-skills-and-capability-tests)
6. [Track 2 skills and capability tests](#6-track-2-skills-and-capability-tests)
7. [Required models and fixed evaluation stack](#7-required-models-and-fixed-evaluation-stack)
8. [Recommended implementation stacks](#8-recommended-implementation-stacks)
9. [Infrastructure and environment qualification](#9-infrastructure-and-environment-qualification)
10. [Team roles and ownership](#10-team-roles-and-ownership)
11. [Preparation schedule and practical exercises](#11-preparation-schedule-and-practical-exercises)
12. [Annotated research paper library](#12-annotated-research-paper-library)
13. [Reading routes by role](#13-reading-routes-by-role)
14. [Turning papers into defensible research](#14-turning-papers-into-defensible-research)
15. [Readiness checklist and decisions to fill later](#15-readiness-checklist-and-decisions-to-fill-later)

## 1. How to use this specification

The team does not need every member to master every topic. It does need a competent owner and a backup for every critical capability.

Use these labels:

| Label | Meaning |
|---|---|
| **PS-required** | Explicit competition requirement; the team's preferred stack cannot override it |
| **Core skill** | Capability needed to implement or evaluate the chosen track reliably |
| **Recommended** | Proposed default based on this task's needs; alternatives are allowed |
| **Conditional** | Needed only if the team adopts that method or infrastructure |
| **Research option** | Candidate direction that requires experiments, eligibility checks and budget |

Use these skill levels in staffing:

| Level | Observable competence |
|---|---|
| L0 | Has not yet used or explained the topic |
| L1 | Can explain it and run a provided example |
| L2 | Can modify, test and debug an implementation independently |
| L3 | Can design controlled experiments, identify failure modes and review another person's work |

“Watched a tutorial” is not an L2 demonstration. Use the practical tests in Sections 5, 6 and 11.

The milestones follow the existing specs: **R** release, **W=R+one week** confirmation, **M** mid-term, **F** freeze, **I** input release, **O** outputs lock, **E** end-term. Calendar dates, team size and compute remain pending the user's later information. Preparation deadlines are proposed internal gates, not organizer-announced dates.

## 2. Minimum readiness to attempt the PS

### 2.1 Shared readiness gates

Before committing to either track, establish:

1. **Research implementation:** at least one person can modify and train a PyTorch model, inspect losses/gradients and reproduce a checkpoint.
2. **Speech competence:** at least one person can inspect a waveform and spectrogram, identify preprocessing errors, and distinguish content, speaker identity, pronunciation and delivery.
3. **Evaluation competence:** at least one person can implement the exact official sampling, bootstrap, aggregation and score levels.
4. **Data discipline:** the team can trace every training example and label to a permitted source and keep evaluation data isolated.
5. **Language access:** competent Hindi/Tamil support, plus Track 1's English and selected low-resource language coverage.
6. **Model/data access:** the required checkpoints and datasets can actually be downloaded and run.
7. **Compute availability:** a pilot establishes that required baselines, main training, controls and final inference fit the schedule.
8. **Recording capacity:** contributors, consent, quiet recording space and quality checks are available before mid-term. QA p. 1 permits external speakers outside the eight-member roster and accented references; retain language qualifications, consent and measured ceilings.
9. **Release ownership:** someone owns frozen environments, hashes, complete outputs and submission packaging.

A research team with strong general machine learning but no speech/data/evaluation ownership is not yet ready. Likewise, a team that can run pretrained demos but cannot train controlled adaptations is not ready for the research requirements.

### 2.2 Track-specific minimum

| Capability | Track 1 | Track 2 |
|---|---|---|
| Main technical owners | Data pipeline, voice cloning, learned text frontend, speech evaluator | Captioner, generator, loop/provenance, evaluation |
| Training requirement to understand | P1 matched data substitution; P2/P3 adaptation; P3 must contain trained weights | At least two complete recursive C/G update rounds and matched control |
| Linguistic requirement | HI/TA/Indian English plus one of Bhojpuri, Chhattisgarhi, Magahi, Maithili | HI/TA plus English speech-description literacy |
| Critical early feasibility demonstration | Clone/voice path supports required languages and connects to P1/P3 | Exact C0/G0 run and a two-round-plus-control budget is credible |
| Main scientific risk | Confounded component comparisons or evaluator shortcuts | Label drift, forbidden labels, unmatched control or protected-dev leakage |
| Main operational risk | Four working components with shared checkpoint dependencies | Sequential large-model stages and repeated provenance bookkeeping |

These are capability requirements, not official head-count minima.

### 2.3 What is optional

A web application, REST service, mobile app, vector database, Kubernetes deployment and commercial speech API are not prerequisites. A command-line research system with reproducible experiments is sufficient for the specified deliverables.

Distributed training, custom CUDA kernels, a new tokenizer, a new speech codec, full-model pretraining and extra languages are conditional research/scale choices. Learn and adopt them only when the pilot identifies a concrete need.

## 3. Shared theoretical prerequisites

### 3.1 Mathematics and statistical reasoning

| Topic | Required understanding | Practical demonstration | Depth/owner |
|---|---|---|---|
| Linear algebra | Vectors, matrix products, projections, norms, cosine similarity, low-rank updates | Explain why cosine can change under phonetic/language variation without a speaker change | L2 model owners |
| Probability | Conditional probability, expectation, likelihood, entropy, confidence versus correctness | Identify why two ASR models agreeing does not prove the transcript is correct | L2 research/data |
| Optimization | Gradient descent, Adam-style optimizers, learning-rate schedules, regularization, gradient clipping | Diagnose exploding loss versus data/label corruption | L2 model owners; L3 lead |
| Ranking/correlation | Spearman, ties, constant vectors, within-set versus pooled correlations | Show that pooling different listener scales can change conclusions | L2 evaluation |
| Sampling/uncertainty | Paired/independent/clustered resampling, confidence intervals, effective sample size | Bootstrap groups rather than four correlated takes in Track 2 | L3 evaluation |
| Controlled experiments | Treatment/control, confounding, equal-budget comparisons, selection bias | Explain which differences the T2 control permits and which it forbids | L3 research lead |
| Calibration | Accuracy versus confidence, reliability curves, threshold calibration | Demonstrate a confidently wrong classifier | L2 lead/data/evaluator |
| Multi-objective reasoning | Quality/coverage/cost tradeoffs; guardrails | Show how better identity similarity can coexist with worse intelligibility | L2 all part owners |

The official bootstrap and score ladder are mandatory even if another statistical method appears preferable. Additional tests can supplement, not replace, the prescribed evaluation.

### 3.2 Deep learning

Core knowledge:

- Training versus inference mode; dropout, normalization, parameter freezing and gradient flow.
- Tokenization, attention, sequence masks, padding, variable-length batching and teacher forcing.
- Encoder-only, encoder-decoder and causal models; how their outputs and loss functions differ.
- Transfer learning, fine-tuning, adapters, checkpoint initialization and catastrophic forgetting.
- Autoregressive versus non-autoregressive generation.
- Representation learning for content, speaker and delivery information.
- Loss masking for absent/noisy fields; why an unavailable label is not a negative label.
- Data sampling and effective training exposure; why equal epochs are not equal steps on differently sized datasets.

Conditional knowledge:

- Flow matching/diffusion if selecting an F5-style synthesis backbone.
- Mixture-of-experts behavior for understanding C0 memory and routing.
- Ordinal classification for AVD ratings.
- Adversarial/domain-invariant learning if claiming speaker-language disentanglement.
- Distillation if training a smaller Track 2 student.

LoRA is a fine-tuning method, not a new speech architecture. Applying it is useful engineering; a research claim still needs a mechanism and controlled evidence.

### 3.3 Speech and audio signal processing

| Concept | Why it matters here | Failure to avoid |
|---|---|---|
| Sample rate and resampling | All model interfaces and fixed acoustic tools expect particular sampling | Relabelling 24 kHz samples as 16 kHz without resampling |
| PCM/float scaling and bit depth | Recording quality and loudness integrity | Clipping or changing amplitude during metric preparation |
| Mono/downmix policy | Required mono inputs and consistent tools | Different channel averaging policies across baseline/system |
| STFT, spectrogram, mel features | Diagnose synthesis/filtering artifacts | Treating feature arrays from different rates/hops as equivalent |
| F0 and voicing | Pitch control and prosodic analysis | Treating unvoiced frames as F0=0 in the voiced median |
| Loudness versus amplitude | Track 2 LUFS control | Replacing integrated loudness with peak normalization |
| Speech rate | Track 2's exact Unicode-letter/trimmed-duration definition | Replacing official rate with words/minute |
| VAD, segmentation, alignment | P1 clean pairs and phonetic localization | Cropping consonants or assuming alignment guarantees pronunciation |
| SNR and enhancement artifacts | Data cleanliness | Removing aspirated consonant cues along with background noise |
| Duration/time coordinates | Non-speech events and augmentations | Keeping old timestamps after time stretching |
| Voice identity versus accent | Cross-lingual cloning | Optimizing enrollment accent when target pronunciation should be native-like |

A speech owner should be able to explain why changing pitch does not establish a particular emotion, and why an ASR transcript can hide pronunciation errors.

### 3.4 Indian-language and Unicode prerequisites

For Track 1, the team needs enough linguistic competence to distinguish language identity from script, transliteration from translation, and word spelling from pronunciation.

Required topics:

- Devanagari/Tamil combining characters, Unicode NFC, code points versus grapheme clusters.
- Hindi-English context ambiguity and Tamil-English mixed stems/suffixes.
- Indian number scales and natural bilingual amounts/dates/times.
- Character-order preservation for PNRs, UPI identifiers, phone and vehicle strings.
- Native-language phoneme inventories, aspiration, dental/retroflex distinctions, length/gemination and nasalization where relevant.
- Code-switch prosody and speaker continuity.
- Low-resource language versus Hindi contamination in the selected Vaani pool.

For Track 2, native listeners and team reviewers must understand delivery contrasts beyond pitch/rate/loudness. Arousal, valence and dominance are distinct attributes; “loud” is not a sufficient label for “angry” or “assertive.”

## 4. Shared engineering prerequisites

### 4.1 Python and data processing

An L2 contributor should be able to:

1. Write an importable package and CLI rather than a notebook requiring manual cell order.
2. Parse and validate UTF-8 CSV/JSONL with stable IDs.
3. Process variable-length audio in bounded-memory batches.
4. Write atomic outputs and resume incomplete jobs without changing successful outputs.
5. Handle paths portably and separate configuration from code.
6. Add tests for meaningful failure cases.
7. Hash actual files and identify exact input/model/config versions.
8. Capture per-item runtime and error records.

Notebook exploration is useful; frozen generation and scoring must run from commands.

### 4.2 Model training and debugging

Required skill tests:

- Overfit a tiny permitted training subset as a plumbing test, then verify held-out behavior separately.
- Prove only intended adapter/head parameters receive gradients.
- Save and reload base+adapter assemblies with the same outputs.
- Resume a training run with optimizer/scheduler state and explain any nondeterminism.
- Distinguish CUDA OOM from host-RAM, disk, decoder and data-loader failures.
- Verify preprocessing is identical where a controlled comparison requires it.
- Report effective batch size, accumulation, optimizer steps and actual data exposure.

Avoid deriving a memory promise from a parameter count. Activations, optimizer states, audio encoders, sequence length and caches can dominate additional memory.

### 4.3 Git, environments and reproducibility

Core:

- Branching and review; reproducible commits; no hidden local code changes.
- Dependency locking with package versions and git revisions.
- Base checkpoint, adapter, tokenizer, config and vocoder hashes.
- Stable seed policy and exact command recording.
- Private experiment logs and portable model/artifact storage.
- Fresh-environment reproduction by a person other than the implementer.

PyTorch documents that reproducibility has platform/version limits; “set seed once” is not a complete strategy. Pin software/hardware behavior and test the actual workflow. [PyTorch reproducibility documentation](https://docs.pytorch.org/docs/stable/notes/randomness.html)

### 4.4 Data governance as an engineering skill

This work requires practical provenance, not merely a license column:

- Keep source audio and transformed descendants traceable.
- Separate training, tuning, protected report-only development, contributed tests and official tests.
- Identify label producer per field.
- Preserve original consent forms securely and publish only permitted artifacts.
- Remove institute identity from submitted files/media.
- Make allowed/forbidden source checks executable.

For Track 2, an otherwise strong model engineer who treats any available annotation as usable training data can invalidate the experimental design. Assign explicit ownership to this boundary.

### 4.5 Research communication

Every owner should be able to write:

```text
Problem -> hypothesis -> intervention -> matched control
-> measurements -> uncertainty -> failures -> conclusion
```

Use precise statements such as “the frontend reduced held-out amount errors under the same voice checkpoint.” Avoid “our pipeline is better” when multiple uncontrolled changes happened together.

The main report, demo and one-page summary need different levels of technical detail. Assign editing/rehearsal time rather than leaving communication until after experiments.

## 5. Track 1 skills and capability tests

### 5.1 Part 1: low-resource training data

| Skill | Required depth | Practical readiness test |
|---|---|---|
| Dataset acquisition and revision pinning | L2 | Retrieve a small pinned-language subset and reproduce its ID/hash manifest |
| Deterministic transcript cleanup | L2 | Implement all six official baseline steps and pass edge-case tests |
| Orthography and spoken-word annotation | L2 + native review | Define/cite a consistent spelling convention; native script for native words, Latin for English; exclude noise tags from text judgment while preserving audio-cleanliness checks (QA p. 2) |
| LID and dialect discrimination | L2, native support | Explain and inspect target-language/Hindi confusion without discarding legitimate code-mixing |
| ASR adaptation and confidence | L2 | Produce transcripts, compare confidence to observed errors, identify shared-model mistakes |
| VAD/alignment/quality filtering | L2 | Demonstrate no word-boundary truncation and document rejection reasons |
| Diversity-aware data selection | L2; L3 if lead | Compare quality/yield/speaker coverage at several thresholds |
| Matched training design | L3 | Two voice training configs differ only in the allowed P1 data substitution |

**Exercise:** build baseline and candidate manifests on a small permitted subset, plot retained hours and coverage, and train a small matched adaptation if compute allows. This exercise cannot substitute a subset for the official full prescribed baseline manifest at submission.

**Paper route:** R01, R05, R06, R24; R07 if the voice backbone uses flow matching.

### 5.2 Part 2: cross-lingual cloning

| Skill | Required depth | Practical readiness test |
|---|---|---|
| Reference-conditioned TTS | L2 | Generate from permitted enrollment audio without target-answer recordings |
| Speaker representations | L2 | Compute similarity and explain its limitations across languages |
| Multilingual tokenizer/phoneme handling | L2 | Demonstrate accepted representations for HI/TA/EN and selected language |
| Adaptation and forgetting control | L2 | Show new-language training does not silently break existing directions |
| Enrollment adaptation | Conditional L2 | Run a frozen <=30-second adaptation recipe on unseen speakers; reset state, exclude answer audio, log hashes/steps/cost, and compare with no adaptation (QA p. 2) |
| Voice conversion | Conditional L2 | Compare identity, clarity and latency before/after conversion |
| Disentanglement losses | Conditional L3 | Isolate language invariance from identity loss in an ablation |

**Exercise:** evaluate all six cross-language directions among HI/TA/EN, then selected-language synthesis from all three enrollment languages. Save failure examples, not only the best speaker.

**Paper route:** R02, R07, R08; R09 only if adopting adversarial conditioning.

QA p. 2 permits enrollment adaptation rather than requiring fully frozen weights throughout runtime. Freeze the procedure and initialization before inputs, following the [adaptation contract](Organizer_Clarifications_Log.md#4-enrollment-adaptation-implementation-contract); do not tune the recipe from evaluation outcomes. P2 reference sentences may repeat across the three speakers where applicable, but each required speaker/language recording must still exist.

### 5.3 Part 3: learned bilingual reading

| Skill | Required depth | Practical readiness test |
|---|---|---|
| Contextual sequence tagging/rewriting | L2 | Train a component that resolves contextual language ambiguity |
| Transliteration and script handling | L2, native support | Compare token-only and sentence-aware decisions |
| Number/ID semantic preservation | L2 | Detect lost digits, changed scales and reordered characters; accept phone-number double/triple forms only when digit expansion matches (QA p. 2) |
| Constrained expansion/WFSTs | Conditional L2 | Build amount/ID rules with adversarial unit tests |
| Training-data generation provenance | L2 | Preserve open-model/<=24B PS compliance; log total/active/combined counts and QA-04 ambiguity; use <=24B total per generator as the conservative plan |
| Learned-contribution ablation | L3 if lead | Same voice: rules-only, learned-only, hybrid and prescribed baseline |
| End-to-end timing | Conditional L2 | Measure complete time to first audio on matched hardware |

**Exercise:** make 20 private development replies per language pair spanning amounts, IDs, names and code-switches. Train a small model, preserve semantics, and compare with the exact prescribed baseline. These examples are separate from contributed tests.

A pure rules/prompt system fails the learned-contribution requirement even if individual number expansions are correct.

**Paper route:** R10, R11, R12, R13; R03 for efficient fine-tuning.

### 5.4 Part 4: automatic speech evaluation

| Skill | Required depth | Practical readiness test |
|---|---|---|
| MOS prediction and domain shift | L2 | Run a public evaluator and test whether it separates quality dimensions |
| Acoustic pronunciation scoring | L2; L3 if lead | Compare target versus contrast without assuming intended text is correct |
| Minimal-pair phonetics | L2 + native review | Build language-appropriate contrasts and distinguish target/contrast/unclear |
| Multi-head learning and calibration | L2 | Produce separate naturalness, pronunciation and identity scores |
| Evaluation strata/pair construction | L3 evaluation | Implement all coverage, strict-preference and constant-vector rules |
| Cross-system generalization | L3 if lead | Hold out a synthesis system and identify source shortcuts |

**Exercise:** on legally obtained private development audio, score the same text from multiple sources, generate the required CSV and compute correlation/ranking fixtures. Never pass answer-side `system_id` or human labels into the evaluator.

**Contribution-source competence:** QA p. 2 allows commercial APIs among P4 TTS sources with report attribution. Archive provider/model/settings/date and rendered audio. It also provisionally allows repeated minimal-pair occurrences, with an explicit request to double-check. Track occurrences separately from unique sentences/contrasts; confirm before relying on repetition for the minimum. These permissions do not extend to prohibited model/label uses elsewhere.

**Paper route:** R02, R14, R15, R16, R24.

## 6. Track 2 skills and capability tests

### 6.1 Captioner

Core capabilities:

- Run the exact C0 audio-only interface.
- Convert free text to valid AVD/emotion/timbre/event/description fields.
- Preserve missing/default values without inventing event times.
- Fine-tune adapters or a recorded student using permitted loop labels.
- Work with ordinal ratings, multi-label tags, timed events and text-generation losses.
- Detect confidence errors, collapse and label-distribution drift.

**Readiness test:** several Hindi/Tamil clips produce valid records; AVD is integer 1-5; description length is bounded; event times have provenance. A training smoke run changes intended parameters and reloaded output is traceable.

**Paper route:** R17, R19, R20, R21, R22, R24.

### 6.2 Generator

Core capabilities:

- Keep transcript and description inputs separate.
- Fine-tune the required generator lineage using current loop labels.
- Evaluate semantic delivery separately from measured pitch/rate/loudness.
- Handle deterministic augmentation and event timing after transformations.
- Protect intelligibility while changing delivery.
- Preserve exact conversion/settings across rounds and matched control.

**Readiness test:** generate the same transcript under contrasting descriptions, measure all three acoustic fields, inspect intelligibility, and explain when requested labels were not realized.

**Paper route:** R18, R19, R07 if considering another compatible model architecture as a later research option.

### 6.3 Loop and control

This is a separate core skill, not a minor wrapper around two training scripts.

The owner must:

1. Record C/G checkpoint ancestry for each round.
2. Key label caches by input hash, producer hash and conversion hash.
3. Force R2 main labels to come from C1.
4. Force control labels/simulations to remain C0/G0.
5. Match architecture, starting checkpoints, code, seeds, training steps, data budget, selectors and inference settings.
6. Keep requested synthetic targets distinct from estimated realized labels.
7. Record automatic selection rules before the round.
8. Keep the human-labelled report-only set out of training-data, prompt and checkpoint choices.
9. Complete and report at least two rounds.

**Readiness test:** run a tiny two-round plumbing experiment with intentionally distinct producer hashes and prove that stale C0 labels cannot masquerade as C1 labels. Produce a machine-readable main/control config diff.

**Paper route:** R19-R22, R23.

### 6.4 Evaluation

The evaluation owner needs L3 competence in:

- Grouped resampling: all four takes stay together.
- Per-set AVD correlation and human-coverage filters.
- One-to-one event matching, consensus boundaries and pooled F1.
- Equal language weighting.
- Fixed acoustic tools and amplitude preservation.
- Final/R0/control complete output inventories.

**Readiness test:** construct tiny synthetic fixtures that reveal the difference between clip and group bootstrap, pooled and per-clip F1, and missing target versus uncomputable output fields.

## 7. Required models and fixed evaluation stack

### 7.1 Do not replace these with convenient alternatives

| Component | PS-required identity/version | Applies to | Reference |
|---|---|---|---|
| Vaani pool | `ARTPARK-IISc/Vaani`, revision below | T1 P1; T2 pool | PS pp. 7,23 |
| Similarity | `microsoft/wavlm-base-plus-sv` | T1 P2 | PS pp. 13,30 |
| Intelligibility | `openai/whisper-large-v3` | T1 P2; T2 | PS pp. 13,26,30 |
| P3 rewriting baseline | `sarvamai/sarvam-m`, prescribed revision, >=4-bit | T1 P3 | PS pp. 14,47 |
| C0 | `Qwen/Qwen3-Omni-30B-A3B-Captioner`, prescribed revision | T2 | PS p. 23 |
| G0 | `ai4bharat/indic-parler-tts`, prescribed revision | T2 | PS p. 23 |
| Pitch/rate | `librosa==0.11.0` with Appendix E parameters | T2 | PS p. 50 |
| Loudness | `pyloudnorm==0.1.1`, `Meter(16000)` | T2 | PS p. 50 |
| Selection/bootstrap | Exact SHA-256 procedure and keys | Both | PS pp. 42-45,51 |

```text
Vaani:
9e6ed4f94f7060e633cbc500480623ae7521522c

Sarvam:
01534a53c46f2788e392dbb3d994e0fa8f04d3fd

Qwen captioner:
a2bd106cbf527db5676e79662674da22b0545ec0

Indic Parler:
660bc53c64ae83150613264111708a0465211237
```

Fixed revisions are competition constraints, not recommendations to use the newest release. For fixed metrics where PS does not give a model revision/complete decoding recipe, resolve and freeze those details with organizer guidance.

### 7.2 Official implementation references

- [Vaani dataset](https://huggingface.co/datasets/ARTPARK-IISc/Vaani): request required access and select the pinned revision/config.
- [WavLM speaker-verification checkpoint](https://huggingface.co/microsoft/wavlm-base-plus-sv): use the prescribed speaker model, not an arbitrary WavLM feature extractor.
- [Whisper large-v3 checkpoint](https://huggingface.co/openai/whisper-large-v3): preserve forced target language and exact normalization/scoring policy.
- [Sarvam model card](https://huggingface.co/sarvamai/sarvam-m): apply the PS's exact Appendix C prompt, template and greedy settings.
- [Qwen captioner model card](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Captioner): audio-only captioning interface; structure conversion is separate.
- [Indic Parler model card](https://huggingface.co/ai4bharat/indic-parler-tts): transcript and description inputs; freeze corresponding tokenizers.
- [librosa 0.11 pYIN](https://librosa.org/doc/0.11.0/generated/librosa.pyin.html) and [trimming](https://librosa.org/doc/0.11.0/generated/librosa.effects.trim.html): use PS values rather than defaults from a newer release.
- [pyloudnorm repository](https://github.com/csteinmetz1/pyloudnorm): freeze the PS-specified version and avoid amplitude normalization during scoring.

Track 1's P2/P4 scored baselines still require strongest-eligible selection and judge approval. A paper or model card in this document does not confer eligibility.

## 8. Recommended implementation stacks

### 8.1 Shared core

The following is a proposed architecture for research software. Except the fixed items above, versions must be selected through compatibility tests and then locked.

| Layer | Recommended default | Alternative / tradeoff |
|---|---|---|
| Training environment | Linux GPU machine with isolated model environments | WSL2/remote Linux from Windows; native Windows only after repository compatibility tests |
| Language | Python in the version supported by each model repo | Do not force the newest Python across older/custom speech libraries |
| Neural framework | PyTorch and model repository's supported implementation | Another framework adds conversion/reproduction work; use only for a specific gain |
| Model interfaces | Hugging Face Transformers where supported; official custom repository otherwise | A universal wrapper may hide incompatible tokenizers/interfaces |
| Efficient fine-tuning | PEFT/LoRA where the target modules are supported | Full fine-tuning for justified gain; custom adapters require save/load tests |
| Training launch | Single GPU first; Accelerate or native distributed PyTorch if needed | FSDP/DeepSpeed only after memory measurements justify complexity |
| Audio decoding | Explicit SoundFile/FFmpeg-based policy or pinned repo decoder | TorchAudio/TorchCodec if required; verify waveform/resampling parity |
| DSP | NumPy/SciPy, fixed librosa/pyloudnorm for official T2 measures | Other DSP tools only for supplementary processing |
| Data access | Hugging Face Hub/Datasets with revision and source IDs | Local manifest/download script if simpler or more stable |
| Tables | CSV/JSONL at boundaries; pandas or Polars internally | Parquet for large intermediate tables; convert to required submission format |
| Configuration | Typed YAML/JSON and validated schemas | Hydra when configuration composition is genuinely needed |
| Validation | pytest plus schema and protocol fixtures | Avoid testing only successful demo cases |
| Experiment tracking | Local structured logs, CSV and plots | Private MLflow or comparable tracker if already available; export portable evidence |
| Reproducibility | Git, lockfiles, SHA-256 inventories, checkpoint manifests | Containers for environment portability; they do not replace model/data hashes |
| Analysis | Matplotlib/Seaborn or equivalent static plots | Notebook dashboards are useful internally, not required submission files |

PEFT provides parameter-efficient adaptation tools, while Accelerate supports training/inference orchestration. Neither guarantees compatibility with every custom audio model. [PEFT documentation](https://huggingface.co/docs/peft/index), [Accelerate documentation](https://huggingface.co/docs/accelerate/index)

Audio-loading libraries and their decoding backends evolve; pin the chosen implementation and compare decoded waveforms when changing it. [Hugging Face audio loading documentation](https://huggingface.co/docs/datasets/audio_load)

### 8.2 Track 1 implementation map

| Part | Recommended initial stack | Conditional additions | Decision gate |
|---|---|---|---|
| P1 | Pinned Vaani loader; deterministic baseline cleanup; one ASR; simple audio/LID/confidence checks; source manifest | VAD, alignment, second ASR, calibrated ranking, mild enhancement | Keep additions only if precision/utility gain exceeds yield loss/cost |
| P2 | Judge-approved cloning baseline plus one trainable multilingual backbone/adapter path | Voice conversion or disentanglement | Must preserve all languages and match P1 data-only branch |
| P3 | Exact Sarvam baseline; compact trainable rewrite/tagger; explicit semantic checks | Pynini/FST expansion, streaming lookahead, phoneme frontend | Learned effect must be isolated; backend representation must be supported |
| P4 | Approved naturalness/pronunciation/identity evaluators with common CLI; one focused learned improvement | Acoustic contrast head, calibration, ensemble | Test unseen-system generalization and valid word predictions |
| Evaluation | WavLM, Whisper, exact PS scorer and bootstrap | Independent diagnostics/custom metrics | Preserve official measures and hidden-answer boundary |

Useful primary tool references:

- [Silero VAD](https://github.com/snakers4/silero-vad): optional speech-region detection; it does not identify the correct transcript or language.
- [F5-TTS implementation](https://github.com/SWivid/F5-TTS): candidate architecture code, not a guarantee of required language support or approved baseline status.
- [IndicF5 model](https://huggingface.co/ai4bharat/IndicF5): lists Hindi/Tamil among its supported Indian languages, but does not establish English support; requires reference speech/text handling.
- [Pynini source and documentation](https://github.com/google-research/opengrm/tree/main/opengrm/pynini): optional finite-state grammar layer alongside the trained P3 contribution.
- [UTMOS22](https://github.com/sarulab-speech/UTMOS22) and [NISQA](https://github.com/gabrielmittag/NISQA): candidate quality-estimation references; neither alone establishes all three P4 criteria and word-identification capability.

Do not add a denoiser, diarizer, aligner and three ASR families simply because they are available. Each adds runtime, dependencies and another possible source of systematic errors.

### 8.3 Track 2 implementation map

| Layer | Recommended initial stack | Why |
|---|---|---|
| C0 | Exact Qwen checkpoint and its supported audio interface | Mandatory baseline |
| C adaptation | Recorded adapter or compatible smaller-student training path | Reduces cost while preserving lineage when correctly implemented |
| G0/G updates | Exact Indic Parler initialization and supported training library | Direct baseline-to-update continuity |
| Conversion | Frozen deterministic parser or permitted frozen open text converter | Enforces Appendix E without changing rules each round |
| Transcript source | Public ASR, separately versioned | Vaani reference transcripts are not T2 training labels |
| Measured attributes | Fixed librosa/pyloudnorm code | Independent permitted acoustic evidence |
| Orchestration | Explicit round/branch state machine and immutable manifests | Prevents stale labels and accidental control mismatch |
| Synthetic targeting | Predeclared automatic policy over permissible signals | Keeps protected human-dev results out of data selection |
| Audit | Separate reports and storage | Other captioners cannot become label suppliers |
| Scoring | Group-aware official scorer and three-variant inventory | Final, R0 and control must all run |

Start from the [Qwen repository](https://github.com/QwenLM/Qwen3-Omni) and [Parler training/inference library](https://github.com/huggingface/parler-tts), while checking compatibility with the pinned competition checkpoint. A repository's current installation instructions may differ from the environment needed to reproduce an older revision.

Advanced serving engines such as vLLM are conditional throughput choices. Benchmark support for the exact captioner class and precision before replacing the reference inference path. Establish correctness first, then measure throughput.

### 8.4 Recommended environment separation

Plan separate environments if dependency requirements conflict:

```text
env-data/       pool processing, manifests, transcript cleanup
env-tts/        selected voice backbone or Indic Parler training/inference
env-caption/    Qwen captioner and later C updates
env-eval/       official scoring, fixed librosa/pyloudnorm, metric models
```

These are logical roles, not a requirement to maintain four environments. Share one when compatibility is demonstrated. Exchange WAV, UTF-8 CSV/JSONL and content hashes, not live in-memory objects requiring every dependency in one process.

Record Python, framework/CUDA versions, OS, audio backend, repository commits, model revisions, precision, custom kernels and lockfile per environment. Do not publish an untested `requirements.txt` as a supposedly working stack.

## 9. Infrastructure and environment qualification

### 9.1 Access prerequisites

Before W:

- Dataset/model accounts and any access approvals.
- GPU allocation that covers development and I-O, not just a one-day demo.
- Persistent storage with enough space for checkpoints, caches and locked outputs.
- Download bandwidth and credentials available to the release owner.
- Private repository/artifact store and a backup policy.
- Recording contributors, signed consent process and quiet recording location.
- Authorized team operator for Discord declarations and judge clarifications.

No particular cloud provider or paid tracking service is required. Prices and hardware purchases should be evaluated only after the team's resources and budget are supplied.

### 9.2 Capacity model

Measure a short representative batch before scaling:

```text
model/checkpoint; precision; GPU model/count; peak VRAM;
host RAM; input/audio length; batch size; wall time;
generated audio duration; disk output; failure rate.
```

Useful planning equations:

- Inference GPU-hours approximately = audio hours × real-time factor × number of GPUs.
- Training GPU-hours = measured update wall-hours × number of GPUs.
- Actual total GPU-hours includes all baseline, main, control, ablation, failed/interrupted and official-inference GPU work (QA p. 1); planned reserve is recorded separately until consumed.
- 16 kHz mono 16-bit decoded PCM is about 115.2 MB per hour before overhead.

A 24B model at 4-bit has approximately 12 GB of raw parameter bits in decimal units; this is not its full VRAM requirement. A 30B-class MoE does not have a 3B storage footprint merely because fewer experts are active for a token.

Use at least a 20% internal schedule reserve for reproduction/recovery where feasible. The actual reserve and scale must be revised from pilot measurements.

**Pareto-analysis readiness (QA p. 1):** for every model, assemble measured quality/cost operating points, parameter/precision settings, data exposure, GPU-hours, inference latency and peak memory, with uncertainty and comparable hardware. Identify dominated/nondominated points without inventing unmeasured performance; a fixed baseline is a measured reference point, not permission to vary its prescribed settings. Preserve mandatory controls. T2 operating-point selection uses permitted automatic validation only. See the [shared evidence procedure](Organizer_Clarifications_Log.md#3-required-quality-versus-compute-evidence).

### 9.3 Qualification test before training at scale

1. Load exact required checkpoint and tokenizer/config.
2. Run both language paths.
3. Verify audio decoding/rate/amplitude.
4. Run one training update where appropriate.
5. Save, reload and compare model assembly.
6. Run the same inference from a fresh process.
7. Confirm stable IDs and complete outputs.
8. Record numerical differences and their cause.
9. Validate a small full main/control comparison.
10. Freeze this working environment before expanding the dataset.

This catches incompatible libraries, accidental mixed checkpoints and preprocessing differences before they consume the training budget.

## 10. Team roles and ownership

### 10.1 Role map

| Role | Minimum demonstrated level | Main responsibility |
|---|---|---|
| Research lead | L3 experimental design; L2 chosen model area | Hypothesis, controls, scope, evidence and final claims |
| Speech/model owner | L2 training and speech DSP | Model updates, diagnosis and checkpoint lineage |
| Data/provenance owner | L2 engineering; L3 T2 label governance | Allowed sources, splits, manifests, removal rules |
| Evaluation owner | L3 statistics/protocol | Exact official scores, custom metrics, CI and coverage |
| Language/recording coordinator | Strong relevant language competence; L2 recording QA | Natural texts/delivery, consent and contribution quality |
| Release owner | L2 environments and automation | Hashes, clean reproduction, full outputs and packaging |

One person may hold multiple roles. A role cannot be left implicit. Appoint a backup for evaluation/release and checkpoint access.

### 10.2 Suggested distributions

**Track 1:** four part owners plus shared evaluation/release and language coordination. A six-to-eight-person planning model is useful if each can contribute substantially; it is not an official requirement.

**Track 2:** captioner owner, generator owner, loop/data owner, evaluation/release owner, with language/recording coordination covered. Four-to-six contributors can form a plausible planning model, subject to skill and compute.

If only one person understands the control or exact scoring, schedule a teach-back before mid-term. Reproduction should not depend on that person's terminal session.

### 10.3 Evidence-based staffing worksheet

```text
Name:
Primary role:
Backup role:
Current skill level:
Demonstrated artifact:
Missing capability:
Exercise to close the gap:
Deadline:
Reviewer:
```

Use this to assign work. Do not assign the P4 phonetic evaluator solely because someone has used a generic image classifier, or the T2 loop solely because someone can write a scheduler.

## 11. Preparation schedule and practical exercises

### 11.1 First-week triage

This is a readiness sprint for an ML-capable team, not a claim that a beginner can learn speech research in a week.

| When | Team-wide work | Track 1 work | Track 2 work |
|---|---|---|---|
| R to R+1d | Read PS/rubric, inventory skills, request access | Identify P1 native support and baseline candidates | Verify exact C0/G0 access and available memory |
| By R+2d | Audio/Unicode/scoring exercises | Baseline transcript cleanup and clone smoke test | C0 conversion and G0 generation smoke test |
| By R+3d | Measure throughput and write provenance schema | Six-direction language matrix; P3/P4 interface sample | Tiny main/control lineage simulation and cost estimate |
| By R+4d | Feasibility decision and lead hypothesis | Assign four owners and shared voice path | Confirm two-round/control schedule |
| By R+5d | Submit needed approval/clarification requests | Candidate P2/P4 baselines and language | Baseline/conversion/student interpretation questions |
| By W | Confirm required choices | Track, lead, baselines, P1 language | Track, captioner/generator lead, baselines |

If starting later than R, do not redefine the official W deadline. Resolve the actual status with organizers and use the remaining interval honestly.

### 11.2 Core exercises

| Exercise | Artifact | Pass condition | Deadline |
|---|---|---|---|
| Audio integrity | Decoder/resampler report on a few clips | Duration, rate, channels and amplitude understood; no accidental normalization | R+2d |
| Unicode/CER | Small fixture suite | NFC/lowercase/punctuation/whitespace behavior explicit; per-item averaging correct | Before baseline report |
| Bootstrap | Exact PS golden fixture | Seed 123, `facts_and_names`, r=1, n=10 yields 0,8,1 for draws 0,1,2 | R+3d |
| Training plumbing | Tiny permitted overfit/reload run | Intended weights change; reload works; held-out data stays separate | Before main adaptation |
| Provenance | Example-level manifest | Audio and each label field have source/producer hashes | Before training data enters pipeline |
| Control fairness | Config/budget diff | Only permitted treatment difference remains | Before interpreting any gain |
| Output coverage | Expected-versus-actual inventory | Missing/duplicate IDs fail validation | Before mid-term; rehearse again F-5d |
| Fresh reproduction | Independent rerun | Another member uses README and retrieved artifacts successfully | F-5d |

### 11.3 Role-specific learning blocks

**Data owner:** audio processing -> dataset/speaker splits -> ASR confidence -> filtering/selection -> manifest freeze. Produce a quality/yield plot and one documented failure where the model is confidently wrong.

**Voice owner:** conditioning and embeddings -> backbone training -> cross-language tests -> adaptation/control -> inference profiling. Produce a speaker/target-language matrix rather than a single impressive sample.

**Text owner:** Unicode/scripts -> contextual transliteration -> semantic field constraints -> trained model -> ablations. Produce a failure table for amounts, IDs, names and ambiguous words.

**Evaluator owner:** metrics/uncertainty -> acoustic contrasts -> schema/coverage -> held-out-system testing -> official scoring replay. Produce a constant-score/tie/missing-output test suite.

**T2 loop owner:** self-training concepts -> field-level permitted labels -> current-versus-R0 source switching -> cache invalidation -> grouped evaluation -> drift analysis. Produce a lineage graph and equal-budget comparison.

## 12. Annotated research paper library

Priority means reading priority, not permission to use the associated model or dataset:

- **A:** read before implementing the relevant baseline or lead idea.
- **B:** read when choosing between methods or designing controls.
- **C:** optional depth if adopting that specific approach.

Dates use first-paper/preprint year where helpful; later publication versions may differ. A paper available today may postdate the PS release. Reading it does not establish checkpoint eligibility. Use exact release evidence and judge approval where required.

### 12.1 Shared foundations and efficient adaptation

#### R01. Robust Speech Recognition via Large-Scale Weak Supervision

**Radford et al., 2022. Priority A for ASR/evaluation owners.**

[Paper](https://arxiv.org/abs/2212.04356)

Introduces Whisper's large-scale weakly supervised speech-recognition approach. Useful for understanding multilingual ASR transfer and the difference between transcript accuracy and acoustic pronunciation judgment.

**PS application:** P1 transcription candidates; fixed intelligibility measurements in T1/T2. Read training/task setup and robustness discussion. The paper is background; the PS specifically requires the `large-v3` metric checkpoint.

**Experiment to derive:** categorize ASR errors by language, noise and code-switches. Do not treat agreement with ASR as proof that a minimal-pair consonant was pronounced correctly.

#### R02. WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing

**Chen et al., 2021/2022. Priority A for T1 P2/P4.**

[Paper](https://arxiv.org/abs/2110.13900)

Studies representations serving speech content and non-ASR tasks, using masked prediction and denoising.

**PS application:** understand the family behind the prescribed speaker-verification model and potential acoustic representations for an evaluator. Read objectives and downstream evaluations.

**Experiment to derive:** inspect similarity across speakers and languages; compare identity gains against clarity. A general WavLM encoder is not interchangeable with the exact scored speaker-verification checkpoint.

#### R03. LoRA: Low-Rank Adaptation of Large Language Models

**Hu et al., 2021. Priority A if using adapters.**

[Paper](https://arxiv.org/abs/2106.09685)

Explains training low-rank weight updates while freezing the pretrained base.

**PS application:** candidate adaptation method for P3 and supported speech/captioning modules. Read parameterization, rank and target-layer experiments.

**Experiment to derive:** compare frozen, adapter-trained and—if affordable—full fine-tuned models under a defined budget. Verify target-module support and base+adapter checkpoint assembly. The paper's memory/quality results do not automatically transfer to custom speech architectures.

#### R04. QLoRA: Efficient Finetuning of Quantized LLMs

**Dettmers et al., 2023. Priority B; conditional on memory need.**

[Paper](https://arxiv.org/abs/2305.14314)

Studies low-rank adaptation with quantized frozen language-model weights.

**PS application:** evaluate whether supported quantization can make the chosen text/captioning adaptation feasible.

**Experiment to derive:** benchmark quality, peak memory and throughput for compatible precision choices. Do not assume the paper proves that all Qwen audio/MoE modules or TTS training paths support the same recipe. Preserve baseline/final precision rules.

### 12.2 Indic speech data and multilingual synthesis

#### R05. VAANI: Capturing the language landscape for an inclusive digital India

**2026 preprint. Priority A for data owners as source context.**

[Paper](https://arxiv.org/abs/2603.28714)

Describes the Vaani collection initiative and linguistic coverage.

**PS application:** understand spontaneous speech, geographic variation and dataset design before treating clips as clean studio speech.

**Experiment to derive:** stratify retained examples and errors by available source/speaker/geographic metadata. The current paper's dataset totals do not replace the pinned PS revision, its language subsets or its data restrictions. Its date also does not establish eligibility of any associated checkpoint.

#### R06. IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages

**Javed et al., 2024. Priority B for multilingual data design.**

[Paper](https://arxiv.org/abs/2403.01926)

Examines collection of diverse Indian-language speech and motivates broader coverage.

**PS application:** learn useful coverage and data-quality questions for recording and dataset analysis.

**Experiment to derive:** assess speaker, text and style diversity rather than reporting hours alone. This reading does not authorize external speech in T1's selected P1 language, or existing human labels as T2 training supervision.

#### R07. F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching

**Chen et al., 2024 preprint. Priority A if selecting this architecture family.**

[Paper](https://arxiv.org/abs/2410.06885)

Presents a flow-matching synthesis system with text-conditioning and sampling design relevant to reference-guided speech generation.

**PS application:** candidate backbone ideas for T1 cloning/adaptation; architectural context for synthesis owners.

**Experiment to derive:** controlled comparisons of conditioning, adaptation and inference steps with identity/clarity/latency measures. Published multilingual behavior does not establish native HI/TA/EN/P1-language support for a particular checkpoint.

#### R08. Voice Conversion With Just Nearest Neighbors

**Baas, van Niekerk and Kamper, 2023. Priority B for T1 P2 conversion route.**

[Paper](https://arxiv.org/abs/2305.18975)

Explores voice conversion through matching learned speech representations.

**PS application:** a concrete alternative to changing the TTS architecture for speaker identity.

**Experiment to derive:** compare native-voice synthesis before/after conversion with the same enrollment source. Measure content, speaker identity, latency and artifacts together. Conversion can import or damage cues needed for pronunciation.

#### R09. Domain-Adversarial Training of Neural Networks

**Ganin et al., 2015/2016. Priority C for disentanglement research.**

[Paper](https://arxiv.org/abs/1505.07818)

Introduces a way to learn task-useful representations while discouraging domain information through an adversarial objective.

**PS application:** conceptual basis for testing whether a speaker representation can reduce language leakage.

**Experiment to derive:** sweep the adversarial strength and measure both identity retention and target-language pronunciation. This paper is not evidence that suppressing language information will automatically preserve speaker identity in Indian speech.

### 12.3 Bilingual text, transliteration and factual reading

#### R10. Processing South Asian Languages Written in the Latin Script: the Dakshina Dataset

**Roark et al., 2020. Priority A for T1 P3.**

[Paper](https://aclanthology.org/2020.lrec-1.294/)

Describes romanization resources, including lexical and sentence-level relationships between Latin and native scripts.

**PS application:** understand training/evaluation choices for Hindi romanization and transliteration.

**Experiment to derive:** compare lexical conversion with context-aware conversion on held-out ambiguous words. Transliteration preserves a word across scripts; it is not translation or complete agent-text normalization.

#### R11. Aksharantar: Open Indic-language Transliteration datasets and models for the Next Billion Users

**Madhani et al., 2023. Priority A/B for T1 P3.**

[Paper](https://aclanthology.org/2023.findings-emnlp.4/)

Provides multilingual transliteration resources and models relevant to Indic text handling.

**PS application:** name/word transliteration candidates and multilingual coverage.

**Experiment to derive:** measure generalization to unseen name spellings and contextual ambiguity. Audit actual data licenses/splits; successful spelling conversion does not guarantee the voice model says the name correctly.

#### R12. Context-aware Transliteration of Romanized South Asian Languages

**2024. Priority A if P3 is the lead part.**

[Paper](https://aclanthology.org/2024.cl-2.2/)

Examines sentence context for resolving romanized language ambiguity.

**PS application:** a closer research neighbor for the learned contextual frontend than a token lookup table.

**Experiment to derive:** compare token-only, sentence-context and bounded-lookahead variants on the same private development split. Keep semantic preservation and complete speech latency visible; this paper alone does not solve mixed-language IDs or Indian amount reading.

#### R13. Pynini: A Python library for weighted finite-state grammar compilation

**Gorman, 2016. Priority B for hybrid P3.**

[Paper](https://aclanthology.org/W16-2409/)

Describes finite-state grammar construction useful for explicit text transformations.

**PS application:** controlled amount/date/ID expansion alongside a trained contextual component.

**Experiment to derive:** rules-only versus learned-only versus hybrid with an identical voice checkpoint. A Pynini grammar alone does not meet the PS's learned-contribution requirement.

### 12.4 Naturalness and pronunciation evaluation

#### R14. UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022

**Saeki et al., 2022. Priority A for T1 P4.**

[Paper](https://arxiv.org/abs/2204.02152)

Studies automatic prediction of human speech-quality ratings.

**PS application:** understand MOS-prediction baselines and acoustic representation choices.

**Experiment to derive:** test cross-system and cross-language generalization rather than only within-source fit. A naturalness predictor is not automatically a pronunciation judge or minimal-pair classifier.

#### R15. NISQA: A Deep CNN-Self-Attention Model for Multidimensional Speech Quality Prediction with Crowdsourced Datasets

**Mittag et al., 2021. Priority B for T1 P4/data QA.**

[Paper](https://arxiv.org/abs/2104.09494)

Examines quality prediction and several perceptual degradation dimensions.

**PS application:** compare quality estimation approaches and separate acoustic degradation from pronunciation.

**Experiment to derive:** test noise/distortion sensitivity and inspect transfer to synthetic Hindi/Tamil speech. Network-quality training conditions differ from the PS's native pronunciation and speaker-identity tasks.

#### R16. Phone-level pronunciation scoring and assessment for interactive language learning

**Witt and Young, 2000. Priority A for a phonetic P4 lead.**

[Publisher paper page](https://www.sciencedirect.com/science/article/pii/S0167639399000448). The abstract is indexed; full-text access may require an institutional subscription.

Develops likelihood-based phone-level goodness-of-pronunciation scoring.

**PS application:** foundational reasoning for acoustic pronunciation evidence beyond decoded ASR words.

**Experiment to derive:** compare target/contrast acoustic support and language-appropriate phonetic confusions. Its historical models/learner-speech setup are not a ready-made modern Hindi/Tamil implementation; alignment and phone inventory still need validation.

### 12.5 Captioning, description-conditioned synthesis and recursion

#### R17. Qwen3-Omni Technical Report

**Xu et al., 2025. Priority A for T2 captioner owner.**

[Paper](https://arxiv.org/abs/2509.17765)

Describes the multimodal model family and the captioner variant.

**PS application:** understand C0 architecture, representations and deployment implications. Pair the report with the exact captioner model card and supported interface.

**Experiment to derive:** analyze baseline caption omissions and consistency on permitted automatic probes. Do not substitute the general instruct model or assume all family interfaces accept the same inputs.

#### R18. Natural language guidance of high-fidelity text-to-speech with synthetic annotations

**Lyth and King, 2024. Priority A for T2 generator owner.**

[Paper](https://arxiv.org/abs/2402.01912)

Studies natural-language control of speech through descriptive annotations.

**PS application:** background for description-conditioned synthesis and the design lineage associated with Parler-style systems.

**Experiment to derive:** isolate which descriptive attributes the generator follows, under the same transcript and training budget. The paper's annotation pipeline is not blanket permission to introduce its label sources into Track 2.

#### R19. Listening while Speaking: Speech Chain by Deep Learning

**Tjandra, Sakti and Nakamura, 2017. Priority A for T2 research/loop owners.**

[Paper](https://arxiv.org/abs/1707.04879)

Explores a closed loop between recognition and synthesis using unlabelled data.

**PS application:** conceptual predecessor for mutually improving speech systems.

**Experiment to derive:** distinguish reciprocal improvement from ordinary additional training with a matched frozen-source control. Its ASR/TTS loop is different from the PS's paralinguistic captioner/generator loop; explain that difference in prior work.

#### R20. Self-training with Noisy Student improves ImageNet classification

**Xie et al., 2019/2020. Priority B for T2 pseudo-labeling.**

[Paper](https://arxiv.org/abs/1911.04252)

Studies teacher/student self-training with noise.

**PS application:** reason about pseudo-label confidence, teacher/student roles and robustness.

**Experiment to derive:** compare permitted confidence filtering and target noise at equal budgets. This is vision research, not direct evidence of speech-loop improvement; its supervised setup cannot override T2 label restrictions.

#### R21. FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence

**Sohn et al., 2020. Priority B for T2 filtering/consistency.**

[Paper](https://arxiv.org/abs/2001.07685)

Combines confidence-based pseudo-labeling with consistency across augmentations.

**PS application:** a template for testing automatic consistency signals on permitted loop data.

**Experiment to derive:** use attribute-specific perturbations and show when invariance assumptions fail. An audio transformation can preserve words while changing timbre or emotion; do not blindly copy image augmentations or require forbidden human labels.

#### R22. AI models collapse when trained on recursively generated data

**Shumailov et al., 2024. Priority A for T2 research lead.**

[Paper](https://www.nature.com/articles/s41586-024-07566-y)

Studies loss of distributional information under recursive generated-data training.

**PS application:** motivates monitoring rare-attribute coverage, drift and reliance on synthetic labels.

**Experiment to derive:** track real versus synthetic performance and category coverage across rounds. This does not prove the PS's mixed real-audio, grounded loop must collapse. The article page includes a later correction; consult the corrected record when citing.

### 12.6 Statistical testing and confidence

#### R23. The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing

**Dror et al., 2018. Priority A for evaluation/research leads.**

[Paper](https://aclanthology.org/P18-1128/)

Explains how task structure and metrics affect significance-testing choices.

**PS application:** develop sound reasoning about paired comparisons, evaluation units and uncertainty.

**Exercise to derive:** explain why P1 precision uses independent samples while T2 uses groups. Implement Appendix A/E exactly; the paper's broader recommendations do not replace the frozen competition protocol.

#### R24. On Calibration of Modern Neural Networks

**Guo et al., 2017. Priority B for confidence-based methods.**

[Paper](https://proceedings.mlr.press/v70/guo17a.html)

Studies the mismatch between neural confidence and correctness, including post-hoc calibration.

**PS application:** improve reasoning about ASR/LID filters, P4 uncertainty and T2 pseudo-label acceptance.

**Experiment to derive:** compare confidence histograms and reliability on an eligible held-out set. For Track 2, do not fit calibration or select thresholds on the protected human-labelled report-only set.

## 13. Reading routes by role

Do not assign all 24 papers to every person. Start with the smallest set that supports the person's decision.

| Role | First reading | Next if needed | Expected output |
|---|---|---|---|
| Team/research lead | PS rubric and track rules; R23 | Lead-part papers; R22 for T2 | Hypothesis/control matrix |
| T1 data owner | R01, R05 | R06, R24 | Data-selection experiment with quality/yield tradeoff |
| T1 voice owner | R02, R07 | R08, R09 | Architecture decision and matched ablation |
| T1 text owner | R10, R12 | R11, R13, R03 | Context-aware frontend plan and semantic tests |
| T1 evaluator owner | R02, R14, R16 | R15, R24 | Criterion-separated evaluator and contrast study |
| T2 captioner owner | R17, R19 | R20, R21, R24, R03 | Compatible update and legal label/filter policy |
| T2 generator owner | R18, R19 | R07, R03 | Controlled description-conditioning experiment |
| T2 loop owner | R19, R22 | R20, R21, R23 | Two-round/control lineage and drift analysis |
| Evaluation owner | PS Appendices A/E, R23 | R01/R02 and fixed-tool docs | Tested official scorer and uncertainty explanation |
| Release owner | Exact model/repo documentation | PyTorch reproducibility and environment docs | Clean, pinned setup and reproduction commands |

### 13.1 Fast starting sets

**Track 1 P3 lead:** R01, R02, R07, R10, R12, R13, R23, divided across owners. The P4 owner also reads R14/R16. This covers the system rather than overtraining everyone on one subproblem.

**Track 2 captioner lead:** R17, R18, R19, R21, R22, R23, divided across owners; add R03/R24 when the adapter/confidence design is chosen.

Read abstracts/figures first to identify relevance, then study method, data, controls and limitations in the selected papers. The first pass is triage; implementation requires reading the actual relevant method and code.

## 14. Turning papers into defensible research

### 14.1 Required reading note

For each paper used in a method or claim, write:

```text
Paper ID and exact version:
Problem studied:
Core mechanism:
Training data and supervision:
What is demonstrated:
What is not demonstrated:
Closest relation to our PS part:
Allowed adaptation under PS:
Controlled experiment:
Compute/dependency cost:
Failure prediction:
Decision: adopt / test / background only / reject
```

This prevents importing an impressive result without its assumptions.

### 14.2 Experiment cards

Example for T1 P3:

> Hypothesis: context resolves romanized word ambiguity that deterministic expansion cannot. Hold the voice checkpoint, test items and fact rules fixed. Compare learned-context on/off. Measure ambiguity errors, full-reply factual success, official-style bilingual reading diagnostics and complete latency. A gain caused only by a changed TTS checkpoint does not support the hypothesis.

Example for T2:

> Hypothesis: legal deterministic event grounding improves event recognition beyond equal-budget frozen-source self-training. Hold architecture, steps, seeds, candidate pool and conversion fixed; compare full method, no-grounding ablation and required control. Use automatic permissible probes for selection and the frozen human set only for reporting. Track event precision as well as recall to detect overprediction.

These are proposed experiments, not established novel contributions.

### 14.3 Rules for borrowing techniques

1. A useful research paper does not make its dataset legal for this PS.
2. A public checkpoint is not necessarily pre-PS eligible or a judge-approved baseline.
3. A pretrained model's original training data and the team's new training supervision are different questions; document both accurately.
4. Track 1 P1 forbids external/synthetic speech in its selected language.
5. Track 1 P3 retains its open-model/<=24B PS requirements under the conservative plan; QA-04 does not define total/active/combined counting. Obtain a targeted ruling only if a design relies on a broader interpretation.
6. Track 2 does not allow human emotion/description training labels or other captioners as label suppliers.
7. Track 2 human development labels cannot choose training data, prompts or checkpoints.
8. A paper's alternative metric cannot replace the fixed official metric.
9. Efficiency claims require matched hardware/settings and complete pipeline measurements.
10. Record negative outcomes and explain which assumption failed.
11. QA p. 1 permits improving an existing baseline without proposing a new architecture. Demonstrate correctness and contribution through evidence, not complexity.
12. IP ownership is explicitly unsettled (QA-07). Preserve authorship and third-party license records; do not assume competition IP transfer or grant rights that have not been established.

### 14.4 Research-to-milestone mapping

| Milestone | Required research preparation |
|---|---|
| Before W | Closest prior work for lead idea; baseline eligibility; feasible experiment |
| Before M | Working baseline, first measured adaptation, contribution test sets, revised plan |
| Before main training | Paper-derived method translated into exact config, allowed data and control |
| By F-14d | Complete main system and required control; no essential method still only a paper sketch |
| By F-7d | Lead ablations, custom-metric validation, failure analysis |
| By F-5d | Independent reproduction and complete protocol fixtures |
| Before E | Claims tied to measured evidence, accurate citations and limitations |

**Updated readiness actions:** produce the T1 orthography guide before pipeline scaling; qualify any enrollment adaptation before F; record small-pool/language-distance uncertainty without a minimum-team gate; finish per-model frontier evidence by F-7d. Recording permissions are resolved, but internal development-listening scope remains open. No external date/resource assumptions change.

## 15. Readiness checklist and decisions to fill later

### 15.1 Common checklist

- [ ] Named research, data, evaluation, language and release owners.
- [ ] Skill levels supported by practical artifacts.
- [ ] Required access approved and actual files retrieved.
- [ ] GPU availability measured and reserved through evaluation.
- [ ] Audio/Unicode fixtures pass.
- [ ] Training save/reload and parameter-update tests pass.
- [ ] Exact score/selection/bootstrap implementation reviewed.
- [ ] Consent and recording schedule feasible.
- [ ] Source, split and label provenance enforced.
- [ ] Lead-paper notes lead to a falsifiable hypothesis and control.
- [ ] Fresh-environment reproduction assigned to a second person.

### 15.2 Track 1 checklist

- [ ] Selected-language native support and two-team participation condition resolved.
- [ ] Exact P1 baseline-manifest recipe understood.
- [ ] P1 data-only voice-training comparison feasible.
- [ ] Required cloning language directions demonstrated or gaps explicitly resolved.
- [ ] Prescribed P3 baseline operational.
- [ ] P3 contribution includes trained weights with an ablation.
- [ ] P4 baseline choices, all criteria and word-label interface covered.
- [ ] Four contribution sets can be ready before M.

### 15.3 Track 2 checklist

- [ ] Exact C0/G0 work in the qualified environment.
- [ ] Conversions/settings frozen before R1.
- [ ] Protected human-labelled real-audio set frozen before R1.
- [ ] Legal per-field label-source policy enforced.
- [ ] Two complete recursive rounds fit the budget.
- [ ] Matched control is budgeted equally and has an owner.
- [ ] Stale-label caching cannot break the loop.
- [ ] Grouped bootstrap and event/AVD scoring fixtures pass.
- [ ] 200 contribution clips and disjoint describe/simulate speakers/sentences feasible.
- [ ] Final/R0/control inference fits I-O with reserve.

### 15.4 Inputs still needed

| Input | Why it is needed |
|---|---|
| Official release and milestone dates | Convert relative readiness gates into actual deadlines |
| Team size, availability and current skills | Assign owners and learning exercises realistically |
| Native-language coverage | Select Track 1 language and organize valid recordings |
| GPU type, count, VRAM and scheduled hours | Qualify models and size training/control experiments |
| CPU RAM, storage and bandwidth | Estimate data/preprocessing/checkpoint costs |
| Chosen track and lead preference | Reduce reading and implementation scope |
| Judge baseline/ambiguity rulings | Finalize eligibility and protocol details |

Until these arrive, use the capability tests and verified reading paths to prepare. The objective is to build the smallest reliable technical foundation that supports a complete, controlled and reproducible research submission.
