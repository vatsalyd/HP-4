# Track 1 — Understand, build and defend a multilingual Indian voice system

**Version 1.0 · Prepared 23 October 2026 · Based on the revised 33-page statement**

## Start here: the technical words in ordinary language

| Term | What it means here | A concrete example |
|---|---|---|
| Problem statement / PS | The organizer's contract: what must work, what is submitted and how it is judged. | A good demo does not replace an output for every evaluation item. |
| Baseline | A credible starting system against which you explain your contribution. Some baselines are prescribed. | Part 3 uses the prescribed Sarvam-m prompt followed by your voice system before Part 3 training. |
| Controlled comparison | Two experiments differing in the contribution being investigated. | Train the same voice model on the prescribed baseline data and on your cleaned data. |
| Ablation | Remove one component to find out whether it helps. | Remove the language-verification stage while leaving transcript correction unchanged. |
| Novelty | A meaningful new method or a new, well-supported insight. It does not require inventing a whole architecture. | Showing when a language filter deletes the most useful conversational examples can be an insight. |
| Depth | Understanding why, where and when a method works or fails. | Explain its effect separately on Hindi contamination, noisy clips and rare pronunciation patterns. |
| Rigour | Evidence that the claimed cause really explains the result. | Matched training conditions, blind evaluation, uncertainty estimates and honest failures. |
| Lead part | The one Track 1 part where you investigate your strongest contribution deeply. | Choosing Part 3 as lead still requires working Parts 1, 2 and 4. |
| Checkpoint | The saved numerical parameters of a model at a particular training step. | A downloaded model name is insufficient: record its exact revision and file hashes. |
| Fine-tuning | Continuing training to change a pretrained model's behaviour. | Teaching a voice model the selected low-resource language. |
| LoRA / adapter | A relatively small set of trainable parameters attached to a larger model. | Adapt speaker conditioning without updating every model weight. This can reduce training cost; it does not guarantee quality. |
| Inference | Running the trained system to produce an answer. | Converting an unseen enrollment clip and text into speech. |
| Enrollment | The short recording that tells the system whose voice to reproduce. | A Tamil recording of at most 30 seconds used to generate Hindi. |
| Zero-shot cloning | Cloning an unseen speaker using a reference recording without separately training a model for that person. | A new speaker appears only at evaluation. Automated enrollment adaptation is also allowed, but is a different mechanism. |
| TTS / ASR / voice conversion | Text-to-speech; speech-to-text; changing the apparent speaker of existing speech. | Native Tamil TTS followed by conversion into the enrolled person's voice. |
| Speaker identity / accent / prosody | Who the person sounds like; how language sounds are pronounced; rhythm, pitch, pauses and emphasis. | The same person can speak native-sounding Tamil without retaining the pronunciation habits of their Hindi enrollment. |
| Code-switching | Moving between languages inside one utterance. | Hindi words surrounding an English product name. |
| Phoneme / minimal pair | A speech sound that distinguishes words; two words distinguished by a small sound difference. | Test whether the evaluator hears the intended word or its specified contrasting word. Native reviewers must validate the pair. |
| CER | Character error rate: insertions, deletions and substitutions divided by reference characters. Lower is better; it can exceed 1. | An ASR transcript with fewer errors is useful evidence of intelligibility, but not proof of correct accent or identity. |
| MOS / CMOS | An individual quality rating; a comparison between two recordings. | Here CMOS runs from −3 to +3. Positive means your recording is better. |
| Embedding / cosine similarity | A numerical representation of speech; a measure of similarity between two such representations. | WavLM provides an automatic speaker-similarity measurement. |
| Spearman correlation | Agreement in ordering rather than exact numerical scale. | Does your evaluator rank the clips similarly to listeners? |
| Confidence interval / bootstrap | A range expressing sampling uncertainty; repeatedly resample evaluation items to estimate it. | A small average gain with a wide interval is weak evidence for a broad claim. |
| Manifest / provenance | A machine-readable inventory; the history of where each item came from. | Audio hash, transcript, source, filtering decision and license. |
| Freeze / hash / seed | Lock the recipe; fingerprint the files; fix reproducible randomness. | Hash the full Part 1 manifests before organizers reveal which rows will be sampled. |
| Pareto frontier | Configurations for which none of your other tested configurations is at least as good while using no more resources. | A smaller model with nearly equal quality may be useful even if the largest has the highest score. |

## How to read the evidence in this guide

**[Rule]** means a requirement in the revised PS, cited by PDF page. **[Clarification]** means an organizer answer compatible with that revision. **[Published evidence]** means a feature documented by a model's authors, not a measurement by our team. **[Proposal]** means a design or experiment worth testing. Numerical examples are illustrative, not results.

The source order is: the revised statement and the supplied Discord clarification; compatible organizer Q&A; supporting breakdown and earlier planning documents. Where Q&A conflicts with an explicit revised rule, use the revised rule. The release date, milestone calendar, available GPUs and actual team language coverage have not been supplied. Consequently, no candidate below is claimed to be approved, measured locally, or definitely eligible under the pre-release requirement.

Primary sources:

- **PS:** [InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf](../InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf), 33 pages. Page citations below refer to this file.
- **QA1:** [Track 1 organizer Q&A](../Rime%20Lab%20Doubt%20Session_%20Track%201%20Q%26A.pdf).
- **QA2:** [Track 2 organizer Q&A](../Rime%20Lab%20Doubt%20Session_%20Track%202%20Questions%20and%20Answers.pdf), used only for compatible shared clarifications.
- **Discord:** the message supplied in this conversation removes the model-size cap, requires open models for Part 3 training-data generation, and reiterates size/compute reporting and the GPU-hour tie-break. Its independent message URL and date were not supplied.

### The changes that must not be carried over from older plans

| Question | Current answer |
|---|---|
| Is there a 24B cap on Part 3 teachers? | **No.** Freeze every training-data-generating LLM's checkpoint, prompt and inference settings; report its size. Closed APIs cannot generate Part 3 training data. The fixed baseline still happens to be a 24B model. |
| Do results points depend on the fraction of a baseline gap closed? | **No.** Results use the absolute formulas below. Baselines remain mandatory evidence. |
| Who is the CMOS opponent? | Other teams for Part 1 voice and Part 2 naturalness/pronunciation, under the specified sampling rules. |
| Is one team enough for a Part 1 language? | The revised statement requires at least two teams per language. A lone team may be asked to change. |
| Must Part 3 include full human recordings of every reply? | The current contribution is replies, accepted readings and name recordings; do not import an old full-reply-recording requirement. |
| Does more model size earn novelty credit? | No. Method, insight, evidence and efficiency matter. Same rounded total: fewer reported total GPU-hours ranks higher. |

## Navigation

[Overall idea](#1-the-complete-idea-told-as-one-story) · [Scoring](#2-what-earns-points-and-what-that-implies) · [Part 1: data](#3-part-1--turn-an-unreliable-pool-into-useful-language-data) · [Part 2: cloning](#4-part-2--keep-the-speaker-change-the-language) · [Part 3: reading](#5-part-3--make-the-voice-say-the-intended-words) · [Part 4: evaluator](#6-part-4--build-an-evaluator-that-listens-to-the-right-things) · [Choose a lead](#7-choosing-a-lead-without-pretending-there-is-a-universal-best-choice) · [Evidence](#8-the-evidence-package-that-makes-the-work-believable) · [Deliverables](#9-submission-and-milestone-map) · [Open checks](#10-what-still-requires-a-real-check) · [Research sources](#11-research-reading-tied-to-decisions)

## 1. The complete idea, told as one story

Imagine a person gives you a short recording. You must make that person speak Hindi, Tamil, Indian English and one much less resourced language. The text may be awkward agent text rather than a clean narration script: Romanized Hindi, mixed Tamil and English, names, amounts, phone numbers and identifiers. Finally, you must build an automatic evaluator that can detect whether the speech actually sounds right.

The four parts answer four different questions:

1. **Part 1 — Can we obtain trustworthy speech–text training pairs for the selected language?** The raw pool is imperfect. Better data should improve the actual voice, not just look clean in a spreadsheet.
2. **Part 2 — Can we preserve the person while changing the language?** Correct words in the wrong voice fail the purpose; a convincing voice speaking unintelligibly also fails.
3. **Part 3 — Can we say exactly what the agent meant?** A fluent sentence can still pronounce a name incorrectly, change a payment amount or corrupt an identifier.
4. **Part 4 — Can our automatic judge hear the failures people hear?** An evaluator that likes smooth audio but misses wrong consonants is insufficient.

**[Rule, pp. 3–12]** These are connected parts of one system. Every part must produce all required outputs. The selected language is tested through the cloned voice in Part 1; Hindi, Tamil and English cloning is measured in Part 2. Part 3 uses the same voice system, and Part 4 evaluates naturalness, pronunciation and speaker identity in Hindi and Tamil.

The central research tension is that improvements can conflict. Aggressive cleaning can remove useful speakers. Speaker conversion can damage pronunciation. A text normalizer can make speech smoother by silently changing meaning. A quality predictor can reward the artifacts of the particular generators it saw during training. Your job is to expose these conflicts and establish which intervention improves the whole system.

## 2. What earns points, and what that implies

### 2.1 The 100-point structure

| Stage | Criterion | Points |
|---|---|---:|
| Mid-term | Problem framing and prior work | 10 |
| Mid-term | Baselines and evaluation setup | 5 |
| Mid-term | Contributed test sets | 5 |
| Mid-term | Early results and revised plan | 10 |
| Final | Computed results | 20 |
| Final | Novelty and depth in the lead part | 14 |
| Final | Novelty and depth in the rest of the system | 6 |
| Final | Rigour | 10 |
| Final | Reproducibility | 10 |
| Presentation | Presentation | 8 |
| Presentation | Plain-language summary | 2 |

**[Rule, pp. 22–25]** Computed results are only 20 points. The other 80 depend on the documented work and judged anchors. Judges score those criteria from 0 to 4, then multiply the average score by the criterion's weight divided by 4. The old 0–4 *results* gap scheme is gone; the 0–4 *judged criterion* scheme remains.

A meaningful adaptation can meet the middle novelty anchor. A new method or insight investigated in depth can meet the highest anchor, including a clearly explained negative result. This is not a promise that an unsuccessful experiment automatically earns full marks. You must show a precise question, a suitable comparison, a trustworthy result and what was learned.

**Without a controlled comparison for the lead part, Rigour is capped at a judge score of 1: at most 2.5/10 points.** A weak experiment can therefore cost more than a small automatic-metric improvement gains. [Rule, p. 21, p. 25]

### 2.2 A compact map of the 20 results points

Let `clip01(x)` mean keep a value between 0 and 1.

| Part | Measure | Formula / weight |
|---|---|---|
| 1 | Pipeline precision | `2.5 × precision` |
| 1 | Voice preference | `2.5 × (mean CMOS + 3) / 6` |
| 2 | Speaker identity | `2 × mean_language clip01(our_similarity / real_similarity)` |
| 2 | Intelligibility | `1.5 × mean_language clip01((1 − our_CER) / (1 − real_CER))` |
| 2 | Naturalness | `0.75 × (mean CMOS + 3) / 6` |
| 2 | Pronunciation | `0.75 × (mean CMOS + 3) / 6` |
| 3 | Facts and names | `3 × correctly heard share` |
| 3 | Mixed-language reading | `2 × all-conditions-pass share` |
| 4 | Listener agreement | `3 × clip01(our_correlation / listener_correlation)` |
| 4 | Word identification | `1 × accuracy` |
| 4 | Pairwise ranking | `1 × accuracy` |

The chapter for each part explains the unit and averaging order. Do not replace those definitions with a convenient pooled average. Reference values in the Part 2 and Part 4 ratios are human-reference measurements, **not baseline scores**. If a reference denominator is nonpositive, the PS uses your own quality value clipped to [0,1] instead. A Track 1 CMOS measure with no opponent sharing eligible items receives half its weight. Missing any required system output makes **every measure in that part zero**. [Rule, p. 23]

**Illustration:** Raising Part 1 precision from 0.80 to 0.90 is worth 0.25 results points. Raising Part 3 fact correctness from 0.70 to 0.90 is worth 0.60. These calculations help prioritize measurable work, but do not price the novelty, rigour or test-set benefit of that work.

### 2.3 Cross-track scaling and compute

Let `A` be the best unscaled Track 1 results score and `B` the best Track 2 results score. Only the **20-point Track 1 results component** can be rescaled:

- If either best score is zero, no scaling.
- If `A < 0.75B`, multiply all Track 1 results scores by `0.75B/A`.
- Otherwise, if `B < 0.75A`, multiply all Track 1 results scores by `B/(0.75A)`.
- Otherwise, no scaling.

For example, best scores of 12 and 18 produce a Track 1 multiplier of 1.125. This is a correction after results, not a predictable advantage to exploit when selecting a track. The two tracks share five judges and one overall ranking. Ties after rounding the total to two decimals go to fewer total GPU-hours; remaining ties are resolved by judges. [Rule, pp. 23–25]

## 3. Part 1 — Turn an unreliable pool into useful language data

### 3.1 What the task really asks

You receive short recordings and transcripts from a specified Vaani pool. Some transcripts contain tags, alternate spellings, missing words or mismatches. Some recordings labeled as the selected language may actually be Hindi. The output of your pipeline is a set of audio–transcript pairs used to train the voice system.

There are two independent tests of success. A listener checks whether sampled pairs are correct, and a separate listening comparison checks whether your trained voice is good. A pipeline can excel at the first and fail at the second by retaining too little or too narrow a training set.

**[Rule, pp. 4–6]** Choose Bhojpuri, Chhattisgarhi, Magahi or Maithili. The statement distinguishes the whole audio pool from its much smaller transcribed portion:

| Language | Approximate total audio | Approximate audio with transcripts |
|---|---:|---:|
| Bhojpuri | 490 hours | 27 hours |
| Chhattisgarhi | 407 hours | 18 hours |
| Magahi | 111 hours | 6.5 hours |
| Maithili | 466 hours | 21 hours |

These are hours, not speaker counts, and not guaranteed clean training hours. The recordings are 16 kHz mono and mostly 2–11 seconds; each configuration occupies about 12–56 GB. The large untranscribed portion is a central opportunity: the pipeline can create trustworthy new transcripts for eligible raw audio, rather than only filtering the small existing transcribed subset. The prescribed baseline begins with existing nonempty transcripts, so expansion and cleaning can both contribute to a gain; isolate them in additional experiments if claiming which mechanism helped.

Use Vaani revision `9e6ed4f94f7060e633cbc500480623ae7521522c`, configuration `audio/<Language>`. Selected-language training speech must come from that pool. No external, synthetic or API-generated speech in that language. Text from other sources and speech in other languages are allowed. Public models released before the PS may be used even if their pretraining included the language. A model's pretraining allowance does not authorize adding new restricted-language speech during your own training.

### 3.2 The exact baseline you must preserve

There are **two linked baselines**, serving different questions.

**Baseline manifest — the prescribed cleaning recipe:**

1. Begin with all nonempty transcripts in the specified configuration.
2. Drop a transcript containing `[unintelligible]`, `[inaudible]` or `<UNKNOWN_SEGMENT>`, case-insensitively.
3. Remove other square- or angle-bracket tags, retaining words enclosed by paired tags.
4. Delete curly-braced text including its contents.
5. Delete `--`.
6. Collapse whitespace and drop newly empty transcripts. Make no other text changes.
7. Keep each remaining original audio clip once.

Both this baseline and your own full manifest need stable `pair_id`, transcript, audio path and SHA-256 audio hash; sort by `pair_id`. Do not repeat the same audio under different IDs in either manifest. Your manifest must describe the pairs actually used, not a polished audit-only subset. Freeze and submit both entire manifests. [Rule, pp. 5–6]

**Voice-gain baseline:** Train your same voice recipe using the baseline manifest instead of your improved manifest. Keep starting checkpoint, other data, seed, training steps, hyperparameters, checkpoint selection, inference and later training identical. This comparison establishes whether the data intervention helped. It is reported, but its score is not the denominator for official voice points.

You cannot create a different official Part 1 baseline. You can create additional diagnostic baselines: transcript-only cleaning, language filtering only, or a matched-hours subset. Those answer narrower research questions and supplement the prescribed pair.

### 3.3 A practical improvement pipeline, and why each step exists

**[Proposal] Start with diagnosis before correction.** Have native reviewers inspect a stratified development sample: multiple speakers, short/long clips, apparent Hindi contamination, code-mixing and tag-heavy text. Record *why* an item fails. A single quality score hides several distinct problems.

Next separate three decisions: Is this the right language? Is the audio usable? Does the transcript match the spoken words? A language detector should not decide transcript correctness, and an ASR disagreement should not automatically mean the human transcript is wrong.

Use a conservative first pipeline: remove demonstrably unusable audio, standardize permitted annotation artifacts, and record uncertain language/transcript cases for development auditing. The task asks for an **automated pipeline**: native review should establish development labels and validate its decisions, while the frozen production procedure applies its keep/drop/transcribe/repair policy automatically. Test an ASR transcription/correction stage with native verification on development data. Preserve native words in Devanagari and English words in Latin script, as required. If spelling varies, document a consistent accepted orthography rather than translating speech into a more familiar language.

Finally, select retained data while tracking hours, speakers, duration, language confidence and difficult word coverage. Precision and coverage should be separate plots. A threshold that yields a wonderful sample precision but discards almost every rare speaker is not obviously the right training choice.

| Design choice | Benefit | Cost / failure mode | Comparison that would decide |
|---|---|---|---|
| Drop doubtful pairs | Simple; limits erroneous supervision | Less data; rare accents may be removed disproportionately | Same training recipe on strict and moderate thresholds |
| Correct transcripts | Retains valuable speech | ASR may replace a local word with a plausible Hindi word | Blind native audit of original and corrected transcripts |
| Crop to aligned segments | Can salvage partly usable clips | Cut boundaries can damage phonemes and prosody | Compare word accuracy and downstream voice, including boundary errors |
| Balance speakers and phenomena | Prevents dominant easy speakers from taking over | More bookkeeping; repeated sampling can overfit scarce material | Match hours and steps while changing only sampling policy |
| Use a learned quality model | Scales decisions across the pool | May learn reviewer or domain biases | Hold out speakers and report each error category separately |

Treat segmentation or processed-audio policies as documented design choices; preserve the source-to-output mapping. The fixed baseline always retains original audio. Do not describe an undocumented transformation as an organizer requirement.

### 3.4 Exactly how Part 1 is evaluated

After the seed arrives, the prescribed selection procedure samples 200 pairs from each frozen manifest. If a manifest has fewer than 200, all its pairs are used and missing positions count as incorrect. A 100-pair perfectly clean manifest can therefore achieve at most 0.50 precision under this rule.

At least two native listeners inspect each pair once, blind to its pipeline. Correct means the text matches spoken words, the audio is clean and the speech belongs to the selected language rather than Hindi. Hindi or English words inside an otherwise valid sentence are acceptable. Tags are ignored; accepted word spellings count. A pair's score is the fraction of listeners calling it correct; precision averages those scores. [Rule, p. 6]

For voice, the seed selects 30 held-out sentences and an enrolled speaker from the pooled Part 2 contributions, preferably from a team working in another language; Appendix A defines the fallback. Your model speaks all selected sentences in that person's voice. At least ten native listeners compare your audio with neighboring teams in the seeded ring for your language. With two teams there is one opponent; otherwise there are up to two. A comparison is judged once and counts for both teams. Your score excludes sentences your team contributed.

If a version is unintelligible or fails speaker identity, it loses by 3. If both fail, the rating is zero. Thus a plausible voice that cannot speak the language is not saved by pleasant sound. Average CMOS over listeners, sentences and opponents, then apply the formula. Generate and report the voice-gain baseline on the same sentences as well. [Rule, p. 6; Appendix A, pp. 28–29]

### 3.5 Contribution and deliverables

Contribute **100 new sentences**, each 5–20 words, in the selected language: native Devanagari words and Latin-script English words. They must not come from Vaani or public text, must not be shared, and must never be used to train or tune your system. Store them in `inputs/sentences.csv` with `sentence_id` and `text`. Organizers screen unintelligible or wrong-language sentences before synthesis and replace them in seed order; if fewer than 30 remain, they use all eligible ones. [Rule, p. 5]

Keep the full baseline and improved manifests, source provenance, cleanup code, training recipes and frozen hashes. At outputs lock include the sampled pairs, the relevant synthesis outputs and baseline outputs. The 400 sampled pairs are an evaluation artifact; they do not replace the complete manifests in `code.zip`.

### 3.6 Strong lead opportunities and the proof each needs

**Opportunity A: distinguish language identity from transcription confidence.** Hypothesis: a separate language-verification stage reduces Hindi contamination without erasing code-mixed native speech. Compare the same pipeline with and without that stage. Report language mistakes, deleted valid speech, retained speaker coverage and downstream voice. Novelty is stronger if you explain the boundary cases, rather than merely adding a classifier.

**Opportunity B: precision is not the whole data-quality story.** Hypothesis: phonetic and speaker coverage explain voice gains beyond average pair precision. Compare equally sized subsets with different coverage, and separately compare each against the full prescribed baseline. A useful negative result might show that the most precise subset produces worse conversational speech because it removes difficult but important examples.

**Opportunity C: repair only when evidence supports repair.** Hypothesis: disagreement among transcript, ASR and alignment identifies clips where correction helps more than deletion. Test repair against deletion on the same flagged population. Count wrong corrections explicitly; otherwise a correction method can look good by silently turning minority-language words into Hindi.

The main bottleneck is qualified language judgment. An impressive model confidence score cannot replace a native check of whether the retained corpus is really the chosen language. Choose this as lead only if the team can obtain that judgment repeatedly, not just for one kickoff audit.

## 4. Part 2 — Keep the speaker, change the language

### 4.1 What has to survive a language change

The system receives an enrollment recording of at most 30 seconds in Hindi, Tamil or English and a new text. It should produce that speaker in Hindi, Tamil, Indian English and the Part 1 language. The identity must survive; the target-language pronunciation should sound native. Keeping the enrollment speaker's original accent is an optional research direction, supported by real reference speech, rather than the main pronunciation target. [Rule, p. 7]

These goals pull against each other. A representation that copies every acoustic detail may preserve identity while carrying the source accent into Tamil. A native Tamil synthesizer may pronounce perfectly but sound like its training speaker. Research should identify which information carries identity and which carries language-specific pronunciation.

### 4.2 Three implementable routes

| Route | What happens | Why try it | What can fail |
|---|---|---|---|
| Direct multilingual cloning | One pretrained model receives text and enrollment | Few components; preserves a coherent synthesis process | Claimed language coverage may be shallow; target-language pronunciation may inherit the source accent |
| Native TTS followed by voice conversion | Generate correct native speech, then change its speaker identity | Separates pronunciation from voice transfer; both routes are explicitly welcome | Conversion can distort consonants, timing or expressiveness; two stages add latency |
| Frozen automated enrollment adaptation | A fixed procedure trains small adapters from the enrollment, then synthesizes | Can specialize to a new speaker | Overfitting, source-language bias and evaluation-time cost; no manual per-speaker tuning is allowed |

**[Rule]** Automated enrollment adaptation, including LoRA, is allowed if its full procedure is frozen and works automatically for any new speaker. A human listening to an evaluation speaker and selecting the best adaptation settings would violate that premise. [PS p. 7]

### 4.3 Baseline candidates: what the evidence actually supports

The official baseline must be the **strongest eligible public cross-lingual cloner** with code and weights released before the PS, accepting no more than 30 seconds and supporting Hindi, Tamil and English. If no eligible system covers all three, judges approve the closest one. Approval is required within one week of release. [Rule, p. 20]

| Candidate | Documented capability | Practical role and limitation |
|---|---|---|
| [OmniVoice](https://github.com/k2-fsa/OmniVoice/) | Public cloning implementation, short-reference workflow and 24 kHz output. The [official language list](https://github.com/k2-fsa/OmniVoice/blob/master/docs/languages.md) includes Hindi, Tamil and English. Its authors warn of source-accent transfer. | A high-priority **eligibility candidate**, not an approved baseline. Its [model card](https://huggingface.co/k2-fsa/OmniVoice) distinguishes Apache-2.0 code from CC-BY-NC weights. Verify pre-release availability and six cross-language directions. |
| [IndicF5](https://huggingface.co/ai4bharat/IndicF5) | Reference-conditioned synthesis, with reference text, and support including Hindi and Tamil; English is not in its supported-language list. | Useful Indic cloning component and experiment. It does not by itself establish a full eligible three-language baseline. |
| [Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts) + [OpenVoice](https://github.com/myshell-ai/OpenVoice) | The first supports Hindi, Tamil and English description-conditioned synthesis. The second provides tone-colour conversion and cross-language conversion machinery. | A practical composite **development starting point** for the two-stage route. Preset speaker synthesis alone is not unseen-speaker cloning. Submit a composite baseline for explicit approval rather than assuming it meets the public-system requirement. |

**[Published evidence boundary]** These sources document components and interfaces. They do not prove your six-direction quality, compatibility, enrollment reliability or competition eligibility. The supplied release date is unknown. No local training or inference was run while preparing this guide.

How to establish your own working baseline:

1. Obtain consenting development speakers distinct from contributed evaluation speakers. Use the same ≤30-second input restriction.
2. Freeze one eligible candidate's revision, reference preprocessing and inference settings.
3. Run all six cross-language directions among Hindi, Tamil and English, then separately test the Part 1 language.
4. Measure identity and CER with the official tools; collect blind development judgments for naturalness and pronunciation.
5. Tabulate failures by enrollment language, target language, speaker and sentence type. Do not hide a failing direction in the overall mean.
6. Submit the strongest eligible candidate and first scores for approval. Keep your simpler in-house system as an additional control if it is scientifically useful.

“Build our own baseline” here means construct a reproducible starting implementation and controls. It does **not** mean replacing a stronger eligible public baseline with a deliberately weak homemade one.

### 4.4 Exact evaluation and why the reference matters

You synthesize every reference sentence for every other team's pooled speaker. The main automatic measures first average items within each target language, normalize against the real recordings in that language, clip, and then give Hindi, Tamil and English equal weight. [Rule, p. 8]

Speaker similarity uses `microsoft/wavlm-base-plus-sv`, comparing the enrollment with your output. The reference is enrollment versus the real target-language recording. Intelligibility uses `openai/whisper-large-v3`, forced to the sentence language. Before CER, apply Unicode NFC, lowercase, remove punctuation and collapse whitespace. Use the same process on real recordings. [Rule, p. 8, p. 20]

For naturalness and pronunciation, organizers select 25 items per language and up to three other Track 1 opponents. At least five native listeners compare outputs blind. Neither team in a comparison may have contributed that speaker. Naturalness asks whether it sounds like a real person; pronunciation asks how close the words sound to native target-language speech. These are **two separate CMOS judgments**. Human reference recordings are not their current scoring ceiling.

Illustration: a model can score well on WavLM because its timbre resembles enrollment, yet lose pronunciation CMOS because Tamil consonants are wrong. Another can have excellent ASR CER while sounding mechanical. A useful experiment measures all four dimensions instead of choosing whichever metric favors the method.

### 4.5 Required test set

Recruit three consenting multilingual adults not present in public datasets. One enrolls in Hindi, one in Tamil and one in English. Each contributes a 10–30-second enrollment and ten new 5–20-word reference sentences in **each of the other two languages**. That is **3 enrollment clips + 60 reference clips**. Quiet single-speaker mono WAV, at least 16 kHz and 16-bit. Speakers may be external to the team; an accent in a non-native language is acceptable. The sentence texts may be reused across the three speakers. [Rule, pp. 7–8]

Put enrollment audio and sentence text in `inputs/`, real target recordings in `answers/`. Keep signed forms privately, available to judges; do not place them in the contributed archive. Evaluation-consent permission is not automatically permission to use those voices for unrelated training or publication.

### 4.6 Research opportunities and bottlenecks

**Identity–pronunciation separation:** Compare a direct model with a controlled speaker-conditioning modification, or compare native TTS before and after conversion. Keep text and enrollment identical. Show which phonetic errors conversion introduces. A claim of better identity without reporting pronunciation regressions is incomplete.

**Enrollment robustness:** Study 5-, 10-, 20- and 30-second development excerpts, quiet versus moderately imperfect input and different spoken content. This is a proposed research grid, not four official evaluation conditions. Use fixed excerpt rules. It reveals whether a method learned the speaker or simply benefits from a convenient prompt.

**Conversational delivery:** Hold speaker and words fixed while changing questions, politeness particles, pace or warmth. Assess whether the requested delivery is recognized without sacrificing identity or intelligibility. Optional expressiveness is worth pursuing after the required languages work.

**Compute-efficient adaptation:** Compare frozen cloning, speaker-adapter training and full fine-tuning where feasible. Count enrollment-time compute and failed runs. The defensible result may be that a small adapter achieves similar identity with less cost, or that adaptation consistently harms cross-language pronunciation.

The practical bottlenecks are finding a genuinely eligible strong baseline, obtaining multilingual consented references, and preventing improvements in one language from hiding regressions in another. Part 2 is an attractive lead for a team with speech-model training experience and good multilingual listening access; it is not merely a model-download exercise.

## 5. Part 3 — Make the voice say the intended words

### 5.1 Why fluent speech can still be wrong

Suppose the input says `₹2.5 cr`. The system might produce a smooth sentence but say an amount on the wrong scale. Suppose a Romanized Hindi sentence contains `the`: the right pronunciation depends on whether this is a Hindi word or the English article. An email address combines ordinary words, letters, digits and punctuation, each requiring a different reading decision.

This part is therefore about preserving **meaning and exact critical information through text interpretation and speech synthesis**. Good normalization is necessary but insufficient: the downstream voice can still mispronounce correctly normalized text. Conversely, perfect pronunciation of an incorrect rewrite is still a failure.

**[Rule, pp. 9–10]** The contribution must include weights that your team trains or fine-tunes. Prompts, rules and lookup tables alone do not qualify. They can accompany a learned component if a controlled comparison establishes what that trained component adds.

### 5.2 The fixed baseline, without shortcuts

Run `sarvamai/sarvam-m`, 24B parameters, revision `01534a53c46f2788e392dbb3d994e0fa8f04d3fd`, at 4-bit or higher precision. Use **the exact Appendix C prompt**, unchanged, as the only user message. Freeze model, tokenizer and chat template; add no system prompt; turn thinking off. Decode greedily with temperature 0, one beam, no repetition penalty and at most 1,024 new tokens. Strip special tokens and send only the newly generated text, unchanged, into the baseline voice system. [Rule, p. 9, p. 31]

That voice checkpoint is your final system **before Part 3 training**, with its own frozen hash. If Part 3 only trains a frontend, baseline and final can use the same voice checkpoint. If Part 3 fine-tunes the speech model, preserve its pre-Part-3 checkpoint. Do not compare a strong final voice with an unrelated weak baseline voice and attribute all improvement to text reading.

The 24B number identifies the fixed baseline; it does **not** cap your teacher or student. Every LLM generating Part 3 training data must be open, and its checkpoint, prompt, inference settings and size must be recorded and frozen. A closed API cannot supply these training labels. [Rule, p. 9, p. 21; supplied Discord clarification]

### 5.3 Practical designs and an in-house starting point

**Recommended first experiment [Proposal]: a learned frontend with a fixed voice backend.** Train a model to turn raw replies into the exact readable representation your existing voice system accepts. This isolates the reading problem and allows cheap text-level diagnosis before expensive speech evaluation.

Build a small, reviewed training specification first: raw reply; language spans; entities and their types; accepted reading; preserved meaning; source and label producer. Generate candidate rewrites with an open teacher, then validate facts deterministically where possible and inspect language/name cases with bilingual reviewers. A rule that checks whether every identifier character survives is a validator, not a substitute for the required trained contribution.

Train a compact encoder–decoder or adapt an open text model with documented Hindi/Tamil capability. The architecture is a proposal; no specific small model is assumed to be competent simply because it is multilingual. Compare it to the prescribed Sarvam pipeline, and to the same frontend before your special entity or language training.

| Design | Why it may help | Main tradeoff | Evidence needed |
|---|---|---|---|
| Learned rewrite to native-script text | Easier to inspect and correct; reuses Part 2 | One wrong rewrite becomes confidently spoken misinformation | Entity preservation, native review and final audio scores |
| Learned language spans plus pronunciation representation | Explicitly separates language choice from sounds | Requires a voice backend that accepts the representation | Contrast with direct rewrite on ambiguous Romanized words and names |
| End-to-end raw-text speech fine-tuning | Avoids frontend/backend mismatch; may preserve natural timing | Needs suitable speech supervision; harder to localize failures | Same initial voice model, with and without the training intervention |
| Streaming frontend with bounded lookahead | Can reduce time to first audio | Early ambiguous text may be committed incorrectly | Latency versus entity accuracy at several lookahead budgets |
| Word-level speech repair | Fixes one name without rereading the entire utterance | Audible seams, inconsistent prosody and timing | Name correctness plus blind detection of the edited region |

How to create your own diagnostic baseline: start with the unchanged Part 2 voice reading raw text; add a simple rule normalizer as a separate comparison; add the prescribed Sarvam baseline; then add the trained frontend. This ladder reveals whether gains come from any normalization, a strong teacher, or the learned contribution. Only the prescribed Sarvam pipeline is the official baseline.

### 5.4 The accepted-reading policy is part of the engineering target

**Amounts:** Use Indian number conventions such as lakh and crore, including natural fractional or decimal readings. For `₹2.5 cr`, a policy-compliant reading such as “two point five crore” is valid. “Twenty-five million” changes the stated scale and is not accepted by this policy, even though its mathematical value is equivalent. Do not read currency symbols literally.

**Dates and times:** Natural readings in either language of the pair are allowed. Speaking punctuation, such as “four colon thirty,” is not.

**IDs:** Letters use English letter names. Digits can be individual or natural pairs; repeated digits may use “double” or “triple.” A word/name portion of an email or UPI identifier can be spoken as that word. `@` can be “at” or “at the rate”; `.` is “dot.” Every character must be represented in order. This policy applies to IDs broadly, not just telephone numbers.

**Names:** The reference pronunciation recording is the authority. A familiar spelling does not entitle the system to replace the intended pronunciation. [Rule, Appendix B, pp. 30–31]

These rules are specific enough to build local tests. However, text matching alone is insufficient: the official listener writes the **words heard**, rather than converting them to digits. Your speech must make the reading audibly recoverable.

### 5.5 Exact evaluation

The seed selects 25 Hindi–English and 25 Tamil–English replies, none contributed by your team, and one pooled Part 2 speaker under Appendix A. Your final system and baseline produce the same 50 replies in that voice. At least five native listeners hear each version once, blind and mixed. [Rule, p. 10]

For facts and names, compute the fraction correct **within each listener's reply**, average listeners for that reply, then average replies. This gives a reply containing many entities the same overall reply weight as one containing few. Names are compared with the reference name audio. For other entities, accepted readings match the words in order while ignoring script, spelling, spacing and punctuation. An unlisted reading can still count if it follows Appendix B.

For mixed-language reading, the listener must answer yes to **all three**:

1. Every word uses its own language's sounds, including Indian English pronunciation.
2. The voice remains the same person across language boundaries.
3. The delivery sounds like a fluent bilingual speaker, without unnatural pauses, stress or flatness.

A reply passing two of three does not receive two-thirds credit for that listener; it fails the combined test. Report the three component answers locally to identify the bottleneck, but compute the official measure using the all-yes rule.

**Illustration:** A reply has four facts and one name. If a listener correctly hears four of the five, their fact score is 0.8. If the voice changes person at one language boundary, their mixed-language pass is zero regardless of the 0.8 fact score. These are distinct failure dimensions.

### 5.6 Contributions and the most promising research questions

Contribute **50 replies per language pair**, at most 40 words each, each containing at least one amount, date, time, ID or name. Hindi–English input is Latin-script; Tamil–English input uses Tamil script with Latin-script English. Provide accepted readings for every fact and consented reference audio for every name. Put replies in `inputs/`; readings and name audio in `answers/`. Full human recordings of all replies are not a current requirement. [Rule, pp. 9–10]

Promising lead questions include:

- **Can a small trained frontend preserve facts more reliably than a prompted large model?** Hold the voice fixed and use unseen entity strings and held-out domains, rather than merely new templates containing familiar IDs. Compare the same student with and without explicit entity-preservation training.
- **Where should pronunciation decisions happen?** Compare readable spelling, explicit language tags where supported, and phoneme conditioning. Evaluate both name accuracy and boundary naturalness. A representation that improves names but creates a pause at every switch is not an unqualified success.
- **How much context is necessary?** Measure an accuracy–latency curve for incremental reading. Include ambiguous prefixes and late-arriving units. Time the complete pipeline to its first audio on the same hardware as the complete baseline; preprocessing latency cannot be omitted.
- **Can formal-to-spoken rewriting preserve meaning and politeness?** Use bilingual review, entity invariance and controlled same-voice comparisons. Treat “more conversational” as a hypothesis to verify, not permission to paraphrase critical information freely.

The main bottlenecks are incorrect teacher labels, unseen names, ambiguous Romanized words and hidden frontend/backend incompatibility. A good development sheet records the raw text, expected reading, frontend output, audio judgment and failure stage for every error. This makes a negative result useful: it can show whether the limitation is text interpretation or acoustic realization.

## 6. Part 4 — Build an evaluator that listens to the right things

### 6.1 Why an ASR round trip is insufficient

The PS gives a concrete concern: a recognizer's language model can repair a mispronounced word into a plausible intended word. The resulting transcript looks correct even though a native listener heard the wrong sound. Similarly, a general sound-quality score may reward clean recording while missing wrong pronunciation or wrong speaker identity. [Rule/problem motivation, pp. 10–11]

Your evaluator therefore needs three distinct judgments: **naturalness**, **pronunciation**, and **speaker similarity**, in Hindi and Tamil. It also needs to choose which word was actually spoken on minimal-pair items. A single “overall quality” number cannot satisfy the output contract.

### 6.2 Interface and practical baselines

The command-line input CSV includes `clip_id`, `audio_path`, `language`, `text`, `reference_audio_path`, `target_word`, `contrast`. Irrelevant optional fields can be empty. Output one row for each required clip/criterion with `clip_id`, `criterion`, `score`; criterion names are `naturalness`, `pronunciation`, `speaker_similarity`. Minimal-pair items also require `predicted_word`: the **actual target word**, the **actual contrasting word**, or `unclear`. The baseline returns the same fields. [Rule, p. 11]

| Criterion | Practical baseline to bring for approval | Why it is informative | What it does not prove |
|---|---|---|---|
| Naturalness | [UTMOS pretrained predictor](https://github.com/sarulab-speech/UTMOS22) | Public code and a documented pretrained MOS-prediction workflow | Transfer to these Hindi/Tamil speakers and systems must be tested |
| Speaker similarity | [WavLM speaker-verification checkpoint](https://huggingface.co/microsoft/wavlm-base-plus-sv) with cosine similarity to the reference | An existing public speaker evaluator, also used in Part 2 | It may respond to channel or language; it is not a pronunciation judge |
| Pronunciation | A public ASR/phonetic evaluation method, with an explicitly documented scoring wrapper; test [IndicConformer](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) as one diagnostic component | Provides language-aware acoustic evidence and an interpretable starting error signal | Ordinary ASR CER is not a validated Hindi/Tamil pronunciation evaluator, and wrapping ASR does not automatically satisfy baseline approval |
| Minimal-pair word choice | Compare the acoustic support for the two supplied candidate words, with a development-calibrated `unclear` decision | Avoids unconstrained decoding when the question names two possibilities | Alignment can be wrong; a model may still use context to override acoustics |

**[Rule, p. 21]** Part 4 requires an existing public evaluator for each criterion. Obtain approval of the actual chosen baselines and wrappers; do not present a newly invented pronunciation score as an established public evaluator. The table identifies a workable investigation path and an explicit gap: a strong, suitable pronunciation baseline must be justified, not assumed.

To create an in-house baseline, wrap the approved public components into one deterministic CLI, map their outputs consistently, and add the required word prediction. Freeze that wrapper before testing your learned additions. Keep the raw component scores so a later failure can be traced. A monotonic rescaling of a quality score does not, by itself, improve Spearman ranking.

### 6.3 A credible learned evaluator

**[Proposal]** Use separate heads or modules for the three criteria. Naturalness can use audio representations; speaker identity needs the reference; pronunciation needs both audio and intended text. A minimal-pair module should inspect local acoustic evidence for the supplied contrast instead of relying only on a corrected transcript.

Train on diverse generators and human speech with native judgments. Split development by source system and speaker as well as utterance. Otherwise, the evaluator can learn “generator A usually sounds bad” instead of learning what a bad sound is. Keep system IDs and text-group IDs out of inference inputs; they belong in answer-side metadata for analysis and ranking.

Do not apply every listed phonetic contrast mechanically to both languages. The PS names aspiration, dental/retroflex distinctions, consonant doubling, vowel length and nasal vowels as relevant examples. Native reviewers should select valid language-specific words and contexts, check that the proposed contrast changes what is heard, and mark genuinely ambiguous items as unclear.

### 6.4 Exact scoring, including the awkward edge cases

**Agreement: 3 points.** Within each contributed set, language and criterion, use clips whose two human ratings differ by no more than one point. Compute Spearman correlation between your scores and the mean human rating. Average across qualifying sets for each criterion/language, then across the six combinations. Calculate the inter-listener reference correlation using the same structure. Divide your aggregate correlation by that reference and clip to [0,1]. [Rule, p. 12]

A set qualifies only with at least 30 usable clips, varying ratings from each listener and a varying mean-rating vector. Constant model scores yield zero correlation. In bootstrap resamples, a constant vector also yields zero; do not discard the difficult resample.

**Word identification: 1 point.** Use minimal-pair items where the two listeners agree, including agreement on `unclear`. Score your predicted actual word against that agreed label. An invalid prediction is wrong. Coverage needs at least ten agreed items in the language.

**Pairwise ranking: 1 point.** Compare same-text, same-language clips from different systems, when both listeners strictly prefer the same clip. For identity comparisons, both clips must share the same speaker reference. Count each eligible pair once. A predicted tie is wrong. Average accuracy for naturalness and speaker similarity. Coverage needs at least ten usable pairs for that criterion/language.

If no qualifying set exists for a criterion/language, omit that combination from the relevant average. If word identification or ranking has no qualifying data at all, transfer its points to agreement. If agreement is unavailable, divide five points equally among the remaining available measures. If all are unavailable, the neutral award is 2.5. **These are evaluation-data fallbacks, not permission for missing system outputs.** [Rule, p. 12]

### 6.5 Build the contributed set to survive those filters

Contribute **100–150 clips per language**, each at most 20 seconds, from at least three TTS systems plus human recordings. Your own system or a commercial API may supply one TTS source; identify sources. Include at least 20 minimal-pair items per language. Each clip occurrence counts as an item even when texts repeat. [Rule, p. 11]

Use repeated texts across systems deliberately: they create valid ranking comparisons. Use a shared target-speaker reference where identity rankings are intended. Include realistic variation in quality rather than only excellent audio; otherwise listener ratings may be constant and fail agreement coverage. Do not deliberately create meaningless garbage merely to manufacture easy separation.

Supply `answers/clip_metadata.csv` with `clip_id`, `system_id`, `text_id`. Organizers provide two independent 1–5 ratings per criterion and heard-word labels. Preserve disagreements. Review the mid-term coverage feedback and repair deficient coverage. A contribution meeting only the raw file count can still be unusable after the agreement filters.

### 6.6 Research opportunities with clear causal tests

**Acoustic evidence versus language-model correction:** Build items where a wrong pronunciation is contextually plausible or where context encourages the intended word. Compare an ASR-text score with an acoustic contrast score. A strong insight explains when ASR hides a real error and when the alternative is more reliable.

**Generalization to an unseen generator:** Train on several systems and hold one out. Compare ordinary random splitting with system-disjoint evaluation. If performance collapses, investigate whether the model learned source fingerprints. This experiment can be valuable even when it disproves a preferred architecture.

**Interpretable error localization:** Predict the word or sound responsible for a low pronunciation score. Compare quality judgments with and without localized acoustic evidence. Verify localization with native annotations, not just a plausible textual explanation.

**Uncertainty-aware word identification:** Test an `unclear` decision against forced binary classification. It should match human ambiguity, not become a way to avoid difficult examples. Report its confusion matrix, including false `unclear` predictions.

Part 4 is a strong lead if the team can build a high-quality annotation and analysis process. Its bottleneck is trustworthy supervision and generalization, rather than generating the largest quantity of synthetic examples.

## 7. Choosing a lead without pretending there is a universal best choice

| Lead | Evidence you need before committing | Strong contribution shape | Principal risk |
|---|---|---|---|
| Part 1 | Native review access; real contamination/transcription problems; a trainable voice recipe | A data intervention with measured downstream benefit and coverage analysis | Cleaning away the very variation the model needs |
| Part 2 | A runnable approved baseline; multilingual references; training capacity | Identity–pronunciation separation or efficient automated adaptation | Expensive experiments and difficult attribution across several modules |
| Part 3 | Baseline failures on real mixed text; bilingual reviewers; reliable entity labels | Learned preservation of facts/names, pronunciation control or measured streaming tradeoff | Attractive fluent outputs that silently change meaning |
| Part 4 | Valid minimal pairs; diverse speech sources; reproducible native judgments | An evaluator that detects errors existing metrics miss and generalizes to unseen systems | Learning source-system or annotation shortcuts |

**[Proposal]** Choose after a small failure audit in all four parts, not after reading model leaderboards. Pick the part with a consequential observed failure, a testable explanation, accessible evidence and an affordable controlled comparison. Give every other part a dependable implementation before spending most remaining compute on the lead.

An example defensible claim is: “At the same training budget, our data selection improves retained language correctness but does not improve voice preference; its removal of speaker diversity explains the failure.” An indefensible claim is: “Our pipeline is novel because it contains five models.”

## 8. The evidence package that makes the work believable

### 8.1 Separate the datasets by purpose

Keep training data, tuning/development data, a held-out research report set and contributed organizer evaluation material distinct. Never train on your own Part 1 contributed sentences. Never use organizer answer files or post-lock listener results to tune the frozen system. Track source, speaker, text and synthetic lineage so near-duplicates do not cross a split unnoticed.

Use blind local listening for development, but label it as local. **Organizers recruit and run official scored listening tests**; your own ratings cannot be substituted. Human effort is valuable for development error analysis, accepted readings and valid contributions. [Rule, pp. 19–20]

### 8.2 Make each experiment answer one sentence

For each part, write: “Holding ___ fixed, changing ___ should improve ___ because ___.” Then record the control, evaluation split, failure categories, compute and stopping rule before running it. If several things change at once, label the comparison as a full-system comparison and add a smaller ablation for the claimed mechanism.

For Part 1, reproduce the full prescribed voice-gain control, including later training. For Part 2, remove the conditioning/conversion contribution. For Part 3, preserve the pre-Part-3 voice checkpoint and also isolate any special learned component. For Part 4, remove the new feature/head while keeping the data and held-out audio fixed. [Rule, p. 21]

### 8.3 Reproduce the organizer's sampling, not an approximation

Appendix A specifies seeded SHA-256 ordering for selection and exact bootstrap keys. Track 1 uses 1,000 bootstrap replicates; interval endpoints are sorted zero-based positions 24 and 974, without interpolation. Use paired samples for comparable system/baseline outputs, separate precision populations where specified, and the prescribed language/set aggregation. Keep Part 4 qualifying sets and weights fixed through resampling. [Rule, pp. 28–30]

The provided fixture uses seed `123`, measure `facts_and_names`, replicate 1 and ten items: its first three sampled positions are **0, 8, 1**. Matching this fixture is a useful check before trusting the interval implementation. A different random library giving “roughly the same interval” is not the required deterministic procedure.

### 8.4 Report cost honestly

Log GPU type and count, elapsed active time, GPU-hours, data hours, model size, precision and every failed or baseline run. Also account for control experiments and automated enrollment adaptation. Keep actual totals separate from a projected production cost. The tie-break uses reported total GPU-hours, not only the final successful training job. [Rule, pp. 21, 24; QA2 Q6]

For each model, plot tested quality against model size and compute. A single measured configuration is a point, not evidence of a useful frontier. Prefer a small, intentional set of configurations: for example the same base with two adapter capacities or two training budgets, each with uncertainty and equal evaluation. Do not manufacture resource sweeps solely to make the plot look full.

## 9. Submission and milestone map

Dates are announced on Discord and have not been provided here. Let `R` be release, `M` mid-term, `F` freeze, `O` outputs lock and `E` end-term. These are organizer deadlines, not guessed calendar dates.

Track choice is binding. A lead or Part 1 language change needs judge approval before mid-term; after a language change, every language must still have at least two teams. An approved baseline can only be replaced by a stronger eligible one before freeze with judge approval. The PS gives judges two working days to answer requests, so leave that review time in the schedule. [PS p. 1]

| Deadline | Required evidence / artifact | What the team should have understood by then |
|---|---|---|
| Within one week of `R` | Confirm track, concise build/measure statement, lead, language, baselines and initial development scores; obtain baseline approval | Why the selected lead is feasible and where each baseline fails |
| Before `M`, with approval where required | Resolve any permitted lead/language change; track choice is binding | Language coverage and the at-least-two-teams rule |
| `M` | `report.pdf` ≤6 pages plus references; `results.csv`; `test_set.zip` with all four contributions | Running baselines, first comparisons, failure categories and a revised plan |
| `F` | `freeze.txt`: code commit, checkpoint hashes, commands, seeds and both full Part 1 manifest hashes | Complete output coverage and a reproducible recipe |
| After evaluation inputs/seed, by `O` | Generate all required outputs with frozen settings; upload `outputs.zip` and `outputs_hash.txt` | No hand-selected replacement outputs; correct item selection |
| `E` | Final `report.pdf`, `code.zip`, same `outputs.zip`, `evaluation.zip`, `data_manifest.csv`, `demo.mp4`, `summary.md` | Defensible contributions, limitations, reproducibility and compute accounting |

Final report: at most **8 double-column pages**, excluding references, plus at most **4 appendix pages**. Main text must contain the lead, results for every part and essential controls. Code must match the frozen commit, include pinned dependencies, prompts, seeds, batch/data order, scoring/sampling code, unchanged manifests and weight download links matching hashes. Provide a command for each headline result. [Rule, pp. 26–27]

The demo is at most **4 minutes**: a consented cloned voice in the Part 1 language and on a mixed-language reply, each next to baseline, plus a remaining failure. The summary is at most **one page**, understandable to a non-specialist. Use team ID, not institute identity; public repositories are released only after results. Do not add unrequested top-level submission files; place supporting evidence inside the permitted archives.

## 10. What still requires a real check

| Open item | Why the document cannot honestly decide it | Next evidence |
|---|---|---|
| Exact release and milestone dates | Not supplied | Organizer Discord dates |
| Part 2 baseline eligibility and approval | Candidate release dates must precede the actual PS, and measured language support matters | Frozen candidate evidence and judge approval |
| Best Part 1 language for this team | Depends on native access, other teams' choices and cleaned corpus quality | Native audit and organizer team allocation |
| Best lead | Depends on observed failures and available expertise | Small four-part audit and costed control designs |
| Pronunciation evaluator baseline | A public ASR checkpoint is not automatically a suitable existing evaluator | Method/license review, pilot evidence and baseline approval |
| Feasible model sizes | No GPU inventory or measurements supplied | Inference/training pilots recording peak memory and actual time |

These are missing observations, not excuses to keep the plan vague. Each has a specific evidence-producing next step.

## 11. Research reading tied to decisions

The links below are primary model/project sources or research papers. They suggest mechanisms to investigate; none establishes a local winning score.

| Source | Read it to answer | What to extract for an experiment |
|---|---|---|
| [OmniVoice paper](https://arxiv.org/abs/2604.00688) and [official implementation](https://github.com/k2-fsa/OmniVoice/) | Can a broad multilingual cloner be the starting point? | Conditioning design, reference constraints and accent transfer limitations |
| [IndicF5 model card](https://huggingface.co/ai4bharat/IndicF5) | What is available for reference-conditioned Indic synthesis? | Supported languages, reference-text requirement and adaptation interface |
| [Indic Parler-TTS model card](https://huggingface.co/ai4bharat/indic-parler-tts) | Can native-language synthesis be separated from voice conversion? | Description conditioning and speaker/language coverage |
| [OpenVoice implementation and linked paper](https://github.com/myshell-ai/OpenVoice) | How can tone-colour conversion transfer identity? | Where conversion can preserve or damage target pronunciation |
| [UTMOS paper and implementation](https://github.com/sarulab-speech/UTMOS22) | What does an established naturalness predictor actually learn? | Domain transfer, feature choices and an unchanged public baseline |
| [WavLM speaker-verification model](https://huggingface.co/microsoft/wavlm-base-plus-sv) | How is the official identity measurement instantiated? | Exact preprocessing and checkpoint requirements |
| [IndicConformer model](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) | What Indic acoustic evidence can support a pronunciation diagnostic? | Language/decoder choices and limits of unconstrained recognition |
| [Sarvam-m model](https://huggingface.co/sarvamai/sarvam-m) plus PS Appendix C | How do we reproduce the exact Part 3 baseline? | Pinned revision, template, thinking flag and decoding settings |

Model documentation was inspected on 23 October 2026. Pin revisions before implementation; current documentation can change. Source PDF SHA-256 fingerprints used for this guide:

| Source | SHA-256 |
|---|---|
| Revised PS | `4f9d1c94d8d8df54615a2009b920df7f086dfe41fcea132987eed6d44c7134d7` |
| Track 1 Q&A | `d6226830aff397632c061dababe8eb9855276fe3e306dc9901dba455793e8ba3` |
| Track 2 Q&A | `31870e0590371ea04684d264a79d026d049b37cdde0e8a87695574624608e279` |

For the other track, read [Track 2 — Deep Understanding Guide](Track_2_Deep_Understanding_Guide.md). Earlier execution and comparison documents are historical planning material wherever they disagree with this revision.
