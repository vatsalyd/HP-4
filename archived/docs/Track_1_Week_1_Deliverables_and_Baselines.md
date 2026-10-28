# Track 1 Week 1: deliverables, baseline runs and Discord submission

**Prepared 25 October 2026; updated with the supplied organizer Discord screenshot. Scope: the first-week commitment and baseline approval, not mid-term or final submission.**

## 1. The exact obligation

By **one week after the PS release**, confirm Track 1, explain what you will build and measure in two or three sentences, name one lead part, name the Part 1 language, and provide a baseline for every part with its first scores on your own development data. **Get those baselines approved by a judge on Discord within that week.** A list of model names without measured development results does not satisfy the stated requirement.

**Announced track-submission date: 26 October 2026**, as shown in the supplied Discord screenshot (S). The screenshot gives no cutoff time or timezone and does not independently give the original PS release timestamp. It repeats that the short proposal and Track 1 baseline/score information are due within the first week. For planning, prepare and post the complete Week 1 bundle by 26 October; this is the conservative operational target, while the date label itself explicitly refers to track submission. Do not count seven days from downloading a revised PDF. Judges say they answer within two working days. Posting a proposal and obtaining approval are different statuses; silence is not approval.

**The organizer explicitly says a full methodology is not required yet.** The Week 1 post is a short proposal explaining what you will build and how you will measure it, plus the Track 1 declarations, baselines and first development scores. The detailed method belongs in the mid-term report. The baseline cards and pilot protocols below are practical preparation/supporting evidence; submitting a full experimental methodology in Week 1 is not an extra requirement.

### Sources and how they were used

All four requested documents were read in full:

- **R:** [Rime (1).pdf](../Rime%20%281%29.pdf), 54 pages. Its Week 1 and baseline rules agree with C.
- **C:** [Clarified statement](../InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf), 33 pages.
- **Q:** [Track 1 Q&A](../Rime%20Lab%20Doubt%20Session_%20Track%201%20Q%26A.pdf), 3 pages. It adds no separate Week 1 submission bundle and does not waive initial scores or approval.
- **G:** [Track 1 Deep Understanding Guide](Track_1_Deep_Understanding_Guide.md), supporting explanation, not organizer authority. Its model suggestions are candidates, not approvals.
- **S:** [Supplied organizer Discord screenshot](../WhatsApp%20Image%202026-10-24%20at%209.43.16%20AM.jpeg). The quoted announcement gives the track-submission date as 26/10/2026. Ankit's visible response confirms the short proposal, lead part, Part 1 language, baselines with first development scores and judge approval; says the detailed method goes in the mid-term report; and states that a rejected or changed proposal costs no points. The screenshot does not show an exact date for Ankit's reply, a cutoff time/timezone or an original Discord message URL.

References below use PDF page numbers. Explicit current statements take precedence over incompatible older Q&A answers. The prescribed baselines and Week 1 obligations do not conflict between R and C.

### What the supplied Discord response settles

| Question | Organizer's answer in S |
|---|---|
| Is selecting a track alone sufficient? | No: also post a short build-and-measure proposal on Discord within the first week. |
| Is a full methodology required now? | No. The detailed method goes in the mid-term report. |
| Do Track 1 teams still need baselines and actual initial scores? | Yes: list a baseline for each part with first scores on your own development data. |
| Are lead and language required? | Yes: name the lead part and Part 1 language. |
| Do baselines need approval? | Yes: a judge approves them. |
| Is there a points penalty for a rejected or changed proposal? | The response explicitly says no. |
| Does that remove the rules on changing tracks, languages, leads or approved baselines? | The response does not explicitly remove those rules. Retain the specific PS change/approval restrictions. |

The response does not waive initial measurements or define a Week 1 sample-size/metric checklist. It also does not give a new judge-response deadline beyond the PDF's first-week approval requirement.

### Required Week 1 checklist

| Item | What to provide | Where | Source |
|---|---|---|---|
| Track | Explicitly confirm **Track 1: Multilingual Indian Voice System** | Organizer Discord / your team channel | R p. 4; C p. 1 |
| Build-and-measure statement | Two or three sentences describing the connected system, intended research contribution and how it will be evaluated | Discord | R p. 4; C p. 1 |
| Lead | Exactly one of Parts 1, 2, 3 or 4 as the lead research part | Discord | R pp. 4, 6; C pp. 1, 3 |
| Part 1 language | One of Bhojpuri, Chhattisgarhi, Magahi or Maithili | Discord | R pp. 8–9; C pp. 4–5 |
| Part 1 baseline | Prescribed baseline manifest **and** same-recipe voice training using it, with first development measurements and truthful run status | Discord proposal/results | R pp. 10–12, 31–32; C pp. 5–6, 20 |
| Part 2 baseline | Strongest eligible public cross-lingual cloner, identified precisely, with first development scores | Discord proposal/results | R pp. 31–32; C p. 20 |
| Part 3 baseline | Exact prescribed Sarvam-m rewriting recipe followed by your voice backend before Part 3 training, with first development scores | Discord proposal/results | R pp. 16–19, 48; C pp. 9–10, 31 |
| Part 4 baseline | Existing public evaluator for **each** of naturalness, pronunciation and speaker similarity; same required output fields; first development scores | Discord proposal/results | R pp. 20–23, 32; C pp. 11–12, 21 |
| Approval | Judge acceptance of the baseline choices/recipes for all four parts; retain the response/message link | Discord | R p. 31; C p. 20 |

The language needs at least two teams. If yours is the only team choosing it, a judge asks you to change. Track choice cannot change after confirmation. Lead/language changes need judge approval before mid-term; baseline changes need approval before freeze and must be to a stronger eligible baseline. [R pp. 4, 9; C pp. 1, 5] S says a rejected or changed proposal costs no points; this does not explicitly grant unrestricted changes to those binding choices.

## 2. What “provide a baseline” means in practice

A baseline is a **runnable reference method plus its measured behaviour**. It may be a processing pipeline, a training recipe or several evaluators. It is not necessarily one neural model, and it is not merely a link to a paper.

For each baseline, put the following information in your Discord proposal. The documents do not prescribe this exact card format; it is a concrete way to make the required baseline and first scores reviewable.

| Field | What to write |
|---|---|
| Identity | Part, baseline ID, exact model/method names and checkpoint revisions. Identify every stage in a composite pipeline. |
| Public availability | Public code and weight links, licenses, and release-date evidence where eligibility requires pre-PS release. Your own unpublished work stays private/team-ID-based. |
| Recipe | Inputs, preprocessing, inference/training settings, precision, seed, and the function of each component. |
| Development data | Language, source, number of items/speakers, source/consent status, split and selection method. Separate it from the held-out material you will contribute to organizers. |
| Measured results | Metric name, value and units, direction of improvement, number evaluated, measurement method and date/run ID. Separate languages. |
| Limitations | Unmeasured metrics, unsupported directions, failures, pilot-only training or missing references. Do not replace missing values with invented zeros. |
| Approval request | Ask the judge to approve this particular baseline/recipe for this part. Record whether the reply approves all criteria or only some. |

Keep code, commands, logs, input IDs, generated audio, predictions and local annotations internally so you can substantiate the figures. The Week 1 clause does **not** explicitly require uploading your complete code, weights, manifests or audio archive now. Mention evidence availability; use the Discord format requested by your organizers. No special Week 1 filename, PDF length, CSV schema or presentation format is specified.

All submitted models/baselines must be open and research-license-permitted; closed APIs are not eligible baseline components. Baselines must be reproducible and freezable. Model size has no cap. Begin logging baseline and failed-run GPU-hours now, because they count in total compute. [R pp. 31–32, 40; C pp. 20–21; Q p. 1]

## 3. Part 1: two linked baseline objects, not “an ASR model”

### What is fixed

Use `ARTPARK-IISc/Vaani`, configuration `audio/<YourLanguage>`, revision:

`9e6ed4f94f7060e633cbc500480623ae7521522c`

The **precision baseline** is the existing transcribed subset after this exact processing:

1. Start with every pool clip with a nonempty transcript.
2. Remove clips whose transcript contains `[unintelligible]`, `[inaudible]` or `<UNKNOWN_SEGMENT>`, in any letter case.
3. Delete other angle/square-bracket tags, keeping the words between paired tags.
4. Delete curly-braced text and its contents.
5. Delete `--`.
6. Collapse whitespace; drop transcripts that become empty; make no other changes.
7. Keep each remaining clip once, with its original audio.

The manifest records stable pair IDs, transcript, audio path and audio SHA-256, sorted by pair ID. Do not duplicate audio under different IDs. An ASR-generated transcript set or a more aggressively cleaned corpus is a separate experiment, not this fixed baseline. [R pp. 10–11; C pp. 5–6]

The **voice-gain baseline** is your voice system trained using that baseline manifest. Its comparison with your improved-data system must keep everything else the same: starting checkpoint, other data, seeds, hyperparameters, steps, checkpoint selection, inference and later training. Thus “we use model X” is not enough; identify what happens when X is trained on the prescribed baseline data. [R p. 12; C p. 6]

### What to do before the deadline

1. Select and declare the language; obtain access to the pinned Vaani configuration.
2. Implement the prescribed text filtering and produce the baseline manifest. Record pair count and audio hours. If your Week 1 pilot only processes part of the pool, label it a **pilot subset**, not the complete final manifest.
3. Select a reproducible development audit sample. Have native reviewers check exact spoken-word match, usable clean audio and membership in the chosen language rather than Hindi. Report the sample selection and reviewer count.
4. Calculate local pair precision: for each pair, the share of reviewers calling it correct; average over audited pairs. This is a **local development estimate**, not organizer precision.
5. Identify the voice starting checkpoint and training recipe that will consume this baseline data. Run an initial voice-training pilot where feasible and test on separate development sentences in a consented enrolled voice.
6. Report what was measured for that voice pilot: intelligibility and identity judgments, their protocol, sample counts, and any justified additional automatic diagnostic. Do not claim official cross-team CMOS now.

For the future final baseline, the full manifest represents the prescribed full population. Final audit sampling is 200 pairs per manifest after the organizer seed; the 200-pair rule is not a stated Week 1 audit minimum.

### Exactly what to tell the judge

> Part 1 language: `[language]`. Precision baseline: the prescribed Vaani transcript-cleaning recipe, with no extra corrections or audio processing, on revision `[revision]`. Processed population: `[full configuration / explicitly named pilot subset]`; retained `[N]` pairs, `[H]` hours. Local native audit: `[N_audit]` pairs, `[R]` reviewers, precision `[value]`, protocol `[brief description]`. Voice-gain baseline: `[starting checkpoint]`, trained on the baseline manifest using `[recipe/run ID]`; development voice results `[actual measurements and coverage]`. Current run limitations: `[none / exact unfinished work]`.

**Important:** Counts and hours describe the dataset; they are not precision or voice-quality scores. If voice training has not run, say that component is pending. The documents do not explicitly waive it because you have a manifest. They also do not specify that full final-scale convergence must be complete in Week 1. Present the actual pilot and seek acceptance of any partial coverage instead of silently declaring it complete.

## 4. Part 2: a public cross-lingual voice-cloning baseline

### What you must select

Select the strongest eligible public system you can run and freeze. It must:

- Have public code **and weights released before the PS**.
- Clone an unseen voice from **30 seconds or less**.
- Support Hindi, Tamil and English.

If no eligible system supports all three, a judge approves the closest system. The statement does not name one mandatory Part 2 model. The final Track 1 system also needs the selected Part 1 language, but that is not an additional fourth-language condition in the stated Part 2 public-baseline eligibility test. [R pp. 13, 31–32; C pp. 7, 20]

The guide's candidates are not approvals. You must identify the actual chosen checkpoint, demonstrate the eligible interface and get the judge's acceptance. A fixed-speaker TTS model that cannot clone the enrollment voice does not satisfy this baseline just because it speaks the three languages. Whisper and WavLM are measurement tools here, not the cloning baseline.

### What to run now

1. Use consented development enrollment clips with a maximum of 30 seconds. Record the actual durations.
2. Choose target texts and preserve the intended text as the reference. Prefer coverage of all six cross-language directions: Hindi→Tamil/English, Tamil→Hindi/English, English→Hindi/Tamil. This six-direction pilot is a practical coverage plan, not a stated Week 1 item quota.
3. Run the selected cloner and save the outputs with item/speaker IDs and settings.
4. Compute **WavLM cosine similarity** between enrollment and output using `microsoft/wavlm-base-plus-sv`.
5. Compute **CER** from `openai/whisper-large-v3`, forcing the target language; normalize reference and recognized text with NFC, lowercase, punctuation removal and whitespace collapse.
6. Report per-target-language means. If you have real same-speaker target-language recordings, compute the corresponding reference similarities/CER and report the normalized ratios too. Otherwise report raw measures and explicitly say the human-reference normalization was not measured.
7. If running local listening for naturalness/pronunciation, state the protocol and comparison partner. Do not label a local MOS test as official CMOS.

Official Part 2 quality normalization averages clipped ratios over Hindi, Tamil and English. Your similarity ratio is `similarity_generated / similarity_real`; intelligibility is `(1 − CER_generated) / (1 − CER_real)`. A nonpositive reference denominator follows the PS fallback. Keeping raw values in the Week 1 table makes the results interpretable even when a pilot lacks human references. [R p. 15; C pp. 8, 20, 23]

### Exactly what to tell the judge

> Part 2 baseline: `[public system, code version and checkpoint revision]`. Code: `[link]`; weights: `[link]`; license: `[license]`; public release evidence: `[date/link]`. Enrollment used: `[duration range]`; target languages tested: `[languages]`; directions tested: `[directions]`. Inference: `[precision, preprocessing, settings, seed]`. Development results: Hindi `[CER, WavLM similarity, N]`; Tamil `[...]`; English `[...]`. Real-reference normalization: `[measured values / unavailable]`. Local listening: `[results and protocol / not yet measured]`. Please approve this as our official Part 2 baseline.

Your proposed language-routed multi-model solution is a separate design decision. Describe it in the build plan, but do not automatically substitute that new team-assembled solution for the required public baseline. If proposing a composite as the baseline itself, request approval of that exact composition and demonstrate eligibility.

## 5. Part 3: fixed Sarvam-m plus the pre-Part-3 voice system

### The exact baseline

The baseline is **not just Sarvam-m**, and it is not an arbitrary TTS model reading raw text. It is:

`raw mixed-language reply → prescribed Sarvam-m rewrite → your voice backend without Part 3 reading training → speech`

Use:

- Model: `sarvamai/sarvam-m`.
- Revision: `01534a53c46f2788e392dbb3d994e0fa8f04d3fd`.
- Precision: **4-bit or higher**.
- Prompt: exact Appendix C prompt, unchanged, same for both language pairs.
- Conversation: the prompt is the only user message; no added system message; unchanged model chat template; thinking off.
- Generation: greedy, temperature 0, one beam, no repetition penalty, at most 1,024 new tokens.
- Forwarding: remove special tokens, take only newly generated text and send it to the voice backend unchanged.

The final comparison uses the final voice system's checkpoint **before Part 3 training**, separately hashed. If Part 3 changes only a frontend, the baseline and final voice weights can be identical. For Week 1, document the current pre-Part-3 development checkpoint and its status; do not pretend the final checkpoint already exists. [R pp. 16–17, 48; C pp. 9, 31]

### What to run now

1. Prepare separate development replies for both Hindi–English and Tamil–English. Hindi–English is Romanized/Latin-script Hindi mixed with English; Tamil–English uses Tamil script with Latin-script English.
2. Include amounts, dates/times, identifiers and names. Establish accepted readings before listening; for name tests, obtain consented pronunciation references.
3. Run the exact rewriting recipe and save both raw input and rewritten output.
4. Feed those rewrites into the documented cloned-voice backend. Save the audio. A rewrite-only run is a partial test, not an end-to-end Part 3 baseline run.
5. Have competent bilingual development reviewers transcribe the **words they hear** for facts and compare names to reference pronunciation. Calculate correct-fact/name share per listener per reply, average listeners, then replies.
6. Ask separately whether every word uses the right language's sounds, the voice stays the same person and delivery is natural. The mixed-language pass requires **all three** yes for a listener/reply; average pass shares over replies.
7. Report both language pairs separately and the combined result. Mark any text-only automatic checks as supplementary, not as substitutes for the audio-based measures.

The exact official pooled 50 replies and organizer listeners do not exist for your Week 1 pilot. The requirement is initial scores on **your own development data**. Do not wait for official evaluation inputs, and do not present local ratings as official results.

### Exactly what to tell the judge

> Part 3 baseline: the prescribed Sarvam-m revision at `[actual precision]`, Appendix C unchanged, thinking off and prescribed greedy decoding, followed by `[voice backend/current pre-Part-3 checkpoint]`. Development data: `[N_hi-en]` Hindi–English and `[N_ta-en]` Tamil–English replies, `[entity counts/types]`, `[reviewer count and protocol]`. Audio-based fact/name correctness: `[values]`; mixed-language all-three-pass rate: `[values]`. End-to-end status: `[run ID / exact missing stage]`. Backend and prompt settings are recorded for reproduction.

A larger or different LLM cannot replace this fixed baseline merely because model-size caps were removed. The no-cap rule concerns allowed models generally; the prescribed baseline identity remains fixed.

## 6. Part 4: cover all three criteria and the word-prediction contract

### What must be named

Part 4 needs an **existing public evaluator for each criterion**:

1. Naturalness.
2. Pronunciation accuracy.
3. Speaker similarity.

One public system can cover several criteria if it actually supports them; otherwise a wrapper can expose several evaluators under one interface. Identify which public method/checkpoint provides each criterion. The baseline must return the same output fields as your system, including word identification on minimal-pair items. [R pp. 20–23, 32; C pp. 11–12, 21]

The PS does not prescribe named Part 4 evaluators. G suggests UTMOS for naturalness and WavLM speaker verification for identity as candidates. It explicitly leaves a suitable pronunciation baseline to be established and approved. A plain ASR error score is not automatically an approved pronunciation evaluator, and a model name without a word-prediction procedure leaves the required output contract incomplete. Do not claim that the source documents already authorize a particular three-tool bundle.

This is a **selection that your team must resolve and submit**, not an ambiguity about the deliverable: all three criteria need an identified public baseline. If the pronunciation choice is unsettled, flag that exact missing selection to the judge now with the best justified candidate; do not label Part 4 complete.

### The baseline interface to implement

Input CSV fields:

```text
clip_id,audio_path,language,text,reference_audio_path,target_word,contrast
```

Output fields:

```text
clip_id,criterion,score,predicted_word
```

Use criterion names `naturalness`, `pronunciation`, `speaker_similarity`, with one row per clip and criterion. On minimal-pair items, `predicted_word` contains the **actual target word**, the **actual contrasting word**, or `unclear`, not the literal labels `target_word` and `contrast`. Non-minimal-pair items do not need a word prediction. [R pp. 20–21; C p. 11]

### What to run now

1. Assemble Hindi and Tamil development audio spanning multiple quality levels and source systems. Include same-text recordings from different systems, speaker references and valid minimal-pair examples.
2. Obtain independent development ratings for each criterion and heard-word labels. Keep system metadata and human answers separate from evaluator inputs.
3. Run the chosen public evaluators/wrapper, preserving per-clip scores and word predictions.
4. Measure **agreement**: Spearman correlation between predicted scores and human mean ratings, broken down by criterion and language. To mirror official qualifying analysis, use the PS disagreement filters and coverage rules; if the small pilot cannot support them, report the exploratory statistic with its actual sample size and limitation, not official normalized points.
5. Measure **word identification accuracy** against agreed heard words, including agreed `unclear`.
6. Measure **pairwise ranking accuracy** for naturalness and speaker similarity on eligible same-text pairs with consistent strict human preferences; identity pairs require the same reference. Predicted ties are wrong.
7. Report any unavailable combination explicitly, along with the measured combinations and a plan to fill the gap.

**Do not confuse evaluator output with evaluator performance.** “Average predicted naturalness = 3.8” describes what the evaluator thinks of that audio. It does not show that the evaluator is correct. Correlation or ranking against human judgment measures the evaluator's performance. A CLI run with no human labels proves output generation, not agreement with listeners.

### Exactly what to tell the judge

> Part 4 baselines: naturalness `[public evaluator/revision]`; pronunciation `[public evaluator/revision]`; speaker similarity `[public evaluator/revision]`; minimal-pair decision `[exact method and unclear rule]`. Public code/weights: `[links]`. Development set: Hindi `[N]`, Tamil `[N]`, `[systems/speakers]`. Human labels: `[reviewers, protocol and coverage]`. Initial results: `[criterion/language correlations]`, word accuracy `[values]`, ranking accuracy `[values]`. Unsupported or unmeasured cells: `[explicit list]`. Please approve the evaluators and the wrapper/word-decision procedure.

## 7. Initial scores: a concrete plan without inventing organizer requirements

### What the documents establish

- Real first development scores are required for every part.
- There is **no specified Week 1 minimum sample size**, required score threshold or full metric checklist.
- Official organizer listening and cross-team comparisons happen later.
- The documents do **not** explicitly say automatic-only scores are sufficient for Week 1.
- A model that has not run cannot honestly have an initial measured score. A planned value, training loss alone or a copied paper benchmark is not its measured task performance on your development data.

### Practical pilot scope if you have not established one

The counts below are **our suggested early pilot**, not organizer-mandated counts and not a guaranteed approval standard. Use existing valid development data if you already have it.

| Part | Suggested early pilot | Measurements to put in the proposal |
|---|---|---|
| 1 | Audit 30–50 baseline pairs with native review; test approximately 10 separate development sentences after a documented initial voice-training run | Pair precision, audit size/reviewer count, retained data statistics; separate voice intelligibility/identity observations with a numerical local protocol |
| 2 | Three enrollment examples covering HI/TA/EN; five texts in each of the other two target languages per speaker: 30 outputs total | CER and WavLM similarity by target language; real-reference values if available; any local listening results clearly labeled |
| 3 | Ten replies per language pair: 20 total, covering entity types | Audio-based fact/name correctness and mixed-language pass rate; reviewer counts; limitations by pair/type |
| 4 | Approximately 40 clips per language with quality variation, repeated texts and minimal pairs | Criterion/language correlation, word accuracy and ranking accuracy, with usable sample counts. Add items if official-style filters leave insufficient coverage |

A tiny pilot can demonstrate that a baseline runs and expose failures; it cannot establish a strong generalization claim. Show the actual uncertainty and coverage. The final Part 1 200-pair audit, final Part 2 25 listening items per language, final Part 3 25 replies per pair, and mid-term Part 4 contribution counts are **not automatically Week 1 quotas**.

### A useful result row

Use this as an internal/Discord table schema, not a claimed official CSV specification:

| Part | Baseline/run | Language/direction | Metric | Value and units | N items / speakers | Human reviewers / tool | Dev source/version | Status / limitation |
|---|---|---|---|---|---|---|---|---|
| `[part]` | `[ID]` | `[language]` | `[exact name]` | `[measured value]` | `[counts]` | `[method]` | `[dataset/split]` | `[measured / pending; reason]` |

Use `pending` or `not measured` for missing measurements, never an invented value. Those labels disclose incomplete work; they do not waive the first-score requirement. If a whole part has no meaningful development result, send the factual status and request an explicit acceptance/extension decision rather than claiming full compliance.

## 8. What is not due in Week 1 under these documents

| Item | Actual stated stage |
|---|---|
| Six-page `report.pdf` plus references | Mid-term |
| Formal `results.csv` containing baseline/current results | Mid-term; first scores themselves are already due on Discord in Week 1 |
| `test_set.zip` | Mid-term |
| Part 1's 100 contributed held-out sentences | Mid-term |
| Part 2's three speakers, three enrollment clips and 60 target reference clips | Mid-term |
| Part 3's 50 replies per pair, accepted readings and name recordings | Mid-term |
| Part 4's 100–150 clips per language and required metadata/coverage | Mid-term |
| `freeze.txt`, final checkpoint hashes and complete immutable Part 1 manifest hashes | Freeze |
| `outputs.zip` and `outputs_hash.txt` | Outputs lock; the same archive is used for end-term |
| Final report, `code.zip`, `evaluation.zip`, `data_manifest.csv`, demo and summary | End-term |
| Track 2's `round0.zip` | Never a Track 1 deliverable |

These later submission dates do not mean you can postpone every baseline run until mid-term: the Week 1 clause independently requires first development scores. You may need small consented development recordings now even though the full contributed speaker sets are due later. [R pp. 37–39; C pp. 26–27]

No Week 1 slide deck, fixed-page report, complete trained final system, completed novelty ablation or complete Pareto sweep is separately required in these documents. S explicitly confirms that a full methodology is not due now and the detailed method belongs in the mid-term report. Keep the supporting records from the beginning so later work is reproducible. Do not upload this checklist or arbitrary new files as extra formal competition deliverables; use the allowed submission channels and artifacts.

## 9. Copy-ready Discord structure

Replace every bracket with a real choice or result. This is a proposed message format, not an organizer form.

> **Team ID:** `[ID]`  
> **Track:** Track 1 — Multilingual Indian Voice System  
> **Lead part:** Part `[1/2/3/4]`  
> **Part 1 language:** `[Bhojpuri/Chhattisgarhi/Magahi/Maithili]`
>
> **Build and measurement plan (2–3 sentences):**  
> We will build a connected system that prepares `[language]` speech data, clones voices across Hindi/Tamil/Indian English/`[language]`, reads Hindi–English and Tamil–English agent text, and evaluates Hindi/Tamil speech. Our lead contribution is `[specific proposed method in the selected part]`, which we will test against `[baseline/control]` while holding `[relevant conditions]` fixed. We will measure `[lead measures]` and report the required development/evaluation measures for all four parts.
>
> **Baseline proposals and initial development results:**  
> **Part 1:** `[prescribed manifest recipe + voice-training recipe; actual scores, sample sizes and status]`  
> **Part 2:** `[public cloner, exact code/weight revisions, eligibility evidence; actual per-language results]`  
> **Part 3:** `[fixed Sarvam-m revision and Appendix C settings + current pre-Part-3 voice backend; actual results for both pairs]`  
> **Part 4:** `[public evaluator for each criterion + word-decision method; actual development agreement/accuracy results]`
>
> **Evidence and limitations:** `[public source links, development-set description, settings and specific unfinished measurements]`. Local listening results above are development measurements, not organizer-scored results.
>
> Please confirm approval of the baseline recipes for all four parts. `[If genuinely necessary: identify the exact partial measurement or candidate that needs an explicit decision.]`

Use the detailed baseline cards in Sections 3–6 below this short message if it becomes too long. Keep your institute name out of the submission; use team ID. Retain the judge's response for each part and resolve any conditional approval explicitly.

## 10. What to prioritize immediately near the deadline

1. **Use the announced 26 October 2026 track-submission date and check the existing Discord record for the cutoff time.** Prepare the full Week 1 post by that date as the conservative planning target; record what has already been declared and approved. The screenshot itself supplies no cutoff time/timezone, and a revised file does not reset the clock.
2. **Lock the declarations.** One track, one lead part, one Part 1 language, and the two- or three-sentence plan.
3. **Assign one baseline owner per part.** Each owner supplies the recipe, current measured scores, data counts, run evidence and exact gaps. The Part 1 owner covers both precision and voice-gain baselines; the Part 4 owner covers all three criteria and word prediction.
4. **Resolve the actual baseline choices.** Parts 1 and 3 are fixed recipes. Parts 2 and 4 need named eligible public choices and judge approval; model lists in G do not decide those choices for your team.
5. **Run the smallest honest, informative development pilot you can support.** Reuse shared voice infrastructure between Parts 1–3, while retaining distinct baseline identities and recipes. Keep your own contributed Part 1 test sentences out of training and tuning.
6. **Post real results promptly and ask for approval.** Judges have a two-working-day response window. If a component is not ready, identify it now; do not wait until the final minute or silently replace the requirement with a plan.
7. **Close the approval loop.** Store approval links, conditions and required changes. A submitted proposal is not an approved baseline.

### Final internal check

- [ ] Track, lead, language and concise plan are posted.
- [ ] Part 1's fixed transcript baseline and voice-gain training recipe are both identified.
- [ ] Part 2 is an eligible public cloner, with exact release/checkpoint evidence.
- [ ] Part 3 uses the fixed Sarvam-m revision, exact prompt/settings and documented voice backend.
- [ ] Part 4 identifies public baselines for all three criteria and its word-decision procedure.
- [ ] Every part has actual development measurements; missing cells are disclosed rather than disguised.
- [ ] All reported measurements identify the population, metric, sample count and method.
- [ ] Model/code links and research licenses can be checked; no closed API sits inside the baseline.
- [ ] New recording permissions and language-data restrictions are respected.
- [ ] Judges have explicitly approved the four baseline recipes, or the exact outstanding decisions are visibly pending.

### Boundary of certainty

The requirements, channel, prescribed recipes and later deadlines above are established by the documents. S adds a track-submission date of 26 October 2026, explicitly defers the detailed methodology to mid-term and says proposal rejection/change costs no points. The exact cutoff time/timezone, Week 1 sample size, metric completeness standard, attachment format and judge-specific acceptance of a partial pilot are not established. This checklist supplies a concrete way to present the work; it does not invent a waiver or certify an unreviewed baseline. No team experiments, scores or organizer approvals were available to verify in this document review.
