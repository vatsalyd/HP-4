# Discord clarifications — supplied organiser messages

**Updated:** 4 November 2026 · **Team:** IIT_9984 · **Source:** Discord messages and screenshot supplied by the user in this conversation.

This file records what organisers/company representatives **said on Discord**. It is not a summary of the problem statement or the Track 1 PDF Q&A. Those documents are separate references in this folder. Repeated replies are consolidated; participant proposals and unanswered questions do not become rules.

Dates and times below are the supplied Discord display values; **their timezone was not supplied**. “Yesterday” and time-only labels are retained when the copied label does not establish an absolute date; the date the user pasted a message is not proof of its posting date. The new explicit 28 October dates resolve the earlier relative labels for DC-18/DC-19 only. Historical deadlines are not new deadlines for current work. Message permalinks were not supplied. Quoted text is an excerpt; unquoted lists are summaries of the supplied messages.

**Scope:** this remains the Track 1 team's source log. Confirmed Track 2 replies in the latest supplied extract are preserved separately in [DC-29–33](#track-2-context) for completeness. They do not change our selected track, architecture or Track 1 permissions. Participant questions, team experiments and assistant interpretations are not organiser rules.

## Quick status index

| Topic | Supplied answer / status | Entry |
|---|---|---|
| Model-size cap | Removed; open-model P3 training-data generation and size/compute reporting remain | [DC-01](#dc-01) |
| Proposal / lead / language / baselines | Short proposal and first dev scores, named lead/language, baseline approval | [DC-02](#dc-02), [DC-09](#dc-09), [DC-10](#dc-10) |
| Dev data, scores, size and timing | Legal data of our choice, specified automatic measures, small disclosed listening/proxy checks, no size quota | [DC-03–06](#dc-03) |
| Accent | Native-like target pronunciation by default; accent preservation optional novelty | [DC-07](#dc-07) |
| Language “support” | Supplied wording explicitly labelled a suggested answer | [DC-08](#dc-08) |
| Non-commercial licence | Acceptable if it permits research; public runnable code/weights still required | [DC-13](#dc-13) |
| Cross-track normalization | Organisers confirmed the existing criteria remain; alternatives were not adopted | [DC-14](#dc-14) |
| Baseline Drive contents | Relevant milestone material; progress/reference collection, not formally scored | [DC-15](#dc-15) |
| Drive access | Organiser address followed by five company addresses; historical 27 October deadline | [DC-16](#dc-16) |
| Part 4 `text` | Intended words, retained even if audio says something else; not transcript/caption | [DC-18](#dc-18) |
| Part 4 public data | Public human/text/reference data with sharing rights; team generates TTS clips; organisers provide ratings | [DC-19](#dc-19) |
| Part 4 answers and coverage | Team writes clip metadata; organisers add two-listener labels; scoring answers released after outputs are locked | [DC-20](#dc-20) |
| Part 4 reference language and mixed speech | Reference language unrestricted; main clip language `hi`/`ta`, English insertions allowed; minimal-pair words Hindi/Tamil | [DC-21](#dc-21) |
| Part 3 amount readings | `1.2 cr` may be “ek crore bees lakh”; Appendix-B-compliant unlisted readings can count; “twelve million” rejected | [DC-22](#dc-22) |
| Part 2 microphones, reverb and accents | No required mic model; quiet-room WAV requirements; accented multilingual speech allowed | [DC-23](#dc-23) |
| Part 1 test sentences with entities | Everyday names/dates/times/amounts allowed; numbers as Devanagari words; exclude PNR/UPI-style IDs | [DC-24](#dc-24) |
| Part 3 accuracy versus efficiency | Results are absolute accuracy; latency/compute can support novelty under the stated comparison conditions | [DC-25](#dc-25) |
| Part 4 references on every clip | Submit reference audio in inputs; every clip needs a reference; multiple references per set allowed | [DC-26](#dc-26) |
| Part 4 agreement statistics | Nonconstant listener ratings; unweighted set averages; six combinations equally weighted; average ranks for Spearman ties | [DC-27](#dc-27) |
| Part 4 text visibility and contrast errors | Heard-word judgment before text; pronunciation sees text; clear contrast-word errors are useful eligible items | [DC-28](#dc-28) |
| Track 2 context only | Round 0, later rounds, common held-out pool, autonomous compositions and frozen DSP; not Track 1 permissions | [DC-29–33](#track-2-context) |

<a id="dc-01"></a>
## DC-01 — Model-size cap removed

**Confirmed answer:** Ankit — **23 October 2026, 09:53 AM**, responding to the 24B/active-versus-total question.

> The cap itself is gone. “Doesn’t matter” was Ryan’s answer to the whole question, so there’s no 24B limit, and total versus active parameters no longer matters either.

Ankit points to the revised document's requirement to freeze/report each P3 data-generating LLM's checkpoint, prompt, inference settings and size, without a cap. His remaining conditions are:

- The LLM must be open; closed APIs cannot generate P3 training data.
- Report model size and compute, with a Pareto frontier of quality against size and compute.
- Bigger earns no extra credit.
- Fewer reported GPU-hours ranks higher when teams tie.

**Supersession:** this resolves the earlier ambiguity in Ryan's “Doesn't matter.” It removes the size cap; it does not announce a replacement for the separately specified baseline model. The answer is now directly attributable to Ankit, rather than only a second-hand report of Ryan's words.

<a id="dc-02"></a>
## DC-02 — Short proposal, lead, language and baseline confirmation

**Answers:** Ankit — **24 October 2026, 12:59 AM**, proposal thread; body supplied earlier in the screenshot. Additional reply — **26 October 2026, 02:45 AM**.

The 24 October answer says a full methodology is not needed yet. Alongside the track, post a short Discord proposal within the first week stating what will be built and how it will be measured. Track 1 also names its lead and P1 language and lists a baseline for each part with first scores on its own dev data. A judge approves baselines. Detailed methodology belongs in the mid-term report. A rejected or changed proposal costs no points.

On 26 October, Ankit reiterates:

- The lead is the one part that is the main research contribution.
- P1 language is Bhojpuri, Chhattisgarhi, Magahi or Maithili; each language needs at least two teams.
- Give a baseline for each part with first scores on team dev data and judge approval on Discord.

His Track 2 contrast mentions only track plus a 2–10 sentence proposal and round 0 later at mid-term. It does not remove Track 1's baseline obligations or create Track 2 work for this repo.

**Historical track date:** Amar Krish announced **26/10/2026** on 21 October at 02:06 PM. See DC-11 for the preceding delay. Participant discussion of “6 PM” in an invite thread is not a precise baseline-upload cutoff announcement.

<a id="dc-03"></a>
## DC-03 — Development data may be public, recorded or mixed

**Confirmed answer:** Ankit — **26 October 2026, 02:28 AM**, replying to lonelion_'s 02:24 AM question. Repeated answers are consolidated.

Dev data is the team's choice: public datasets with a licence permitting research, own recordings, or a mix. No particular dataset is required. The answer gives three restrictions:

1. In the P1 language, Vaani is the only speech source. Dev can be held out from its transcribed subset.
2. Do not train or tune on the team's own P1 held-out sentences.
3. Contributed-test recordings have evaluation-only consent. They may be evaluated on, since our own set never scores us, but may not be used for training.

This records the Discord answer. The complete permitted enrollment-adaptation procedure is defined separately in the PS/Q&A.

<a id="dc-04"></a>
## DC-04 — First scores use the PS measures

**Confirmed answer:** Ankit — **26 October 2026, 02:28 AM**, same dev-data reply.

- Report the PS measures for each part as closely as possible on dev data so `results.csv` is comparable.
- Compute automatic measures exactly as specified, including Whisper-large-v3 CER, WavLM-base-plus-sv speaker similarity and P4 metrics.
- For listener-based precision, CMOS and facts/names, use a small team listening check or automatic proxy for now; say which.
- Extra metrics are welcome alongside these.
- Organisers run the scored listening tests.

<a id="dc-05"></a>
## DC-05 — No dev-set size quota

**Confirmed answer:** Ankit — **26 October 2026, 02:28 AM**.

No size is specified. Use judgment and explain the choice. The stated aim is numbers stable enough to show where the baseline stands. The first-scores answer in DC-10 also allows small, rough initial checks.

<a id="dc-06"></a>
## DC-06 — Baselines need not arrive on the day of track choice

**Confirmed answer:** Ankit — **26 October 2026, 02:28 AM**.

They need not be submitted on the same day. Ankit reiterates the one-week confirmation window for track, P1 language, lead and baselines, with baseline approval in that window. Language or lead may change before mid-term with a judge's approval.

This does not announce a later deadline extension. The 26 October 10:54 PM answer in DC-15 explicitly leaves the deadline unchanged.

<a id="dc-07"></a>
## DC-07 — Accent preservation is optional

**Confirmed answer:** Ankit — **26 October 2026, 02:28 AM**, addressing Tony Stark and double._.deuce; the accent question was posted on 25 October at 12:50 AM.

The enrolled speaker's accent need not be kept. Results pronunciation compares output with how a native speaker of the target language says the words, so native-like pronunciation scores best.

Keeping the person's own accent is a valid optional research direction. Judges may credit it under novelty when shown against the person's real recordings in that language. It may lower the pronunciation result.

<a id="dc-08"></a>
## DC-08 — Meaning of “supports Hindi, Tamil and English”

**Supplied wording:** within Ankit's **26 October 2026, 02:28 AM** message, explicitly prefixed **“[Not defined in the PS. Suggested answer:]”**.

The suggested answer says documented model-card/paper/README support counts; a system that appears to work may still be proposed. Judges may approve the closest system if no eligible system covers all three.

**Status:** retain the “suggested answer” qualification. This text does not definitively approve a particular model composition or language router.

<a id="dc-09"></a>
## DC-09 — First P1 voice number and provisional recipe

**Source:** organiser reply body supplied earlier by the user, beginning “Voice: a first number from the baseline voice.” Exact author/timestamp for that body was not supplied. The new extract shows Ankit opening the corresponding first-scores thread on **26 October 2026, 02:35 AM**, but not the full reply's timestamp.

Fine-tune the planned TTS recipe on the baseline manifest and report Whisper CER plus a quick listening check. A rough provisional recipe is fine. The final voice-gain baseline must use the same recipe as the final system, so that control can change later.

The same body asks for a baseline-pair spot check: exact words, clean audio and correct language, reporting the passing share. It also describes initial voice evidence as a first intelligibility/quality number if available.

<a id="dc-10"></a>
## DC-10 — First scores from every Track 1 part

**Source:** first-scores organiser reply supplied earlier and repeated by the user; same attribution limitation as DC-09. Cyber's question is dated **25 October 2026, 11:50 AM**; Ankit's thread opens **26 October, 02:35 AM**.

Show that each chosen baseline runs and give first numbers on the PS measures using chosen dev data. Small and rough is fine. State data and item counts. A judge checks eligibility and that it runs.

| Part | Requested evidence in the supplied answer |
|---|---|
| 1 | Seven-step baseline manifest plus the same TTS recipe trained on it; precision from exact words/clean audio/language; initial voice evidence described in DC-09 |
| 2 | Proposed public cross-lingual cloning baseline; WavLM similarity and Whisper CER on a few H/T/E dev speakers; real-recording numbers where available; naturalness/pronunciation via listening or disclosed proxy |
| 3 | P2 voice reading Appendix-C LLM-rewritten text; share of facts/names read correctly via listening or ASR against accepted readings; share passing the three mixed-language questions |
| 4 | Existing public evaluator per criterion; Spearman against labelled human dev ratings; word-identification and ranking accuracy where suitable items exist |

This answer supplies no hardware exemption from running a baseline and does not make development proxies the official final metrics.

<a id="dc-11"></a>
## DC-11 — Historical administration, session and track deadline

| Supplied date/time | Speaker | Announcement/answer |
|---|---|---|
| Initial announcement; date not supplied | Author not supplied | HP-4 released; common HP team size **8** enforced; HP rules apply; website team registration deadline **25 October EoD**; track/baseline deadlines to follow through team/judge channels |
| Initial announcement | Author not supplied | Doubt form: <https://forms.gle/oLj5tngcQNy4KGD18>; one doubt per submission, correct IIT code, concise wording |
| 18 October 2026, 12:47 AM | Amar Krish | Doubt-redressal form deadline **18 October EoD** |
| 19 October, 10:25 AM | Amar Krish | Session initially **09:00 PM** |
| 19 October, 02:26 PM and 09:05 PM | blabla | Session shifted to **09:30 PM** and reminder confirms it; meeting link <https://meet.google.com/xhs-mbak-qkq> |
| 19 October, 10:08 PM | Amar Krish | Answers document to follow the meeting; does not confirm a recording will be shared |
| 20 October, 07:24–07:25 PM | Amar Krish | Answers expected by EoD; Tamil Whisper concern to be followed up with the document |
| 21 October, 12:27 AM | Amar Krish | Company delay would be accommodated in track deadline; document to follow when received |
| 21 October, 02:06 PM | Amar Krish | Track 1 Q&A shared; track deadline **26/10/2026**; Track 2 answers to follow |
| 22 October, 02:48 AM | Amar Krish | Track 2 Q&A shared; company PoCs to join and answer remaining doubts |
| 22 October, 11:13 AM | Garv | Representatives added; private team threads after registration; common doubts in common channel; avoid redundant/spam messages and remain formal |

**Supersession:** 09:30 PM replaced 09:00 PM. The concrete 26 October track date followed the promise to accommodate the document delay. These are historical announcements; timezone was not supplied.

<a id="dc-12"></a>
## DC-12 — Revised statement published and pinned

**Messages:** Ankit — **22 October 2026, 12:53 PM**; blabla — **23 October, 06:27 PM**.

Ankit introduces himself as a PoC, says parts were revamped after the doubt session, and attaches `InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf`.

blabla directs everyone to the revised pinned document for updated details and says the website statement was updated too. This is the Discord instruction to use the revised version, not a reproduction of its contents.

<a id="dc-13"></a>
## DC-13 — Non-commercial research licences acceptable

**Confirmed answer:** Ankit — **26 October 2026, 02:02 AM**, after the 25 October licence question.

> A non-commercial licence such as CC BY-NC is fine, because the PS only requires a licence that permits research.

The baseline still needs public code and weights judges can download/run, a frozen checkpoint, and its licence named in the report. Ankit reiterates that baselines are reported alongside results but do not change points.

**Scope:** this is not a blanket redistribution permission for datasets/recordings. DC-19 separately requires sharing rights for public P4 inputs.

<a id="dc-14"></a>
## DC-14 — Cross-track scoring and unchanged criteria

**Confirmed answers:** Ankit — **26 October 2026, 02:02 AM**, to Bob; Amar Krish — **26 October, 05:19 PM**, after the fairness/alternative-normalization discussion.

Ankit's explanation on Discord states:

- Same 100-point rubric: mid-term 30, final 60, presentation 10.
- The 80 judged points use the same five judges and 0–4 criterion anchors: average score divided by 4, multiplied by weight.
- Each track has its own 20 results points. There is one ranking by total, confirmed by all five judges.
- **No rank-based normalization:** first in one track does not automatically beat fifth in another.
- The safety net only changes Track 1 results when one track's best is below 75% of the other's, scaling it up/down as stated in the pinned criteria; otherwise nothing changes.
- Fewer reported GPU-hours breaks a total-score tie.

His example has best results 18 in Track 1 and 12 in Track 2. Track 1 is multiplied by `16/18`; 15 becomes 13.33. With 50 versus 55 judged points, totals are 63.33 versus 67.

Participants then proposed median/IQR, z-score and percentile alternatives. Amar Krish answered:

> The evaluation criteria will remain the same, as mentioned

**Status:** participant proposals were not adopted changes. The later request for statistical reasoning has no further answer in the supplied extract.

<a id="dc-15"></a>
## DC-15 — Baseline Drive materials and unchanged deadline

**Confirmed answers:** blabla — **26 October 2026, 10:52 PM**; Amar Krish — **10:54 PM**.

Upload baseline materials relevant to the current milestone. Depending on stage, this includes initial dev scores, fixed baseline pipeline manifests or baseline generation outputs.

> This baseline submission will not be formally evaluated or scored for points. It is primarily collected for the organizing company to track your team's progress and maintain a reference record of your chosen approach.

Amar Krish says the deadline remains unchanged.

**Scope:** this refers to the baseline-upload milestone, not a waiver of later evaluation/reproducibility obligations. The supplied answer gives no mandatory Drive structure or exact format schema. Do not turn its examples into an invented requirement to upload model weights at that milestone.

<a id="dc-16"></a>
## DC-16 — Drive access recipients

**Confirmed answers:** Amar Krish — **26 October 2026, 11:11 PM**; blabla and Amar Krish — **27 October, 10:24 AM**.

The first answer requests access for **`interiittechmeet15.0@gmail.com`** “for now,” with additional access to be communicated.

The next morning blabla gives these company recipients:

- `ryan@rime.ai`
- `ankit@rime.ai`
- `rafael@rime.ai`
- `divya@rime.ai`
- `art@rime.ai`

Amar Krish requires access by **04:00 PM on 27 October**. This is historical; the transcript supplies no timezone and does not say the earlier organiser address was revoked.

**Unanswered:** participants asked whether the Drive owner's email would breach institute anonymity. No answer is present. This document records recipients; it does not grant permissions or send messages.

<a id="dc-17"></a>
## DC-17 — Form account, role assignment and link

**Confirmed answers:** Amar Krish and Garv — **26 October 2026, 11:17–11:20 PM**; Garv — **11:58 PM**.

- The form may be submitted using the account of a **registered team member or contingent admin**, per Amar Krish.
- Institute-specific role assignment is a timed script running every few hours, per Garv.
- Garv directs a request for the form link to the TB group. The actual track-form URL is not included; do not substitute the doubt-redressal form.

No replacement Discord invite URL is supplied. The “6 PM” discussion about missed invites is not a precise new baseline deadline announcement.

<a id="dc-18"></a>
## DC-18 — Part 4 `text` is the intended sentence

**Confirmed answer:** Ankit — **28 October 2026, 03:38 AM**, replying to Sraavvyyy⚡'s **28 October, 12:38 AM** question about intended text versus transcript/caption.

**Provenance update:** the earlier supplied extract displayed “Yesterday at 03:38 AM”; the explicit date in the new extract resolves that label. Timezone remains unspecified. This is the same answer, not a second clarification.

> In Part 4’s input contract, text is the sentence the clip was meant to say. For a TTS clip, that’s the text given to the TTS system. For a human recording, it’s the script the speaker read. It’s not a transcript of what was actually said, and it’s not a caption.

Ankit further specifies:

- Words only; no emotion, tone/context notes or tags such as `[laughs]`.
- Keep intended text when the audio gets a word wrong. If intended **पल** is spoken as **फल**, `text` stays **पल**. The pronunciation score must catch the gap.
- Matching intended texts share a `text_id` in `answers/clip_metadata.csv`.
- Tone and pace belong to optional, unscored Delivery, so the contract has no column for them.

This resolves intended script versus actual transcript/caption. It does not instruct teams to replace intended words with ASR hypotheses.

<a id="dc-19"></a>
## DC-19 — Public Part 4 data and optional original recording

**Confirmed answer:** Ankit — **28 October 2026, 11:56 PM**, replying to SipSpace's **28 October, 10:25 PM** question about whether original Part 4 collection is mandatory.

**Provenance update:** the earlier supplied extract displayed “Yesterday at 11:56 PM”; the explicit date in the new extract resolves that label. Timezone remains unspecified. This is the same answer, not a second clarification.

> Original data collection isn’t required for Part 4. You can rely on public datasets, within these rules:

- **TTS clips:** generate them yourselves. Use at least three TTS systems plus human recordings, same texts rendered by different systems, and at least 20 minimal-pair items per language. Own P2 system or a commercial API may be one of the three.
- **Human recordings, texts and speaker references:** public datasets may supply them if the licence permits sharing with other teams and judges. List every source in the data manifest.
- **New recordings:** optional; Appendix D consent must be signed before recording if this route is used.
- **Ratings:** the team does not collect the official contributed-set ratings; organisers' native listeners rate every clip.

Ankit advises that mid-term test-set quality is scored, with top marks requiring hard cases and usable coverage. Familiar public evaluation clips can make an easier test because other teams may have tuned evaluators on them.

**Scope:** public human inputs do not remove the instruction to generate the TTS portion ourselves. Official contributed-set ratings are distinct from small dev listening checks in DC-04/DC-10.

<a id="dc-20"></a>
## DC-20 — Part 4 scoring answers and coverage-report timing

**Confirmed answer:** Ankit — **1 November 2026, 03:40 AM**, within the combined reply. **Question:** Sraavvyyy⚡ — **30 October 2026, 06:02 AM**, asking when answers are added and whether teams see them. The referenced image was not supplied as a readable source in this extract.

1. At mid-term, the team supplies its clips and writes `answers/clip_metadata.csv` itself.
2. After mid-term, organisers' native listeners rate every clip, **two listeners per clip**, and add `answers/ratings.csv` and `answers/heard_words.csv`.
3. Mid-term feedback includes a coverage report: usable clips, agreed minimal pairs and pairs that qualify. Repair shortfalls after that feedback.
4. Ratings and heard-word answers are released in the **final window, after outputs are locked**, at “Answers released” in the evaluation sequence. They are scoring answers for every team's evaluator and are not shared earlier.
5. Exact milestone dates will be announced on Discord; this answer supplies no calendar dates for them.

**Clarifies DC-19:** team-authored clip metadata is distinct from organiser-authored scoring labels. The coverage report does not mean teams receive early access to those labels. This does not prohibit separately collected development ratings under DC-04/DC-10.

<a id="dc-21"></a>
## DC-21 — Part 4 reference language and English insertions

**Confirmed answer:** Ankit — **1 November 2026, 03:40 AM**, within the combined reply. **Questions:** Sraavvyyy⚡, in the follow-ups to the 30 October Part 4 question; separate posting times for these follow-ups were not supplied.

- Evaluation clips have main language Hindi or Tamil. The PS sets **no language restriction on the target-speaker reference recording**.
- Hindi/Tamil references are a simple choice; another language, such as English, can test cross-lingual speaker similarity.
- Clips compared for speaker similarity must share the same target-speaker reference. DC-26 further clarifies per-clip references and multiple references in one set.
- Hindi with English words and Tamil with English words are allowed. Keep the main language Hindi/Tamil and set `language` to `hi`/`ta` respectively.
- Use **Hindi or Tamil words for minimal pairs**.

**Scope:** permission for English insertions does not change Part 4's scored language labels to `hi-en`/`ta-en` or allow an English-only contribution as a Hindi/Tamil clip.

<a id="dc-22"></a>
## DC-22 — Part 3 amount readings and scale wording

**Confirmed answer:** Ankit — **1 November 2026, 03:40 AM**, within the combined reply. **Question:** Superss — **31 October 2026, 12:24 PM**, asking whether `1.2 cr` can be read as one crore twenty lakh.

- **“Ek crore bees lakh” is accepted** as a fluent Indian-number-word reading of `1.2 cr` under Appendix B.
- Include it in accepted readings alongside alternatives such as “one point two crore”.
- A reading not listed in the team's answers can still count if it follows Appendix B; the team's list is not an exhaustive limit on valid readings.
- Ankit explicitly rejects **“twelve million”**, describing it as a change of scale. Preserve that wording restriction even though the numerical quantities are equivalent; do not turn equivalence into permission to change the scale wording.

**Scope:** this is Part 3's accepted-reading policy, separate from the Part 1 contributed-sentence formatting in DC-24.

<a id="dc-23"></a>
## DC-23 — Part 2 microphones, room reverb and accents

**Confirmed answer:** Ankit — **“Yesterday at 07:49 AM”**, within the combined reply. Absolute date/timezone cannot be established from the supplied label. **Question:** evans4cod — **1 November 2026, 05:15 PM**, asking about microphones, room reverb and multilingual speakers' accents.

- **No particular microphone is required.** Record mono WAV at **16 kHz or higher**, with samples of **at least 16 bits**.
- Use a quiet room, no music or other voices and one speaker per clip.
- The requirement is a quiet room; a small furnished room with little echo is Ankit's practical recommendation. Avoid bare, echoing rooms. This does not introduce a numerical reverberation threshold.
- Accents in a speaker's non-native languages are allowed.
- Ankit's explanation: teams are never scored on their own contributed speakers; teams face the same speakers. Speaker similarity and intelligibility are normalized by the corresponding real-recording values. Naturalness/pronunciation compare two teams on the same speaker and sentence.

**Relationship to DC-07:** accepting an accented contributed speaker does not require synthesized pronunciation to preserve that accent. Native-like target pronunciation remains the results objective; accent preservation is the optional research direction described there.

<a id="dc-24"></a>
## DC-24 — Part 1 held-out sentences with names, amounts, dates and times

**Confirmed answer:** Ankit — **“Yesterday at 07:49 AM”**, within the combined reply. Absolute date/timezone cannot be established from the supplied label. **Question:** Magic_inair15 — **1 November 2026, 05:56 PM**, asking whether the 100 contributed Part 1 sentences may contain IDs, amounts, names, dates and times.

- **Names, dates, times and amounts are allowed** if the sentence remains an everyday sentence of **5–20 words**.
- **Write numbers as words in Devanagari, not digits or symbols**, so every team reads the same words.
- **Leave out IDs such as PNRs or UPI IDs.** Ankit says these do not fit the intended everyday sentences.
- His distinction: Part 1 tests the chosen language; Part 3 tests reading numbers and IDs.

**Scope:** this refines the contributed Part 1 held-out sentence format. It is not permission to normalize the frozen baseline transcripts or a new restriction on Part 3 entity examples. Existing native-word/English-word script rules still apply; the instruction to spell out numbers is not a blanket instruction to put English words in Devanagari.

<a id="dc-25"></a>
## DC-25 — Part 3 absolute accuracy, latency and compute

**Confirmed answer:** Ankit — **“Yesterday at 07:49 AM”**, within the combined reply. Absolute date/timezone cannot be established from the supplied label. **Question:** Tony Stark — **2 November 2026, 10:01 AM**, asking whether scoring is relative to Sarvam and includes latency/computational overhead.

- **Results points use absolute accuracy:** facts/names **3 points**, mixed-language reading **2 points**.
- Facts/names measure amounts, dates, times, IDs and names that listeners hear correctly.
- Mixed-language reading measures the share of listeners passing a reply on **right language, same person and natural**.
- `sarvam-m` is reported alongside the system and **does not change its results points**. Latency and compute are not components of those results points.
- Efficiency can count under **novelty and depth**. Compare the **complete system with the complete baseline on the same hardware**, reporting model sizes, inference settings and **time to first audio**.
- Speed counts only when the system's results are **not clearly worse than the baseline's**. A frontend that works on streaming text can also count under novelty.
- Fewer reported GPU-hours breaks a tie on total score.

**Scope:** this supports a measured Part 3 efficiency study; it does not award automatic points for a smaller frontend, a lookahead proposal or an isolated LLM benchmark without the complete-system comparison.

<a id="dc-26"></a>
## DC-26 — Part 4 references on every clip and multiple speakers per set

**Confirmed answer:** Ankit — **“Yesterday at 05:36 PM”**, within the combined Part 4 reply. Absolute date/timezone cannot be established from the supplied label. **Question:** Sraavvyyy⚡ — **“Yesterday at 05:16 PM”**, asking about reference submission, every-clip coverage and several target speakers in one set.

- **Submit the actual speaker-reference audio.** It is an evaluator input and belongs in `inputs/`, alongside the clips.
- **Every clip needs a `reference_audio_path`, including minimal-pair clips**, because listeners rate every clip on all three criteria, including speaker similarity.
- A set can contain several target-speaker references, for example one male and one female.
- Clips compared for speaker similarity must use the same reference. For pairwise ranking, clips of the same text from different systems therefore share their target-speaker reference.

**Clarifies DC-21:** reference language can differ from the clip language; reference presence is required. Multiple references per set are allowed, but a compared pair cannot silently change target speaker/reference.

<a id="dc-27"></a>
## DC-27 — Part 4 nonconstant ratings, unweighted sets and Spearman ties

**Confirmed answer:** Ankit — **“Yesterday at 05:36 PM”**, within the same reply as DC-26. **Question:** Sraavvyyy⚡ — **“Yesterday at 05:16 PM”**. Absolute dates/timezone remain unresolved.

- “The ratings of each listener vary” means **not constant**. There is **no minimum spread**; variation is needed to compute Spearman and the human reference value.
- A wider spread of clip quality can make that reference value more stable; this is advice, not an additional numerical eligibility threshold.
- **Average over qualifying sets without weighting by clip count.** Ankit's example gives a qualifying 30-clip set the same weight as a 150-clip set.
- Then average the **six criterion–language combinations equally**.
- For ties in Spearman, use **average ranks**, matching the standard definition and `scipy.stats.spearmanr` default.

**Scope:** the 30-versus-150 example explains qualifying-set weighting; it does not announce a reduction of the contributed-set size requirement.

<a id="dc-28"></a>
## DC-28 — Part 4 text visibility and useful contrast-word errors

**Confirmed answer:** Ankit — **“Yesterday at 05:36 PM”**, within the same reply as DC-26. **Question:** Sraavvyyy⚡ — **“Yesterday at 05:16 PM”**. Absolute dates/timezone remain unresolved.

- Listeners **see the intended text when rating pronunciation**, because the criterion asks whether the sounds are correct.
- For minimal pairs, listeners first record the heard word **before seeing the text**, choosing one of the two words or **“unclear”**.
- Audio saying the contrast word is **allowed and useful**. Keep `text` and `target_word` as intended; do not replace them with the word actually spoken.
- Such cases prevent a system that always predicts `target_word` from scoring perfectly.
- A minimal-pair item counts only when **both listeners agree on the word heard**; the contrast should be clear.

**Relationship to DC-18:** intended text stays fixed even when actual speech is wrong. The separate heard-word answer records that error. Eligibility depends on organiser listening judgments; do not invent them locally.

<a id="dc-34"></a>
### DC-34 — Mid-term ZIP name: `<teamcode>_<companyname>.zip`

**Status:** confirmed organiser instruction, supplied by the user on 12 November 2026 (author, time and permalink not supplied).

> "For zip file naming follow
> <teamcode>_<companyname>.zip
> For the files inside the zip follow the PS specific guidelines."

- This **supersedes the outer ZIP name** in §2.1 of `rime-midterm-submission-guidelines.pdf` (`<team_code>_midterm.zip`). For our team and the Rime problem statement the name is `9984_Rime.zip`.
- Everything **inside** the ZIP is unchanged: `report.pdf`, `results.csv`, `test_set.zip`, with the folder layout and file formats of the guidelines.
- Our interpretation, not stated by the organisers: "companyname" is the problem-statement company, Rime; the exact capitalisation was not specified.

<a id="dc-35"></a>
### DC-35 — Post-mid-term test-set repairs: full `test_set.zip` by 30 Nov, 11:59 PM IST

**Status:** confirmed organiser instruction, supplied by the user on 30 November 2026 as a screenshot (author, posting time and permalink not supplied).

> "Test-set repairs: if your mid-term feedback asks you to fix your contributed test set, post the full updated test_set.zip in your own thread by 30 Nov, 11:59 PM IST, with a short list of what changed. If it's too big for Discord, post a download link that opens without signing in. A set that isn't fixed by then is used as submitted."

- **Applies to us:** our mid-term feedback said "More name recordings, 17 is thin" (Part 3).
- **What to post:** the **full** `test_set.zip` (all four parts), not just Part 3, plus a short changelog. Ours is about 105 MB, so it will likely need a public download link that opens without signing in.
- **Deadline:** 30 Nov 2026, 11:59 PM IST. After that the submitted set is used unchanged.
- The instruction does not mention a password; the mid-term ZIP password applied to the outer submission ZIP only.

<a id="dc-36"></a>
### DC-36 — Our repaired test set is accepted and replaces the mid-term set

**Status:** confirmed organiser reply from Ankit in our Discord thread, supplied by the user on 2 December 2026 (posted "Yesterday at 1:22 PM", i.e. 1 December 2026; permalink not supplied).

> "Hi! Received, thanks. It replaces your mid-term set. The ZIP name is fine, and so is the mid-term password."

- **Our official contributed test set is now `9984_test_set.zip`**, posted under DC-35 and kept as [submission/endterm/9984_test_set.zip](../../submission/endterm/README.md) with its folder `submission/endterm/9984_test_set/`. The mid-term `test_set.zip` inside `submission/midterm/` is superseded but stays as the frozen record of what was uploaded.
- Parts 1, 2 and 4 are byte-identical to the mid-term set. Part 3 has 50 names and 50 name recordings ([CHANGES.md](../../submission/endterm/CHANGES.md)).
- The ZIP name `9984_test_set.zip` and protection with the mid-term password are both accepted.
- The no-training rule and the no-edit rule now apply to this set.

<a id="track-2-context"></a>
## Track 2 context only — confirmed replies retained from the supplied extract

The following are **Track 2 only**. We remain a Track 1 team. These entries preserve the supplied conversation without creating Track 2 tasks, changing our architecture or importing Track 2 allowances into Track 1. Existing Track 1 rules require their own sources.

<a id="dc-29"></a>
### DC-29 — Track 2 round 0 may be as-is or fine-tuned

**Confirmed answer:** Ankit — **1 November 2026, 03:40 AM**, within the combined reply. **Question:** AreyBc — **31 October 2026, 11:30 PM**, asking whether Qwen captioner/generator baselines must be fine-tuned.

- Either is allowed: round 0 can be any open model, at any precision, with a reproducible recipe. As-is Qwen or Qwen fine-tuned on Hindi/Tamil can both be round 0.
- Round 0 is **reported, not scored**; scores are absolute.
- At mid-term submit `round0.zip` with code, settings and checkpoint hashes; if fine-tuned, include the fine-tuning recipe.
- Put round 0 numbers in `results.csv`, measured on held-out **real audio**, and report its compute like every round.
- Run at least one loop round after round 0.

**Scope:** Track 2 only. This does not add `round0.zip` to the Track 1 submission or replace Track 1's part-specific baseline definitions.

<a id="dc-30"></a>
### DC-30 — Track 2 later retraining allowed; round 0 fixed at mid-term

**Confirmed answer:** Ankit — **1 November 2026, 03:49 AM**. **Question:** AreyBc — **1 November, 03:47 AM**, asking about retraining and changing baselines after mid-term.

- Mid-term fixes **only round 0**. Later captioner/generator retraining continues through the loop; at least one post-round-0 loop round is required.
- At the freeze, `freeze.txt` records every round's checkpoint hashes. Final captioner/generator are scored; report every round's scores and compute.
- Round 0 cannot be changed after mid-term: `round0.zip` fixes the baseline used for later comparisons.
- A weaker round 0 costs no results points because scores are absolute. Other models may still help later training rounds.

**Scope:** Track 2 only; do not transfer its baseline-lock timing to Track 1.

<a id="dc-31"></a>
### DC-31 — Track 2 held-out pool size and later expansion

**Confirmed answer:** Ankit — **1 November 2026, 04:12 AM**. **Question:** AreyBc — **1 November, 03:50 AM**, asking about minimum evaluation sample count and extending the pool.

- No minimum held-out clip count is specified for round 0 or later rounds.
- Use enough real clips per language for bootstrap confidence intervals to distinguish rounds, and keep them out of training.
- Add harder clips when models stop failing on the held-out pool.
- When expanding, run **round 0 on the added clips too**, then report **every round on the same set**. Round 0 checkpoints stay fixed; only evaluation clips change.

**Scope:** Track 2 only. This is not permission to expand or tune on the official contributed test sets after their applicable freeze.

<a id="dc-32"></a>
### DC-32 — Track 2 independent contributions, transcripts and autonomous compositions

**Confirmed answer:** Ankit — **“Yesterday at 06:03 PM”**. **Question:** Jeevesh23 — **“Yesterday at 06:01 PM”**, asking whether clips/descriptions correspond, whether transcripts are required and whether systems may combine tools/models. Absolute dates/timezone cannot be established from the supplied labels.

- Clips and descriptions are **independent**. Per language, mid-term contributions are **30 recorded clips** for captioners and **30 descriptions**, each with text to say, for generators.
- Teams do not describe the captioner-test clips; Rime supplies each clip's rubric. Generator-test descriptions have no accompanying recording or speaker sample, because several renderings can be valid.
- Full transcripts are **not required**. Rubric axes are voice, recording and intent; none of the item types is a transcript. A few quoted words may anchor a moment.
- Descriptions are cut at **300 words** before grading; long transcripts consume that allowance.
- A captioner can be an autonomous system of tools/smaller open models: one audio file of at most **30 seconds** in, text out.
- A generator takes text plus description and returns audio at **24 kHz or higher**.
- Internals must run on their own: **open models only, no closed API, no person correcting or selecting outputs**.
- Report quality versus model size/compute on a Pareto frontier; the supplied answer says ties break by less compute.

**Scope:** Track 2 only; this does not approve a named Track 1 model router/composition. No separate model composition is implemented by recording this answer.

<a id="dc-33"></a>
### DC-33 — Track 2 deterministic DSP inside the frozen generator

**Confirmed answer:** Ankit — **“12:50 AM”**, date/timezone not supplied. **Question:** Jeevesh23 — **“12:38 AM”**, date not supplied, asking whether description-directed DSP is allowed inside inference. Do not infer these dates from the time this transcript was pasted.

- **Deterministic DSP code/Python libraries are allowed inside the frozen generator**, including description-directed pause lengths, pitch range, event counts/timing, reverb and channel effects. Inference is not restricted to loudness normalization.
- The generator must run autonomously, with open models, no closed API and no human correction/selection.
- DSP must be **inside the generation command**, which produces final audio. **After that run, no output edits or choosing between generations.** Submit **exactly 10 renderings per description**.
- Any model reading the description to produce DSP settings is part of the generator and must be open, not an API.
- Include DSP in `code.zip` at the frozen commit, with pinned dependencies.
- Outputs still face fixed checks for artifacts, one consistent voice, natural timing and realistic events, plus blind naturalness CMOS against other teams. Audible processing can lose more than it gains on relevance.
- Compute remains part of the Pareto reporting and ties.

**Scope:** Track 2 only. This answer does not independently authorize Track 1 output post-processing or replace Track 1's own freezing/output rules. It permits automatic processing within the frozen Track 2 command, not editing its already generated outputs.

## Unanswered questions in the supplied extract

| Question | Supplied follow-up | Status |
|---|---|---|
| Tamil Whisper CER may include high ASR error on clean human speech | Tony Stark, 20 October; Amar Krish promised follow-up; Ankit opened a thread on 23 October | No replacement metric or waiver supplied |
| Track 1 eligibility of a particular router/model composition | Suggested interpretation in DC-08; DC-32 explicitly concerns Track 2 | No named Track 1 composition approved by this extract |
| Precise initial Drive file structure/model-hash schema | Relevant-material examples in DC-15 | No stricter exact format given |
| Drive owner email reveals institute | Questions on 27 October | No answer supplied |
| Statistical reasoning/replacement normalization | Alternatives proposed, criteria confirmed unchanged | No replacement adopted; later reasoning request unanswered |
| Remaining milestone/deletion timestamps | Not present | Obtain later announcements; do not derive from these historical dates |
| Whether company officials are in every individual IIT thread | kyu [::<>], “Yesterday at 01:30 AM”; Tony Stark requested a reply in the IIT-code thread on 1 November at 06:33 AM | No direct organiser answer to thread membership supplied |

The previously asked Part 4 answer-release, reference-language and mixed-speech questions are answered in DC-20/DC-21; they are not pending. Confirmed Track 2 replies are preserved in DC-29–33 without becoming Track 1 rules. Participant complaints without answers are not rules. No organiser answer about our earlier four-way transcription implementation was supplied. Never attribute team/assistant interpretations to judges.

## Adding future messages

Record the question, original organiser answer, author, displayed date/time/timezone if known and permalink/screenshot if supplied. Distinguish **confirmed**, **suggested**, **superseded**, **historical administration** and **unanswered**. Preserve context when one answer changes an earlier instruction. Link separate PDFs for rule lookup; do not copy their contents here as supposed Discord messages.

<a id="dc-35"></a>
### DC-35 — End-term dates moved: code freeze 2 Dec, final submission 6 Dec

**Status:** organiser (OC) message, supplied by the user on 29 November 2026 (author shown as "OC"; time and permalink not supplied).

> "We will keep the code freeze on 2nd dec and final submission on 6th dec."

- This **supersedes two dates** in §3 of the End-Term Submission Guidelines: the Freeze (`freeze.txt`) moves from 30 Nov to **2 Dec 2026**, and the end-term submission moves from 4 Dec to **6 Dec 2026**.
- Not stated by the message: whether the inputs release (1 Dec), outputs lock (2 Dec) and answers release (3 Dec) also move, and the time of day (the guidelines use 11:59 PM IST). Do not assume; confirm with the organisers before planning around them.
