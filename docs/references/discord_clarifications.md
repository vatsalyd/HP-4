# Discord clarifications — supplied organiser messages

**Updated:** 29 October 2026 · **Team:** IIT_9984 · **Source:** Discord messages and screenshot supplied by the user in this conversation.

This file records what organisers/company representatives **said on Discord**. It is not a summary of the problem statement or the Track 1 PDF Q&A. Those documents are separate references in this folder. Repeated replies are consolidated; participant proposals and unanswered questions do not become rules.

Dates and times below are the supplied Discord display values; **their timezone was not supplied**. “Yesterday” is retained because the copied label alone does not establish an absolute date. Historical deadlines are not new deadlines for current work. Message permalinks were not supplied. Quoted text is an excerpt; unquoted lists are summaries of the supplied messages.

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

**Confirmed answer:** Ankit — **“Yesterday at 03:38 AM”**, replying to Sraavvyyy⚡. Absolute date/timezone cannot be established from the copied label alone.

> In Part 4’s input contract, text is the sentence the clip was meant to say. For a TTS clip, that’s the text given to the TTS system. For a human recording, it’s the script the speaker read. It’s not a transcript of what was actually said, and it’s not a caption.

Ankit further specifies:

- Words only; no emotion, tone/context notes or tags such as `[laughs]`.
- Keep intended text when the audio gets a word wrong. If intended **पल** is spoken as **फल**, `text` stays **पल**. The pronunciation score must catch the gap.
- Matching intended texts share a `text_id` in `answers/clip_metadata.csv`.
- Tone and pace belong to optional, unscored Delivery, so the contract has no column for them.

This resolves intended script versus actual transcript/caption. It does not instruct teams to replace intended words with ASR hypotheses.

<a id="dc-19"></a>
## DC-19 — Public Part 4 data and optional original recording

**Confirmed answer:** Ankit — **“Yesterday at 11:56 PM”**, replying to SipSpace's 10:25 PM question. Absolute date/timezone cannot be established from the copied label alone.

> Original data collection isn’t required for Part 4. You can rely on public datasets, within these rules:

- **TTS clips:** generate them yourselves. Use at least three TTS systems plus human recordings, same texts rendered by different systems, and at least 20 minimal-pair items per language. Own P2 system or a commercial API may be one of the three.
- **Human recordings, texts and speaker references:** public datasets may supply them if the licence permits sharing with other teams and judges. List every source in the data manifest.
- **New recordings:** optional; Appendix D consent must be signed before recording if this route is used.
- **Ratings:** the team does not collect the official contributed-set ratings; organisers' native listeners rate every clip.

Ankit advises that mid-term test-set quality is scored, with top marks requiring hard cases and usable coverage. Familiar public evaluation clips can make an easier test because other teams may have tuned evaluators on them.

**Scope:** public human inputs do not remove the instruction to generate the TTS portion ourselves. Official contributed-set ratings are distinct from small dev listening checks in DC-04/DC-10.

## Unanswered questions in the supplied extract

| Question | Supplied follow-up | Status |
|---|---|---|
| Tamil Whisper CER may include high ASR error on clean human speech | Tony Stark, 20 October; Amar Krish promised follow-up; Ankit opened a thread on 23 October | No replacement metric or waiver supplied |
| Exact eligibility of a particular router/model composition | Suggested interpretation in DC-08 | No named composition approved by this extract |
| Precise initial Drive file structure/model-hash schema | Relevant-material examples in DC-15 | No stricter exact format given |
| Drive owner email reveals institute | Questions on 27 October | No answer supplied |
| Statistical reasoning/replacement normalization | Alternatives proposed, criteria confirmed unchanged | No replacement adopted; later reasoning request unanswered |
| Remaining milestone/deletion timestamps | Not present | Obtain later announcements; do not derive from these historical dates |

Track 2 loop questions and participant complaints without organiser answers are not Track 1 rules. No organiser answer about our four-way transcription implementation was supplied. Never attribute team/assistant interpretations to judges.

## Adding future messages

Record the question, original organiser answer, author, displayed date/time/timezone if known and permalink/screenshot if supplied. Distinguish **confirmed**, **suggested**, **superseded**, **historical administration** and **unanswered**. Preserve context when one answer changes an earlier instruction. Link separate PDFs for rule lookup; do not copy their contents here as supposed Discord messages.
