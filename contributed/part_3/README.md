# Part 3 contributed test set

Staging for the midterm `test_set.zip/part3/` contribution — 50 Hindi–English and 50 Tamil–English realistic agent replies, with accepted-reading answers per Appendix B of the problem statement and placeholder slots for per-name reference recordings. Rules: Rime problem statement Part 3 (PS p.9–10, Appendix B p.30–31, Appendix D p.32) and [midterm_submission_checklist.md §7](../../docs/references/midterm_submission_checklist.md).

This README is internal; no README/metadata file goes into `test_set.zip`.

## Layout as placed

```
contributed/part_3/
├── inputs/
│   ├── replies_hi.csv   (50 hi-en replies, Latin script)
│   └── replies_ta.csv   (50 ta-en replies, Tamil + Latin script)
├── answers/                         (exactly what goes into test_set.zip/part3/answers/)
│   ├── readings_hi.jsonl            (50 rows, one per reply, with per-entity accepted readings)
│   ├── readings_ta.jsonl            (50 rows, same)
│   └── names/
│       └── <slug>.wav               (v5: 50 names; 17 recorded 12 Nov 2026, 33 recorded 30 Nov 2026)
└── internal/                        (never packaged)
    ├── reference_readings_hi.jsonl  (one full-sentence reading per reply, for QA only)
    ├── reference_readings_ta.jsonl
    └── names_to_record.csv          (50 names, their spellings, WAV paths, the replies that use them, status)
```

### Why the reference readings are not in `answers/`

The PS (p.10) says `answers/` holds "the accepted readings and name recordings", and p.19 says it holds "the scoring references and labels". The reference readings are neither: each is one full-sentence rendering of a reply. Shipping them would hurt us in three ways:

1. **They contradict the readings list.** A single sentence shows one reading per fact; graders could take it as *the* answer and mark the other accepted readings in `readings_*.jsonl` as unlisted.
2. **They are unreviewed for scoring.** They come from the drafting pass and have needed fixes already (B1–B3, B8). The per-fact readings are the version we test.
3. **They are a ready-made Part 3 frontend answer key.** Every other team gets our replies as evaluation inputs; a full normalised rendering is exactly what a Part 3 system is supposed to produce.

They stay in `internal/` as a QA aid. They must not be used to train or tune our Part 3 system, because the PS forbids training on our own contributed test set.

### Name pool v5: 50 names (30 Nov 2026)

The mid-term feedback said "More name recordings, 17 is thin". The organisers allowed a repaired `test_set.zip` until 30 Nov 2026, 11:59 PM IST ([DC-36](../../docs/references/discord_clarifications.md#dc-36)). At the user's request the pool grew from 17 to **50 names**, in two steps (40, then 50). **Only names changed**: 67 replies got a new name at the start of the text, in the name entity's `surface` and `name_recording_path`, and at the head of the internal reference reading. Nothing else in any reply or answer changed. The proof-check compared every reply with the v3 commit.

- **Every name is used exactly twice** (100 name slots, 50 names). The original 17 are kept; they used to appear in up to 8 replies.
- **28 shared names**, each used once in a Hindi and once in a Tamil reply, so every shared recording is tested in both scripts. New: Sanjay, Imran, Varun, Naveen, Anjali, Shreya, Lakshmi, Pallavi, Harish, Salman, Manoj, Nisha, Yamini. As in v2, shared names avoid sounds one script cannot write, so one recording matches both spellings. They add `ksh` (Lakshmi), `shr` (Shreya), retroflex `ṇ` (Varun) and geminate `ll` (Pallavi).
- **11 Hindi-only names** carry what Tamil script cannot: aspirates (Saurabh, Bhavna, Abhishek, Dhruv, Siddharth, Rishabh, Chhavi, Khushi, Megha), vocalic ऋ (Rishabh), nukta ज़ (Zoya), and a Punjabi name (Gurpreet). Each fits its reply's honorific: male names after *bhai/sir*, female after *behen/ma'am*, any after *ji*.
- **11 Tamil-only names** carry Tamil sounds the Hindi pool lacks: ழ (Ezhil, Kuzhali, Tamilselvi, Thenmozhi), ள (Valli), ண (Kannan, Pandian), ற (Vetri), alveolar ன (Iniya), ந்த (Senthil) and voiced intervocalic க (Murugan).
- **Restored:** `ta_004` had lost its name (மீரா) in reviewer commit `4850c09`, while its answers and reference reading kept it. Graders would have been asked about a name that was not in the reply. The name is back in the text.
- **Recording status:** all 50 names are `recorded` in `internal/names_to_record.csv` (the 33 new ones on 30 Nov 2026, mono 16 kHz 16-bit like the first 17). The packager refuses to build a ZIP while any name is missing, and the tests check that each `recorded` row has its WAV.
- **Accepted:** posted as `9984_test_set.zip` on 30 Nov 2026; the organisers confirmed it replaces our mid-term set ([DC-37](../../docs/references/discord_clarifications.md#dc-37)). v5 is now the frozen Part 3 set.

### Shared name pool (v2, superseded by v5 above)

All 100 replies draw their name from a pool of 15 pan-Indian first names whose pronunciation is the same in Hindi and Tamil: Rahul, Priya, Arjun, Meera, Vikram, Divya, Rohan, Ananya, Rajesh, Kavya, Suresh, Deepa, Amit, Karthik, Pooja (8 male / 7 female; 2–3 syllables; clusters `kr/vy/rj/rth/pr`, long vowels `ee/oo/aa`, sibilants `sh`, the medial `h` of Rahul/Rohan). The pool deliberately avoids sounds that one of the two scripts cannot write (aspirates like `bh`, Tamil `ழ`), because one shared recording must match both spellings. Tamil spellings follow the recorded pronunciation: `ராகுல்` (not `ரகுல்`, which Tamil readers say as "Ragul") and `ராஜேஷ்`. Reply *i* uses name *i mod 15*, so each shared name appears in 2–4 Hindi and 3–4 Tamil replies (5–8 in total).

Two **Hindi-only** names add the aspirated sounds the shared pool cannot carry: **Saurabh** (`सौरभ`: `au` diphthong + aspirated `bh`) in `hi_006`, `hi_024`, `hi_042`, and **Bhavna** (`भावना`: aspirated `bh` at the start) in `hi_013`, `hi_029`, `hi_045`. Tamil script has no `bh`, so these have their own recordings and do not appear in Tamil replies. Total: **17 recordings**. The Hindi `text` uses the Latin spelling and the Tamil `text` uses the Tamil-script spelling, but both answers files point to the same `names/<slug>.wav`.

Why this keeps the quality: PS p.10 scores names per reply ("did the reply say the name the same way"), and nothing in the PS asks for a unique name per reply. Reusing each name in 8 replies tests every reference recording eight times, in both scripts, which makes a mispronunciation more likely to be caught than a name that appears only once. The recording work drops from 98 WAVs to 15.

## Schemas

### `inputs/replies_{lang}.csv`

UTF-8, header row, three columns:

```
reply_id,language,text
```

- `reply_id`: `hi_001…hi_050` or `ta_001…ta_050`. Stable; used as the ID the organiser's pool references.
- `language`: `hi-en` or `ta-en` (matches `results.csv` Part 3 language codes per checklist §3).
- `text`: the raw agent reply. Hindi–English in Latin script (checklist §7). Tamil–English in Tamil script with English code-mixed in Latin.

### `answers/readings_{lang}.jsonl`

One JSON object per line, one line per `reply_id`. Each object:

```jsonc
{
  "reply_id": "hi_001",
  "language": "hi-en",
  "entities": [
    {
      "entity_id": "e1",
      "type": "name",
      "surface": "Rahul",
      "name_recording_path": "names/rahul.wav"
    },
    {
      "entity_id": "e2",
      "type": "amount",
      "surface": "₹75,000",
      "accepted_readings": [
        "pachhattar hazaar",
        "pachhattar hazaar rupay",
        "seventy-five thousand",
        "seventy-five thousand rupees",
        "..."
      ]
    }
  ]
}
```

- `entities[]` is sorted by the surface form's position in the reply text.
- `type` is one of `name`, `amount`, `date`, `time`, `id` (checklist §7's five permitted types), plus `email_upi`, an ID sub-type for UPI handles that contain `.` and `@` (read as "dot" / "at" / "at the rate" per Appendix B).
- `accepted_readings` for non-name entities follows **PS Appendix B**:
  - **Amounts**: Indian number words (lakh, crore; Tamil latcham, kodi) in either language; fractions (dhai, saade, Tamil irandarai); decimal readings ("two point five crore"); currency word before or after; symbol-literal ("rupee sign") and scale-change ("twenty-five million" against "lakh" text) are NOT accepted.
  - **Dates/times**: day and month in either language, day as ordinal or cardinal; clock times as a speaker says them; "four colon thirty" is NOT accepted.
  - **IDs**: letters as English letter names; digits one at a time or in natural groups of two, in either language; "double" / "triple" for repeats; every character read, in order.
- `name_recording_path` is the relative path (from `part3/answers/`) of the name's reference WAV. The grader plays it to the listener per PS p.10 Facts-and-names rule: "For each name, the listener plays the reference recording of the name and answers if the reply said the name the same way."
- The grader accepts unlisted readings that follow Appendix B ("marked as unlisted" per PS p.10). Our seed list targets the most natural 2–5 readings per entity; a native reviewer can extend it without changing the schema.

### `internal/reference_readings_{lang}.jsonl`

One full-sentence reading per reply, for QA only. Not packaged and not used for training (see "Why the reference readings are not in `answers/`").

### `internal/names_to_record.csv`

Manifest of the 17 name recordings. Columns:

```
name_slug,say_it_as,devanagari,tamil,languages,planned_wav_path,used_in_replies_count,used_in_replies,status
```

Each row tells the recording team what to capture and where to place it. All 17 are `status = recorded`.

## Entity coverage snapshot

Counts per language across the 50 replies each:

| Type | Hindi | Tamil |
|---|---:|---:|
| name | 50 | 50 |
| date (full dates + day-of-month "5 tarikh" / "5-ம் தேதி") | 39 | 39 |
| id | 38 | 38 |
| amount | 32 | 32 |
| time (Tamil includes 6 day ranges) | 12 | 18 |
| email_upi (`.` + `@`) | 2 | 2 |
| **entities per reply** | **3.46** | **3.46** |
| **graded facts per reply excluding names** | **2.46** | **2.46** |

Day ranges: in **Tamil** (since 12 Nov 2026) every range such as `5-7 days` or `2–3 working days` is a graded `time` entity. Its readings say the dash (`ஐந்து முதல் ஏழு days`, `ஐந்து முதல் ஏழு நாட்கள்`, `ஐந்து to ஏழு days`, `five to seven days`). In **Hindi**, ranges such as "2-3 din" are still unlisted.

### Script of accepted readings

PS p.10 says script does not matter for grading, but we follow the PS writing convention so the organisers can read the lists without guessing a transliteration: Hindi words in Devanagari, Tamil words in Tamil script, English words in Latin. Every non-name entity has at least one native-script reading and at least one English reading, and no reading contains a digit (listeners write words, never digits). Example for `₹1,25,000` in Hindi: `सवा लाख`, `सवा लाख रुपये`, `एक लाख पच्चीस हज़ार`, `one lakh twenty-five thousand`, `one point two five lakh`, plus currency-word-before/after variants.

### Appendix B item types covered after v2

Four replies per language were rewritten to cover the gaps in v1:

| Reply | New item type | Example accepted readings |
|---|---|---|
| `hi_007` / `ta_007` | UPI handle with a **name** inside | `rahul.sharma@oksbi` → `राहुल dot शर्मा at the rate oh kay ess bee eye` / `ராகுல் dot ஷர்மா at the rate …` |
| `hi_015` / `ta_015` | UPI handle with `.` and `@` | `bijli.bill@ybl` → `बिजली dot bill at the rate why bee ell`; Tamil `minsaram.bill@ybl` → `மின்சாரம் dot bill …` |
| `hi_029` / `ta_029` | Double-digit runs | `ए पी पी डबल नौ डबल आठ डबल सात`, `ay pee pee double nine double eight double seven` (plus digit-by-digit) |
| `hi_040` / `ta_040` | Triple-digit runs | `टी ओ के ई एन ट्रिपल नौ ट्रिपल एक`, `tee oh kay ee en triple nine triple one` (plus digit-by-digit) |

The two UPI handles cover both halves of the Appendix B rule "if a part of a UPI ID or email is a word or name, such as rahul or sharma, it can be said as that word":

- `*_007` uses a **name** inside the ID, exactly the PS's own example (`rahul.sharma`), with the SBI handle `oksbi` spelt out letter by letter.
- `*_015` uses an **ordinary word** inside the ID: a romanized Hindi or Tamil word (`bijli`, `minsaram`) that must be read in its own language, while `bill` stays English and `ybl` is spelt out.

The name inside the ID is graded as part of the ID (the listener writes the words, PS p.10), not as a name fact, so it needs no reference recording of its own. `rahul.wav` already exists in the name pool if an organiser wants one; `sharma` has none. A test checks that both cases stay in the set and that `rahul` is read as the name, not spelt out.

Checklist §7 requires "every reply contains at least one of: amount, date, time, ID, or name." Every reply has a name, and 46/50 also carry an amount or date or ID or time, so the rule is satisfied with a wide margin.

## Diversity audit

Domain spread across the 50 unique sentence templates (shared by both languages):

- **Banking / FinTech** (EMI, FD, credit card, NEFT/RTGS/IMPS, UPI, cheque, DD, loan): rows 1, 3, 4, 5, 7, 9, 12, 14, 16, 17, 18, 19, 20, 29, 31, 33, 36, 37, 43, 45, 47
- **Government services** (passport, voter ID, ration card, caste certificate, address correction, income certificate, LPG, pension, driving licence, property tax): rows 10, 11, 21, 23, 27, 30, 34, 38, 39, 42, 44, 46, 49
- **Travel** (flight PNR, train PNR): rows 12, 32
- **Insurance / Health** (vehicle, home, health, LPG, refund): rows 16, 23, 48
- **Education** (scholarship, education loan): rows 20, 28
- **Subscriptions / Telecom** (recharge plan, OTT subscription, mobile): rows 6, 15, 22, 40, 50
- **Mutual funds / Securities** (SIP, demat): rows 26, 36, 41

Entity patterns used for coverage:
- Small amounts (₹450, ₹999, ₹2,499), round thousands (₹5,000, ₹12,000, ₹25,000, ₹50,000, ₹75,000), compound thousands (₹3,200, ₹5,800, ₹25,500), lakh amounts (₹1,00,000, ₹1,25,000, ₹1.5 lakh, ₹2.5 lakh), crore-scale (₹10,00,000).
- Dates spanning November–January, both 2026 and 2027 (year carryover).
- Times in AM and PM, round hours (10:00, 4:00, 9:00), half hours (6:30, 7:30, 10:30, 2:30, 3:45), and odd minutes (9:15, 1:20).
- ID prefixes exercised: APP, SRN, REF, TXN, ACK, TOKEN, DL, DP, CERT, GH, UPI, PNR.
- Honorifics tested: ji, sir, bhai, madam (Hindi); bare name (Tamil).

## Release blockers — must be resolved before packaging into `test_set.zip`

### R1. Name reference recordings — RESOLVED (12 Nov 2026)

All 17 recordings are in `answers/names/<slug>.wav`: mono, 16 kHz, 16-bit PCM, 1.2–2.0 s each, with only the ffmpeg encoder tag as metadata. The internal `needs_recording` flag was removed from both readings files. Still to confirm by ear: each clip says the right name, and Saurabh and Bhavna have audible aspiration. The speaker's Appendix D consent is item R5.

### Fixes applied by the builder (v3)

- B1: `15 days` → `பதினைந்து days` in the `ta_048` reference reading.
- B2: `பிஓஆர்` → `பீ என் ஆர்` (PNR) in `ta_012`, `ta_032`.
- B3: Tamil years `இருபது ஆயிரத்து …` (20,026) → `இரண்டாயிரத்து …` (2026).
- B4: accepted readings had digits ("15 November", "10 thirty AM") that a listener's written answer could never match — now all words.
- B5: scale-change readings ("one million rupees" for `₹10,00,000`) removed per Appendix B.
- B6: day-of-month dates (`5 tarikh`, `1 tarikh`, `10 tarikh` and Tamil equivalents) were missing from the answers — now listed.
- B7: PM dayparts were wrong (9:00 PM was "dopahar") — now 24-hour based.
- B8: Hindi reference readings had names and Hindi words in Latin (`bhai`, `har mahine`, `tarikh`, …) — now Devanagari.
- B9 (reviewers, Hindi; applied to Tamil on 12 Nov 2026): symbols must survive into every accepted reading.
  - A `₹` amount is always read with the currency word (ரூபாய் / rupees, before or after). This dropped 114 Tamil readings that had no currency word.
  - An AM/PM time always keeps the part of day (காலை / மதியம் / மாலை / இரவு, or a m / p m / in the morning …). This dropped 36 Tamil readings.
  - Enforced by `Part3SymbolsAreRead` in the tests.
- B10: Tamil day ranges added as graded entities with the dash read as முதல் / to; the reference readings now use முதல் instead of `to`.
- B11: Tamil reference readings now say ரூபாய் after every amount. `ta_045` `ஒன்று லட்சம்` was fixed to `ஒரு லட்சம் ரூபாய்`.

### R2. Accepted-readings list is a seed, not exhaustive

The script templates 2–5 natural readings per amount/date/time/ID entity. Appendix B accepts unlisted readings that follow the policy, so a missed natural reading is not a scoring loss — but the Facts-and-names grader counts a reading as correct faster when it is listed. A native-speaker pass on `readings_{hi,ta}.jsonl` extending each entity's list by a couple of readings would raise the measure by the share of listeners whose first instinct matches the list.

### R3. Native-reviewer pass on Tamil transliteration

The reviewer fix for `dev_ta_012` and `dev_ta_032` (`பிஓஆர்` → `பீ என் ஆர்`) is applied automatically, as is B3: the source Tamil reference readings wrote every year as `இருபது ஆயிரத்து …` ("twenty thousand …", i.e. 20,026) and are now `இரண்டாயிரத்து …` (2026). The new override rows (`ta_007`, `ta_015`, `ta_029`, `ta_040`) also need a native read. A native Tamil speaker should still read `inputs/replies_ta.csv` and the Tamil accepted readings in `answers/readings_ta.jsonl` and flag anything that is still off. Specific things to look at:
- Letter-name spellings like `என்ஈஃப்டி` (NEFT), `என்ஈஃப்டி` consistency, `ஐஎம்பிஎஸ்` (IMPS), `ஆர்டிஜிஎஸ்` (RTGS), `யுபிஐ` (UPI).
- Amount wordings for compound amounts (₹1,25,000 as `ondre kaal latcham` — is this natural?).
- Time wordings using "half past" vs "arai mani" vs "mani muppadhu nimidam".

### R4. Anonymity flag — names

The 15 pool names are generic Indian first names. Before packaging, cross-check them against the team roster and swap any clash in the builder's `NAMES` list, then regenerate. All files change together.

### R5. Appendix D consent for name-recording speaker

The speaker who records the 17 name WAVs must sign Appendix D consent before recording, kept with the team (not in the ZIP).

## Validation

- Structural tests in [`tests/unit/test_part3_test_set.py`](../../tests/unit/test_part3_test_set.py) assert: row count (50 per language), unique reply IDs matching `(hi|ta)_\d{3}`, language code `hi-en`/`ta-en`, word count ≤ 40 per reply, correct script per language (Hindi Latin-only outside explicit markers; Tamil contains Tamil script), every reply has ≥ 1 of {amount, date, time, id, name}, no digits in reference readings (DC-24-analogous), no team-identifying substrings.
- Anonymity grep: `rg -ni 'iit|9984|anthropic|claude' contributed/part_3/` → must return empty.

## Packaging

When R1–R5 clear, copy only the submission-facing files into the staging ZIP:

```
test_set.zip
└── part3/
    ├── inputs/
    │   ├── replies_hi.csv
    │   └── replies_ta.csv
    └── answers/
        ├── readings_hi.jsonl
        ├── readings_ta.jsonl
        └── names/
            └── <slug>.wav     (17 files)
```

Copy `inputs/` and `answers/` as they are. **Do NOT include** `internal/`, this `README.md`, or any `.gitkeep`.

## Provenance ledger

Per checklist §9, this ledger is internal and never submitted.

| Field | Value |
|---|---|
| Set | Part 3 Hindi–English and Tamil–English agent replies |
| Count | 50 + 50 |
| Originated by | Team-internal draft, 2026-11-10, reviewer-verified Maithili grammar/consistency pass applied for Tamil items via scripted fix |
| Source | Originated for this submission. Not drawn from public code-mix datasets (Dakshina, Aksharantar, LinCE, GLUECoS) or any other public text. |
| Used in training | No. Must never enter any Part 3 training manifest. The PS forbids closed APIs from generating Part 3 training data. |
| Shared with other teams | No. |
| Consent | Name-recording speaker(s) need Appendix D consent (R5). Text portion needs no consent (no personal information used). |
