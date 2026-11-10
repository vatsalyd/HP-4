# Mid-Term Submission Checklist — Track 1

Derived from [rime-midterm-submission-guidelines.pdf](rime-midterm-submission-guidelines.pdf). This is **Track 1** (per [README](../../README.md)); Track 2 items are omitted. Cross-check against the clarified PS and the [execution spec](Track_1_Full_Execution_and_Team_Task_Spec.md) before acting on any item here.

> **Deadline: 11:59 PM, 12 November 2026.** Portal auto-locks on the last successful upload at that moment. Upload well before the cutoff. Multiple submissions allowed; only the latest is kept.

> **Anonymity (strict penalty):** `report.pdf`, `results.csv`, `test_set.zip` contents, file names, metadata, PDF author fields, code comments, logs and voice recordings must not reveal the IIT name. Use the registered team code only (the PDF uses `0000` as the example; confirm the team's actual registered code before naming the ZIP — do not assume `IIT_9984`, which is an internal identifier).

> **Locked choices:** Track is fixed. Part 1 language (Maithili, `mai`) and lead part (Part 3) can still be changed only before the Mid-Term submission opens and only with a judge's Discord approval. If no change is requested, treat these as locked now.

---

## 0. Pre-flight

- [ ] Confirm the registered team code to use for `<team_code>_midterm.zip` and in every file; do not substitute the internal `IIT_9984` label.
- [ ] Confirm that no Part 1 language change or lead-part change is needed; if one is, get judge approval on Discord before the submission window opens.
- [ ] Confirm every new voice recording has a signed Appendix D consent form. Keep the signed forms with the team (not inside `test_set.zip`); be ready to show them to judges on request.
- [ ] Confirm no speaker in any new recording has withdrawn — a speaker can withdraw only before the Mid-Term submission opens, after which the material is locked.

---

## 1. Outer package — `<team_code>_midterm.zip`

Must contain exactly these top-level items (plus `round0.zip` for Track 2 only, which does not apply here):

- [ ] `report.pdf`
- [ ] `results.csv`
- [ ] `test_set.zip`

**No other files.** Extra files incur a penalty. Use exactly the folder names in §2.1 of the PDF; omit Track 2 folders entirely.

ZIP name: `<team_code>_midterm.zip` (example in PDF: `0000_midterm.zip`).

---

## 2. `report.pdf`

**Length:** at most 6 pages of main content; references do not count. No appendix at the midterm. Any clear, readable layout works (no template). The end-term uses double-column conference format; the midterm does not.

Must explicitly cover each of these (section titles may differ; content must be present):

- [ ] **Problem Framing & Prior Work** (10 pts)
  - [ ] Relevant prior work cited
  - [ ] Stated contribution
  - [ ] Precise gap in prior work
  - [ ] Testable hypothesis
  - [ ] Reason why the hypothesis should work
- [ ] **Baselines & Evaluation Setup** (5 pts)
  - [ ] Baseline running for **every part** (Parts 1–4)
  - [ ] How each baseline is measured (metric per part)
  - [ ] Controlled comparisons designed
  - [ ] Errors divided by category
- [ ] **Early Results**
  - [ ] First results against the baselines on your own development data
- [ ] **Revised Plan** (bundled under 10 pts with Early Results)
  - [ ] Failure analysis
  - [ ] Plan for the rest of the work that follows from the failure analysis
- [ ] **Your Choices**
  - [ ] Where the PS is silent, state the choice made and the reason
- [ ] **Part 4 system (Track 1)**
  - [ ] Name every TTS system included in the Part 4 test set

Anonymity checks on `report.pdf`:

- [ ] No IIT name anywhere in body text, figures, captions, acknowledgments or references
- [ ] PDF author / title / producer metadata scrubbed of IIT name
- [ ] No author affiliation blocks that reveal the IIT

---

## 3. `results.csv`

UTF-8, header row. One row per number. Columns:

| Column | Allowed values / content |
|---|---|
| `track` | `1` |
| `part` | `1`, `2`, `3`, `4` |
| `language` | `bho`, `hne`, `mag`, `mai` for Part 1; `hi`, `ta`, `en` elsewhere; `hi-en` or `ta-en` for Part 3 |
| `system` | `baseline` or `current` |
| `measure` | Measure name exactly as used in the PS scoring tables (e.g. `speaker_similarity`, `facts_and_names`) |
| `value` | The number |
| `n_items` | Number of items the value is computed on |

Checks:

- [ ] File is UTF-8 with a header row
- [ ] For every part × language × measure we report, both `baseline` and `current` rows exist (where a baseline is in place)
- [ ] Part 1 rows use `mai` for our language (Maithili); do not use `hi`/`ta`/`en` for Part 1
- [ ] Every measure name matches the PS scoring-table spelling exactly (grep against the PS before submitting)
- [ ] `n_items` reflects the actual evaluated count (not the pool size); failed/capped items are disclosed and consistent with the report
- [ ] No IIT-identifying content anywhere in the file

---

## 4. `test_set.zip` — directory layout

Required Track 1 layout (omit any folder we do not populate — but every listed part is required for Track 1):

```
test_set.zip
├── part1/
│   └── inputs/sentences.csv
├── part2/
│   ├── inputs/           # enrollment clips and sentence text
│   └── answers/          # reference recordings
├── part3/
│   ├── inputs/           # agent replies
│   └── answers/          # accepted readings and name recordings
└── part4/
    ├── inputs/           # manifest CSV, clips, speaker-reference audio
    └── answers/clip_metadata.csv
```

- [ ] Only the four Track 1 folders are present; no `track2/` folder
- [ ] File names inside each folder are our choice **except** the ones named in §2.2 (see each part below)
- [ ] No Appendix D consent forms are inside `test_set.zip`
- [ ] No IIT-identifying content in any file, path, filename, embedded metadata (WAV INFO/ID3/EXIF), or audio

---

## 5. Part 1 contribution (`part1/inputs/sentences.csv`)

- [ ] Exactly **100 new held-out sentences** in Maithili (`mai`)
- [ ] Native words in **Devanagari**, English words in **Latin script**
- [ ] Each sentence has **5 to 20 words**
- [ ] Topics are everyday
- [ ] **Sentences are not from Vaani or any public text** (originate them)
- [ ] Not shared with any other team
- [ ] **Not used to train or tune our system** (track provenance — keep out of `data/raw/`, `data/processed/`, training manifests)
- [ ] CSV is UTF-8 with header row and columns `sentence_id`, `text`
- [ ] `sentence_id` values are unique and stable

---

## 6. Part 2 contribution (`part2/inputs/` and `part2/answers/`)

Staged under `contributed/part_2/` (see its [README](../../contributed/part_2/README.md) for the per-speaker audit and open release blockers B1–B5).

Three consenting speakers, none in any public dataset:

- [x] **Speaker_3**: Hindi enrollment (`inputs/Speaker_3/_Hindi_enrollment_audio.wav`, 29.31 s)
- [x] **Speaker_1**: Tamil enrollment (`inputs/Speaker_1/_Tamil_enrollment_audio.wav`, 25.56 s)
- [x] **Speaker_2**: English enrollment (`inputs/Speaker_2/_English_enrollment_audio.wav`, 26.50 s)

Per speaker:

- [x] One enrollment clip, **10–30 s** of natural speech, in the enrollment language (actuals above; all within 10–30 s)
- [ ] **10 reference sentences in each of the other two languages** — Speaker_1 ✅ (12 Hindi + 12 English); Speaker_2 ✅ (12 Hindi + 12 Tamil); **Speaker_3 ❌ 12 English present, 0 Tamil** (blocker B2)
- [ ] Reference sentences are new, 5–20 words, everyday topics, not from public datasets, no personal information (blocker B4 — native-language word-count audit pending across all 72 target sentences)

Recording specification (§2.3):

- [ ] Each speaker is **≥ 18 years old** (team confirmation required)
- [ ] Quiet room, no music, no other voices, one speaker per clip (confirm by listening pass)
- [x] **Mono WAV, ≥ 16 kHz sample rate, ≥ 16-bit samples** (automated audit: all 63 placed files are mono / 16 kHz / 16-bit PCM)
- [x] Non-native accents are acceptable (noted)
- [ ] Signed Appendix D consent form on file for each speaker (kept by team, not in the ZIP) (blocker B5 — team confirms where forms are held)

File placement (relative to `contributed/part_2/`):

- [x] Enrollment clips and sentence text in `inputs/` (3 enrollments + `Speaker1.txt`, `Speaker2.txt`, `Speaker3.txt`)
- [x] Reference recordings in `answers/` (60 placed; a further 10–12 Tamil WAVs for Speaker_3 still owed per B2)
- [x] No filenames or embedded WAV metadata reveal speaker legal name or IIT — **B1 resolved** (speaker-name tags stripped from the Speaker1/2/3.txt headers); **B3 passed** (only the ffmpeg encoder tag `Lavf63.1.102` in each WAV's INFO chunk)

---

## 7. Part 3 contribution (`part3/inputs/` and `part3/answers/`)

Staged under `contributed/part_3/` (see its [README](../../contributed/part_3/README.md) for the per-reply entity audit and open release blockers R1–R5).

- [x] **50 realistic agent replies in Hindi–English** (`hi-en`) — `inputs/replies_hi.csv`, IDs `hi_001…hi_050`
- [x] **50 realistic agent replies in Tamil–English** (`ta-en`) — `inputs/replies_ta.csv`, IDs `ta_001…ta_050`
- [x] Each reply is **≤ 40 words** (automated check in `tests/unit/test_part3_test_set.py`)
- [x] Each reply from a realistic domain (banking, government services, travel, insurance, education, subscriptions, mutual funds — see the Part 3 README diversity audit)
- [x] **Every reply contains at least one of: amount, date, time, ID, or name** (automated: 50/50 have a name; avg 3.36 entities per reply)
- [x] Hindi–English replies written in **Latin script** (automated: no Devanagari or Tamil codepoints in Hindi `text`)
- [x] Tamil–English replies written in **Tamil script** with English words in **Latin script** (automated: Tamil codepoints present in every Tamil `text`)

Accepted readings and name recordings (go in `part3/answers/`):

- [x] For every amount, date, time and ID: **seed list** of accepted readings per Appendix B is in `answers/readings_{hi,ta}.jsonl` (2–5 readings per entity; unlisted correct readings are also accepted per PS p.10) — **blocker R2**: native-speaker expansion still owed
- [ ] For every name: reference WAV recording — **blocker R1**: 17 names (15 shared by both languages + Hindi-only Saurabh and Bhavna; listed in `internal/names_to_record.csv`) still need recording to the PS Part 2 §2.3 spec (mono WAV, ≥ 16 kHz, ≥ 16-bit, quiet room, one speaker, Appendix D consent on file)
- [x] `answers/` holds only the accepted readings and name recordings (PS p.10, p.19); reference readings and the recording manifest live in `contributed/part_3/internal/` and are not packaged
- [x] Appendix B item types covered: lakh/crore and fractional amounts, ordinal/cardinal dates, clock times, letter-by-letter IDs, UPI `.`/`@` handles (`*_007`, `*_015`), double/triple digit runs (`*_029`, `*_040`)
- [x] No IIT-identifying content in any filename or script (automated anonymity grep returns empty)

---

## 8. Part 4 contribution (`part4/inputs/` and `part4/answers/clip_metadata.csv`)

- [ ] **100 to 150 clips in Hindi**
- [ ] **100 to 150 clips in Tamil**
- [ ] Each clip is **≤ 20 s**
- [ ] Clips drawn from **at least three TTS systems plus human recordings** (our Part 2 system or a commercial TTS API may count as one of the three)
- [ ] **≥ 20 minimal-pair items per language**
- [ ] The same text is rendered by different systems (include these parallel items)
- [ ] Clips compared for **speaker similarity** share the **same target-speaker reference**
- [ ] List the name of every TTS system in the report (see §2 of this checklist)

`part4/inputs/<manifest>.csv` (UTF-8, header row; file name is our choice):

| Column | Content |
|---|---|
| `clip_id` | Stable unique ID |
| `audio_path` | Path to the clip inside `part4/inputs/` |
| `language` | `hi` or `ta` |
| `text` | What the clip was meant to say |
| `reference_audio_path` | Path to speaker-reference audio inside `part4/inputs/` |
| `target_word` | Target word for the criterion (empty if the criterion does not need it) |
| `contrast` | Contrast for the criterion (empty if not needed) |

- [ ] **All required audio, including speaker-reference audio, is placed inside `part4/inputs/`** (not in `answers/`)
- [ ] Columns a criterion does not need may be empty; headers are still present
- [ ] Minimal-pair rows share `text_id` (answers file) and differ only in the intended contrast

`part4/answers/clip_metadata.csv` (UTF-8, header row; **fixed file name**):

| Column | Content |
|---|---|
| `clip_id` | Matches `inputs` manifest |
| `system_id` | Source TTS system name, or `human` for human recordings |
| `text_id` | Same value for clips with the same intended text in the same language |

- [ ] This metadata is **only** in `answers/`, never duplicated under `inputs/`
- [ ] `system_id` values match the TTS-system names listed in the report
- [ ] Every `clip_id` in `answers/clip_metadata.csv` resolves to an audio file in `inputs/`
- [ ] Human-recorded clips have signed Appendix D consent forms on file

---

## 9. Consent & provenance ledger (internal, do not submit)

- [ ] Signed Appendix D consent form on file for every new recording in Parts 2, 3 (name pronunciations), and 4 (human clips)
- [ ] Ledger links each clip_id / sentence_id to: speaker (pseudonym), consent form location, recording date, equipment, whether used in training (must be **no** for test-set contributions)
- [ ] None of the test-set sentences, agent replies, or recordings have been or will be used to train/tune our system

---

## 10. Evaluation criteria — self-scoring map

| Criterion | Points | Where it shows up |
|---|---|---|
| Problem Framing & Prior Work | 10 | `report.pdf` §1 (framing + prior work + gap + hypothesis + reason) |
| Baselines & Evaluation Setup | 5 | `report.pdf` §2 + every part's `baseline` rows in `results.csv` |
| Contributed Test Sets | 5 | `test_set.zip` meets format for every part; Part 4 has usable coverage; sets cover hard cases |
| Early Results & Revised Plan | 10 | `report.pdf` §3 + §4 (results, failure analysis, revised plan) + `current` rows in `results.csv` |
| **Total** | **30 / 100** | |

Scoring formula: each judge gives 0–4 per criterion against anchors; points = (average judge score ÷ 4) × criterion weight.

---

## 11. Final packaging & upload

- [ ] `test_set.zip` built from the four part folders, no stray files, no `__MACOSX`, no hidden files
- [ ] `<team_code>_midterm.zip` contains **exactly** `report.pdf`, `results.csv`, `test_set.zip` — nothing else
- [ ] ZIP name uses the registered team code
- [ ] Final anonymity sweep over the whole outer ZIP (filenames, folder names, CSV cells, PDF metadata, WAV metadata, voice content)
- [ ] Upload via the official Mid-Term Submission Link provided to the contingent
- [ ] Verify the uploaded version is the intended final one well before 11:59 PM on 12 Nov 2026 (portal auto-locks on the last successful upload)

---

## 12. Open questions / to confirm with the user

- [ ] Registered team code to put in `<team_code>_midterm.zip` and all submitted files
- [ ] Which three Part 2 speakers (with signed consents) will be used
- [ ] Which three (or more) TTS systems will provide Part 4 clips, and whether our own Part 2 system is one of them
- [ ] The exact measure names (per the PS scoring tables) we report in `results.csv` for each part
