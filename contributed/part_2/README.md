# Part 2 contributed test set

Staging for the midterm `test_set.zip/part2/` contribution — three consenting speakers with cross-lingual enrollment + reference recordings. Rules: Rime midterm submission guidelines §1.3 (Part 2) and §2.3 (recording spec), and [midterm_submission_checklist.md §6](../../docs/references/midterm_submission_checklist.md).

Audio content is binary and stays gitignored (`contributed/part_*/inputs/*`, `contributed/part_*/answers/*`). This README is internal; no README/metadata file goes into `test_set.zip`.

## Layout as placed

```
contributed/part_2/
├── inputs/
│   ├── Speaker_1/_Tamil_enrollment_audio.wav        (25.56 s)
│   ├── Speaker_2/_English_enrollment_audio.wav      (26.50 s)
│   ├── Speaker_3/_Hindi_enrollment_audio.wav        (29.31 s)
│   ├── Speaker1.txt    (enrollment paragraph + 12 English + 12 Hindi refs)
│   ├── Speaker2.txt    (enrollment paragraph + 12 Tamil   + 12 Hindi refs)
│   └── Speaker3.txt    (enrollment paragraph + 12 English  refs only)
└── answers/
    ├── Speaker_1/   English_reference_1..12.wav   (12)
    │                Hindi_reference_1..12.wav     (12)
    ├── Speaker_2/   Hindi_reference_1..12.wav     (12)
    │                Tamil_reference_1..12.wav     (12)
    └── Speaker_3/   English_reference_1..12.wav   (12)
                     Tamil_reference_1..12.wav     (0 — MISSING)
```

Reference-count matrix (rule: 10 reference recordings in **each** of the two non-enrollment languages per speaker):

| Speaker | Enrollment | Hindi refs | Tamil refs | English refs | Complete? |
|---|---|---|---|---|---|
| Speaker_1 | Tamil   | 12 | n/a (self) | 12 | ✅ |
| Speaker_2 | English | 12 | 12         | n/a (self) | ✅ |
| Speaker_3 | Hindi   | n/a (self) | **0**  | 12 | ❌ release blocker |

## Audio format audit (automated, stdlib `wave`)

All 63 WAV files are **mono · 16 kHz · 16-bit PCM uncompressed**. Meets guidelines §2.3 recording spec (mono WAV, ≥ 16 kHz, ≥ 16-bit). Enrollment durations 25.6 s / 26.5 s / 29.3 s — all within the 10–30 s spec. Reference durations 4.5–9.7 s — all within the 5–20 word spec range for natural speech.

## Release blockers — must be resolved before packaging into test_set.zip

### B1. Speaker names in `inputs/Speaker*.txt` headers (anonymity) — RESOLVED

Checklist §6 and guidelines §3 require **no IIT-identifying content or speaker name** anywhere in filenames, folder names, file content, or embedded metadata. The three text files carried a `(<speaker name>)` tag on their section headers (3 + 3 + 1 tags). On the user's instruction the tags were removed before the files entered git; only the structural headers remain (e.g. `Tamil Enrollment Script – Advanced 30-Second Version`). No other byte of the files changed.

### B2. Speaker_3 has zero Tamil reference recordings

Guidelines §1.3 requires every speaker to produce 10 reference sentences in each of the other two languages. Speaker_3's enrollment is Hindi, so they owe refs in **Tamil and English**. English is present (12); Tamil is **absent**. Record 10 (or more, matching the file's 12) Tamil reference WAVs for Speaker_3 — same recording spec (quiet room, mono WAV ≥ 16 kHz, ≥ 16-bit, one speaker, 5–20 word sentences). Name them `Tamil_reference_1.wav` … `Tamil_reference_12.wav` and drop into `answers/Speaker_3/`.

### B3. WAV metadata sweep — PASSED

All 63 WAVs were scanned chunk by chunk. Each has exactly `fmt `, `data` and one `LIST/INFO` chunk whose only field is `ISFT = Lavf63.1.102` (the encoder tag ffmpeg writes). No artist, comment, device, speaker or institute field exists, so nothing needs stripping and the audio is unchanged.

### B4. Reference-sentence 5–20 word spec

Guidelines §2.3 says reference sentences are "new, 5 to 20 words, about everyday topics... not taken from public datasets and contain no personal information." Spot-checking `inputs/Speaker*.txt`:

- Several English/Hindi/Tamil sentences include numbers, amounts, dates, fictional names, bank/brand mentions (HSBC, Barclays). These are fine as long as the fictional names are not real team-member names and the mentions aren't identifying.
- Native reviewers in each language should confirm word counts (5–20 inclusive) and that no accidental real PII (real address, real phone, real colleague name) sneaked in.

### B5. Appendix D consent forms

Rule: signed consent on file for each speaker, kept by the team (not in the ZIP). Record who holds each form.

## Native-reviewer / finalisation checklist

Run through these before packaging:

- [x] B1 — Speaker-name tags stripped from `Speaker1.txt`, `Speaker2.txt`, `Speaker3.txt`.
- [ ] B2 — Record and drop 10+ Tamil reference WAVs into `answers/Speaker_3/` (filename pattern `Tamil_reference_N.wav`).
- [x] B3 — WAV metadata sweep across all 63+ files; no Artist/Software/Comments fields revealing speaker or institute.
- [ ] B4 — Word-count audit on all 72 reference sentences (24 per speaker × 3 — including the new Speaker_3 Tamil batch). Confirm 5–20 words each.
- [ ] B5 — Appendix D forms on file for Speaker_1, Speaker_2, Speaker_3.
- [ ] Anonymity grep: `rg -ni 'iit|9984|anthropic|claude' contributed/part_2/inputs/` returns nothing.
- [ ] Filenames contain no speaker legal name (currently clean: `_Tamil_enrollment_audio.wav`, `English_reference_N.wav`, etc.).
- [ ] No `__MACOSX`, `.DS_Store`, or other stray files land in `test_set.zip`.

## Packaging note

When the blockers clear, copy `inputs/` and `answers/` directly into the staging ZIP:

```
test_set.zip
└── part2/
    ├── inputs/   (enrollment WAVs + sentence text files; no README, no provenance docs)
    └── answers/  (reference WAVs only)
```

This `README.md` and any `.gitkeep` files stay out of the submission ZIP.
