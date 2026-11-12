# Part 2 contributed test set

Staging for the midterm `test_set.zip/part2/` contribution: three consenting speakers, each with one enrollment clip and 10 reference recordings in each of the other two languages. Rules: mid-term guidelines §1.3 (Part 2) and §2.3 (recording specification), and [midterm_submission_checklist.md §6](../../docs/references/midterm_submission_checklist.md).

This README is internal. No README or `.gitkeep` goes into `test_set.zip`.

## Current set (replaced on 12 Nov 2026)

The set delivered on 12 Nov 2026 replaced the earlier one. All 66 files are byte-identical to that delivery.

```
contributed/part_2/
├── inputs/
│   ├── Speaker_1/_Tamil_enrollment_audio.wav      (25.56 s)
│   ├── Speaker_2/_English_enrollment_audio.wav    (26.50 s)
│   ├── Speaker_3/_Hindi_enrollment_audio.wav      (29.31 s)
│   └── Speaker1.txt, Speaker2.txt, Speaker3.txt   (enrollment script + 10 sentences per reference language)
└── answers/
    ├── Speaker_1/   English_reference_1..10.wav, Hindi_reference_1..10.wav
    ├── Speaker_2/   Hindi_reference_1..10.wav,   Tamil_reference_1..10.wav
    └── Speaker_3/   English_reference_1..10.wav, Tamil_reference_1..10.wav
```

| Speaker | Enrollment | Hindi refs | Tamil refs | English refs | Complete |
|---|---|---|---|---|---|
| Speaker_1 | Tamil | 10 | – | 10 | yes |
| Speaker_2 | English | 10 | 10 | – | yes |
| Speaker_3 | Hindi | – | 10 | 10 | yes |

`<Language>_reference_<n>.wav` is sentence `n` of that language in the speaker's text file.

## What changed from the earlier set

- 12 references per language became 10, renumbered 1–10. For 45 files the audio is unchanged and only the number moved; the new numbers match the new order of the text.
- Speaker_1's Hindi references 3–10 are new recordings of the same sentences.
- Speaker_3's 10 Tamil references are new (the earlier set had none).
- The earlier files are in git history (commit `e0852d9`).

## Checks (automated: `scripts/release/build_midterm_package.py`, `tests/unit/test_midterm_package.py`)

- **Format:** all 63 WAVs are mono, 16 kHz, 16-bit PCM. Enrollment clips are 25.6 s, 26.5 s and 29.3 s (rule: 10–30 s). References are 4.7–9.7 s.
- **Metadata:** every WAV has only `fmt `, `data` and a `LIST/INFO` chunk holding the ffmpeg encoder tag (`ISFT = Lavf63.1.102`). No name, device or institute field.
- **Anonymity:** no speaker name in any file name or text header.
- **Counts:** 10 reference sentences and 10 recordings per speaker per language; no recording without text.

## Open items

1. **Speaker_3, English sentence 2 — RESOLVED (12 Nov 2026).** The delivered 21-word sentence ("The meticulous treasurer questioned …") broke the 5–20 word rule. It was replaced by the earlier 15-word recording "Had you realised," Ximena whispered, "that the pharmaceutical laboratory had misidentified the supposedly harmless chemical?". The WAV is byte-identical to the original `English_reference_2.wav` of commit `e0852d9`, and the text in `Speaker3.txt` was changed to match.
2. **Speaker_3, English sentence 8 — CONFIRMED (12 Nov 2026).** The team listened to `answers/Speaker_3/English_reference_8.wav`; it says the sentence now in `Speaker3.txt` ("The nocturnal orchestra produced …").
3. **Appendix D consent** on file for all three speakers, and each speaker is at least 18. Record who holds each form. The forms stay out of the ZIP.
4. **Topic:** the rule asks for "everyday topics". Several sentences are deliberately hard to pronounce. A native reviewer per language should confirm that the fictional names in them are not real people known to the team.

## Packaging

The packager copies the audio (dropping the leading underscore of the enrollment file names) and turns the three text files into two CSVs:

```
test_set/part2/
├── inputs/
│   ├── enrollment.csv     speaker_id, language, enrollment_audio_path, enrollment_text
│   ├── sentences.csv      speaker_id, language, sentence_id, text, reference_audio_path
│   └── Speaker_N/<Language>_enrollment_audio.wav
└── answers/Speaker_N/<Language>_reference_<n>.wav
```

Nothing under `contributed/part_2/` is modified by packaging.
