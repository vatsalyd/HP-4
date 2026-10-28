# Part 2 - Data used

**Source:** [google/fleurs](https://huggingface.co/datasets/google/fleurs), CC-BY-4.0, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.

| Enrollment language | Subset | Duration |
|---|---|---|
| Hindi | `hi_in`, development | 10.62 s |
| Tamil | `ta_in`, development | 14.24 s |
| English | `en_us`, development | 11.46 s |

Three reference recordings were crossed with one independent text per target language: **nine cloned outputs, three per Hindi/Tamil/English**. These are three reference recordings, not verified distinct speaker identities. English source data is US English. This is a small development check, not a final contributed test set.

## Target texts

- **hi:** कनान देश में बड़े जंगलो के न होने के चलते वहाँ लकड़ियाँ बहुत महंगी थी।
- **ta:** இந்த பருவத்தின் முதல் நோய் பற்றிய தகவல் ஜூலை இறுதியில் பதிவு செய்யப்பட்டது.
- **en:** There are many beaches, due to Auckland's straddling of two harbours. The most popular ones are in three areas.

## Included files

- `review/audio/`: all nine cloned clips, with their randomized review filenames.
- `review/private_key.csv`: maps each `sample_id` to language, intended text, original clip ID and audio hash.
- `review/reviewer_hi.csv`, `reviewer_ta.csv`, `reviewer_en.csv`: completed binary listening sheets.
- `enrollment_audio/`: three shared reference recordings, originally used in Part 2 and also supplied for Part 4 identity ratings.
- `Results.json`: exact reported per-language metrics and Tamil's ASR cap flag.

**Not yet included locally:** original per-item Whisper CSVs, raw WavLM item CSV, source TTS WAVs and machine-generated run receipts. The matching review WAVs and completed sheets are included. Model revisions and inference settings are on page 3 of `Baselines.md`.
