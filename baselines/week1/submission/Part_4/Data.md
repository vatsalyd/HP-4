# Part 4 - Data used

| Item | Data |
|---|---|
| Evaluated audio | Six Part 2 generated clips: three Hindi, three Tamil |
| Intended text | One target sentence per language, reused across three enrollment recordings |
| Speaker references | Three FLEURS enrollment recordings shared with Part 2 |
| Human labels | Separate 1-5 naturalness, pronunciation and speaker-similarity ratings |
| Label count | One human rating per criterion per clip; distinct reviewer count/qualifications not supplied |

**Included:** `review/audio/` contains all six generated clips; `review/references/` contains the three enrollment recordings; `review/ratings_hi.csv` and `review/ratings_ta.csv` contain the completed sheets with intended text and reference paths.

**Evaluators:** public SpeechMOS UTMOS22 strong for naturalness, WavLM cosine for identity, and `1 - min(1, Whisper CER)` as a temporary pronunciation proxy. One Tamil ASR token cap is inherited. MANGO and IndicConformer were not used in this initial run.

**Results:** Spearman correlations and exact reported rating/prediction file hashes are in `Results.json`; model links and revisions are on page 5 of `Baselines.md`. These six clips are a preliminary development check, not official qualifying coverage or normalized points. Word identification and pairwise ranking have no suitable items in this sample.

**Not yet included locally:** the original predictions CSV, evaluator protocol and naturalness weight-file hash receipt. Both completed rating-sheet hashes have been checked against the reported scorer output.
