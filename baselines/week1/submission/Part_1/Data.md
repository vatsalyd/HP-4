# Part 1 - Data used

| Data | Use / size |
|---|---|
| ARTPARK-IISc/Vaani, `audio/Maithili/` | Entire pinned 259,081-clip pool scanned |
| Prescribed cleaned baseline | 10,031 pairs, 18.437197 hours, 927 speakers |
| Precision review | 50 sampled original Vaani clips; one native reviewer |
| Voice development | Five selected Maithili texts, synthesized by the baseline-data TTS; one native reviewer |

**Source revision:** `9e6ed4f94f7060e633cbc500480623ae7521522c`.

**Source:** [ARTPARK-IISc/Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani).

**Included:** 50 original clips in `precision/audio/original/`, the exact selection in `precision/selection.json`, completed `precision/reviewer_A.csv` (29/50 passes), five generated clips in `voice/audio/`, completed `voice/reviewer_A.csv`, and `voice/dev_sentences.csv`. The development texts were initially AI drafts selected by the team; they are development text, not the official contributed test set. No external Maithili speech was added.

**Not yet included locally:** the complete baseline manifest, original per-item Whisper CSV and trained-model file-hash receipt. The completed 50-pair sheet has been recovered locally, its SHA-256 matches the reported scorer output, and its 29/50 pass count has been checked. The blank template is excluded.

`File_Hashes.txt` lists SHA-256 values for included files. Model links and inference settings are on page 2 of `Baselines.md`.
