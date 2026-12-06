# Part 2 automatic measures (team 9984)

Scores of the locked Part 2 outputs (75 items, system and baseline) against the released reference recordings.
Scoring code: `scripts/evaluation/score_part2_endterm.py` (written after the freeze; `freeze.txt` lists scoring as
pending). Formulas: `src/rime/common/ps_scoring.py`; bootstrap: `src/rime/common/protocol.py` (Appendix A).

## Inputs

- Outputs: `part2/{system,baseline}/<team>/<item>.wav` of the locked `outputs.zip` (SHA-256 `2cef729e…a39be`);
  every file's bytes were checked against its generation receipt.
- Items and enrolments: the released `part2/items.csv` and `part2/enrollment/`.
- References: the answers package `ANS_9984_endterm_answers` (zip SHA-256 `4191441d…`), `part2/references/`; its
  75 pooled IDs, texts and languages equal `items.csv`.

## Command

```bash
python -B scripts/evaluation/score_part2_endterm.py features --items inputs/part2/items.csv --enr-root inputs/part2 \
    --outputs <unpacked outputs.zip> --answers <answers>/part2 --out scores/part2
python -B scripts/evaluation/score_part2_endterm.py summary --out scores/part2 --seed 20261203
```

Run on one RTX 3060 (omnivoice environment, versions in `part2_tools.json`). Three runs gave byte-identical
`part2_items.csv` and `part2_summary.csv`; GPU time of every scoring run, killed ones included, is in `gpu_runs.csv`.

## Measures

- Speaker similarity: WavLM-base-plus-sv cosine of the output to the enrolment, divided by the cosine of the
  reference recording to the same enrolment; per language, ratio of the means kept in [0, 1]; points =
  2 x mean over hi/ta/en (at most 2).
- Intelligibility: Whisper-large-v3 CER (language set to the target, NFC, lowercase, no punctuation, collapsed
  whitespace); per language (1 - mean CER) / (1 - mean reference CER) kept in [0, 1]; points = 1.5 x mean over hi/ta/en.
- Where a reference value is 0 or less, our own value is used, kept in [0, 1].
- 95% CI: 1,000 replicates, each language resampled on its own and averaged, endpoints at zero-based positions 24
  and 974, seed 20261203. System and baseline share the draws, so the difference is paired.

## Results

| Measure | Baseline | System | System - baseline |
|---|---|---|---|
| Speaker similarity (max 2) | 1.944 [1.926, 1.962] | 2.000 [1.996, 2.000] | +0.056 [0.038, 0.074] |
| Intelligibility (max 1.5) | 1.216 [1.129, 1.292] | 1.451 [1.392, 1.483] | +0.235 [0.162, 0.302] |

Raw means per language (`part2_means.csv`, written by the `summary` stage from `part2_items.csv`):

| Role | Lang | Similarity | Reference sim. | CER | Reference CER |
|---|---|---|---|---|---|
| system | hi | 0.969 | 0.955 | 12.9% | 12.5% |
| system | ta | 0.967 | 0.961 | 16.1% | 14.3% |
| system | en | 0.972 | 0.954 | 9.6% | 2.6% |
| baseline | hi | 0.970 | 0.955 | 27.5% | 12.5% |
| baseline | ta | 0.968 | 0.961 | 41.9% | 14.3% |
| baseline | en | 0.874 | 0.954 | 9.7% | 2.6% |

The system's mean similarity is above the reference recordings' in every language, so its similarity ratio is
capped at 1 and the points reach the maximum of 2; the raw cosines above show the margin the cap hides.

## Files

| File | Content |
|---|---|
| `part2_items.csv` | one row per item and role: similarity, reference similarity, CER, reference CER, both ASR texts, relative audio paths |
| `part2_summary.csv` | points, 95% CI and per-language ratios for system, baseline and their difference |
| `part2_means.csv` | raw per-language means of the four inputs to the ratios |
| `part2_tools.json` | model revisions and library versions of the scoring environment |
| `scoring.log` | console log of the final `features` + `summary` run (home-folder paths replaced by `~`) |
| `gpu_runs.csv` | GPU time of every scoring run (start, end, hours, exit code; 0.298 h in all). Exit 143 = the two duplicate runs stopped by hand |
