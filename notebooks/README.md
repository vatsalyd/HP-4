# Part 1 baselines: prescribed data and trained voice control

**Current next step:** the baseline data collection is complete. Follow [TTS_TRAINING_LATER.md](TTS_TRAINING_LATER.md): run the short GPU smoke test first, then the minimal one-decoder-layer training recipe on all 10,031 pairs. The smoke test checks codec encoding, batching, backward gradients, checkpoint save/reload and short synthesis; its outputs are diagnostic only. The sections below describe the separate data/precision workflow.

Use [REMOTE_RUNBOOK.md](REMOTE_RUNBOOK.md). The current workflow:

1. Processes the **complete pinned Vaani Maithili pool** with the prescribed baseline procedure.
2. Saves original audio, the complete manifest, hashes and provenance.
3. Prepares a small native-review sample drawn from that complete manifest.
4. Calculates **development pair precision** from actual judgements and writes `baseline_dev_results.csv` and `baseline_dev_report.md`.

`rime_cli.py` is data-only. It does not run ASR, train a model, generate speech or require CUDA. Dataset counts/hours are statistics; they are not labelled as precision. Precision stays blank/pending until native review is complete.

The default development review budget is **50 pairs with one native reviewer**, explicitly a preliminary estimate. These are editable implementation choices, not organiser requirements. Change `--review-pairs` / `--reviewers` if needed. They never reduce the complete baseline dataset. The clarified document asks for first baseline scores on your own dev data in Week 1 but gives no minimum Week-1 review quota. The later official evaluation uses 200 positions and at least two native listeners.

## Relevant files

| File | Purpose |
|---|---|
| `rime_cli.py` | Build baseline, prepare dev review, score pairs, export report |
| `rime_dev.py` | Prescribed cleaning, hashes, completeness checks and scoring |
| `vaani_source.py` | Sequential cached shard downloads, temporary-network retries and local Parquet reading |
| `setup_server.sh` | Remote CPU/data setup by default; existing setup can be reused |
| `requirements-data.txt` | Core data dependencies; no Torch/training stack |
| `01_Maithili_Baseline_CSV_and_Dev_Score.ipynb` | Optional notebook for the same data workflow |
| `test_contracts.py` | Dependency-free contract tests |

Training uses `rime_training_cli.py`, `train_12gb.py`, `synthesize_dev.py` and notebook 02. The data-only precision score is not the voice-gain result, the whole Part 1 evaluation or the entire Week-1 submission across all four parts.

Rule authority: `InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf`, choosing-track requirements and Part 1 baseline/evaluation rules, pp. 4–6. The frozen submission draft is unchanged. No measured result is prefilled, and no dependencies were installed locally for these edits.
