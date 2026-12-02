# Part 3 Sarvam-M baseline (server code, as run)

Byte-exact copies of the two scripts that produced the prescribed `sarvamai/sarvam-m`
baseline outputs on the team cluster (files dated 11 Nov 2026). Not modified.

- `rewrite_dataset_sarvam_v100_pairs_timing.py` — rewrites JSONL agent replies with
  Sarvam-M in FP16 (no quantization, V100), greedy (`do_sample=False`), thinking off
  (`enable_thinking=False`), records GPU timing.
- `compare_models_v2.py` — scores one model output, or compares two, against the gold pairs.

```bash
python -B scripts/inference/part3_sarvam_baseline/rewrite_dataset_sarvam_v100_pairs_timing.py --data-dir <data dir>
python -B scripts/inference/part3_sarvam_baseline/compare_models_v2.py --help
```

Known gaps against the end-term Appendix C settings (not fixed here, because these
are the scripts as run):
- the model revision is not pinned in code (`--model sarvamai/sarvam-m`);
- `--max-new-tokens` defaults to 512; pass `--max-new-tokens 1024` to match Appendix C.
