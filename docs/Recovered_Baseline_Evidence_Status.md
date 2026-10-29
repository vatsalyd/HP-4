# Recovered baseline evidence status

**Verified:** 29 October 2026 · **Scope:** FND-02, original small-file SSH recovery. No model inference/training or changes to existing baseline files.

## Location and preservation

The successful transfer is arranged at:

```text
baselines/week1/recovered_from_ssh/week1_small_20261029_124611_48f46d74/
  Part_1/data/                 complete 10,031-pair manifest and audit/summary
  Part_1/precision_review/     original selections, completed reviews and scores
  Part_1/training/             configuration, populations, gradient/hash receipts
  Part_1/voice_evaluation/     mappings, synthesis settings, ASR/review results
  Part_2/                     cloning protocols, manifests and per-item scores
  Part_4/                     evaluator protocol, predictions and human ratings
  Source/                     server source, packages and Git/vendor identity
```

**146 files** arrived in a **3.557 MiB ZIP**. Every transferred file matches its inventory SHA-256; no selected files were missing or skipped. This does not mean large excluded artifacts were backed up. Original bytes and original server paths inside CSV/config files were retained. The submitted baseline folder and its ZIP were not updated.

ZIP SHA-256:

```text
a05d6d738ae50af3bd1f652ecde44b9bdf29f8b5796f2d61e992b26984da4e13
```

Local reports, kept outside `baselines/`:

```text
evaluation/dev/ssh_import_reports/week1_small_20261029_124611_48f46d74.json
evaluation/dev/ssh_import_reports/week1_small_20261029_124611_48f46d74.audit.json
```

The audit passed **34 checks** covering inventory/archive hashes, population identity, reviews, available audio hashes, training/config/source lineage and numerical recomputation. Recovered runtime folders/reports are ignored by Git pending explicit review; their presence on this machine is not a guarantee that another clone contains them.

## Confirmed from originals

| Evidence | Verification |
|---|---|
| Full P1 manifest | 10,031 rows, 10,031 unique pair IDs and unique audio hashes; 18.437197 hours; 927 speakers |
| Manifest identity | SHA-256 `271fdc8a630b9fd8b3a90a30622ab00ff51279d68cdee39ce5224909b6629c36` matches the submitted value |
| Training population | `train_population.csv` is byte-identical to that complete manifest |
| Pair precision | Recounted 29/50 = 0.58 from completed original reviewer sheet; all reviewed text/IDs match the manifest; 50 locally available review WAV hashes match it |
| P1 voice check | Recounted 3/5 intelligible and 5/5 natural; all five local review WAVs match the recovered ID/audio mapping |
| P1 Whisper proxy | Recomputed mean per-item CER 0.9279926108374384 from five original hypotheses/results; remains a Maithili language proxy |
| Completed training | Receipt records 1,254 updates, complete baseline population and a non-diagnostic run; training config hash matches |
| Gradients | Original gradient receipt records 10,031 backward calls and finite nonzero gradients |
| Voice generation weights | Five-sentence generation settings record the same trained-weight hash as training completion |
| Part 2 similarity | Recomputed H/T/E means 0.867754062016805 / 0.8734476566314697 / 0.8234034180641174; equal mean matches the original report |
| Part 2 CER | Recomputed H/T/E means 0.1642512077294686 / 1.072072072072072 / 0.037383177570093455 |
| Part 4 evidence | Predictions and rating hashes match; reused WavLM/Whisper per-item hashes match its evaluator protocol |
| Part 4 correlations | Recomputed all six Spearman values; their equal mean is 0.25 |

The Tamil per-item CERs are **0.135135**, **2.783784** and **0.297297**. The middle item (`fleurs_ta_ta`) has the ASR cap flag and substantially increases the mean. All three remain included. This identifies the problematic item; it does not prove whether the underlying audio or ASR caused the error.

## Weight identity recovered, weights not downloaded

The training-completion receipt and voice-generation protocol both record:

```text
model.safetensors
6165ceff51559174d7966df90c0440e287bcee4378e9c8a184821f8533f288e1
```

The Part 4 evaluator protocol records this UTMOS weight hash:

```text
38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff
```

These are original recorded hashes, not new local hashes of absent weight files. The actual trained TTS weights remain the highest-priority separate backup.

## Source lineage resolved

The captured current `rime_dev.py`, `rime_training_cli.py` and `synthesize_dev.py` differ from their earlier training-setup hashes. They were preserved without alteration.

All three earlier exact file hashes are recoverable from **Git commit `f117ba2dfc97c89577da0ce02a58acee96062e66`**, at the historical `notebooks/<filename>` paths. The captured `train_12gb.py` already matches the training receipt. The captured current synthesis script separately matches the later five-sentence generation-settings hash. Thus the current server snapshot must not be mistaken for one unchanged source version used at every stage, but the examined training/generation lineage is accounted for.

Captured vendor revisions are clean and match the recorded choices:

- Parler-TTS: `d108732cd57788ec86bc857d99a6cabd66663d68`.
- Seed-VC: `51383efd921027683c89e5348211d93ff12ac2a8`.
- SpeechMOS: `ed25eacbfa42b99156c36ebec67a733b5dbb9b79`.

## What still needs a separate backup

1. **Final trained TTS weights and model assets:** original `artifacts/baseline_tts_3060_minimal_v4/model/`, plus optimizer/checkpoint state if faithful resume is wanted.
2. **The complete retained audio corpus:** the manifest is local, but its 10,031 WAVs were not included in this small transfer. The pinned public Vaani source remains the recovery source if needed.
3. **Any larger/generated audio not already in the submitted local packet**, if retaining all intermediate source speech and diagnostic runs matters.

Public starting/scoring weights can normally be downloaded again at recorded revisions; our trained weights cannot be replaced by merely downloading Indic Parler. Native ratings, original per-item scores and the manifest have now been recovered. No Part 3 result was created by this transfer.

See [SSH_Baseline_Backup.md](SSH_Baseline_Backup.md) for the original server paths and [Fetch_Small_SSH_Evidence.md](Fetch_Small_SSH_Evidence.md) for the transfer procedure.
