# Part 2: voice cloning (section for code.zip README.md)

## System

The voice is OmniVoice (k2-fsa/OmniVoice, code @ `08be0b4`, base weights @ `c5fdb5cc`) with one LoRA trained on
37 h of quality-gated Maithili from the Part 1 manifest (sha `582b22a2`). The LoRA is merged into a standalone model,
called arm C below. Seed-VC is not used.

For Hindi, Tamil and English targets, the output length is moved toward the target language's native speaking rate
("native_shrink"). It only shortens, to between 0.75x and 1.0x of the length OmniVoice would choose from the
enrollment. Maithili targets keep OmniVoice's default length ("raw"), because in a blind listening check
native_shrink cut the last word of a Maithili sentence. Each input gets exactly one output, and we never choose
between generations.

## Setup

    python3.11 -m venv omnivoice
    omnivoice/bin/pip install -r environments/part2_voice/requirements.txt   # pinned, CUDA 12.6 wheels

Download the weights from `<DOWNLOAD LINK>` (folder `2_omnivoice_lora_merged/`). The SHA-256 of every file is listed
under arm C in `configs/part2_voice/arms.json`; `model.safetensors` is
`c52cab76ea8e8b332ede3d44f9f123436fed1a810ed3d4bd162ce561a88daaff`.

The weights can also be rebuilt from the LoRA checkpoint. On 29 Nov 2026 this command produced the same
`model.safetensors`, bit for bit: `omnivoice-merge-lora --base_model <OmniVoice c5fdb5cc> --lora_adapter
checkpoint-4000 --output_dir 2_omnivoice_lora_merged`.

## Reproducing the development result

This runs the 160 Hindi, Tamil and English dev items, with and without native_shrink, and scores them:

    CONFIG=configs/part2_voice/native_tempo_v3.json MODEL=<weights dir> PROBE=<out dir> GPUS=0 \
    OV_PY=omnivoice/bin/python SC_PY=omnivoice/bin/python \
    bash -c 'for s in check anchors selfcheck generate score report; do bash scripts/reproduce/part2_anchor_probe.sh $s; done'

`<out dir>/summary.csv` gives per-language speaker similarity (wavlm-base-plus-sv cosine to the enrollment), CER
(whisper-large-v3 with the PS normalisation), UTMOS, language-ID leakage and syllables per second.
`decision.json` holds the pre-registered checks with the Appendix A bootstrap. Each item's generation seed is the
`seed` column of the dev manifest. The dev set is built from `configs/part2_voice/dev_set_open_v1.json` (seed 20261110).

## How the model was trained

The byte-exact cluster configs and the training command are in `configs/part2_voice/cluster_37h/`. The LoRA has rank
16 on all attention and MLP projections, plus trainable audio embeddings and heads. It ran for 5000 steps at learning
rate 1e-4, with 2048 tokens per batch and 4 accumulation steps, in bf16 with seed 42. Training took 4.74 GPU-hours on
one Tesla V100-PCIE-32GB, and the model uses checkpoint 4000.

## Systems compared but not chosen

Arm A adds a second LoRA on top of arm C, trained on Indian English (Vaani, quality-gated) and 8,000 Maithili clips.
Arm B is a single LoRA from base OmniVoice, trained on all 37 h of Maithili and the same Indian English.

`bash scripts/reproduce/part2_arm.sh <A|B> all` rebuilds either arm: data, tokens, training, fixed-seed checkpoint
scoring, merge and the same evaluation. The configs are `configs/part2_voice/arm_{A,B}.json`, and the English pool is
built by `scripts/reproduce/part2_english_pool.sh`.

On the 160 dev items the three arms were within 0.2 percentage points of each other in CER and within 0.001 in
similarity. Arm A's native_shrink failed its naturalness check. A blind Maithili check of B against C (20 sentences,
8 speakers) found them tied, so we froze C, the system with the most testing behind it.

## GPU time

Since 28 Nov 2026 every GPU command has run through `scripts/reproduce/gpu_log.sh`. It appends one row per run (run,
host, GPU, start, end, hours, exit code, command) to `gpu_log.csv`, including failed and killed runs. Runs from before
that date were added from their logs and are marked as backfilled.

## Known failures

The model reads questions with statement intonation and does not pause at commas or quotes. When native_shrink
shortens an output close to 0.75x, a word is sometimes dropped, or "sh" comes out as "s".
