# 37 h OmniVoice runs on the V100 cluster (arm C's model)

Byte-exact copies of the configs used on the cluster (2 x Tesla V100-PCIE-32GB), 22 Nov 2026:

- `cfg_lora_gpu0.json` + `data_config_37h.json`: the LoRA run that produced arm C (r16, 5000 steps, 2048 tokens x 4
  accumulation, bf16, seed 42). `c_initial_config.json` is the config the trainer recorded in the run folder.
- `cfg_full_gpu1.json`: the full fine-tune run on GPU 1 (compared, not chosen).

Command (OmniVoice @ 08be0b4, `environments/part2_voice/requirements.txt`):

    accelerate launch --gpu_ids 0 --num_processes 1 -m omnivoice.cli.train \
        --train_config cfg_lora_gpu0.json --data_config data_config_37h.json --output_dir exp/omnivoice_lora
    omnivoice-merge-lora --base_model <OmniVoice c5fdb5cc> --lora_adapter exp/omnivoice_lora/checkpoint-4000 \
        --output_dir 2_omnivoice_lora_merged

Checked on 29 Nov 2026 (CSE): merging base OmniVoice with `checkpoint-4000` reproduces arm C's `model.safetensors`
bit for bit (sha256 c52cab76ea8e8b332ede3d44f9f123436fed1a810ed3d4bd162ce561a88daaff).

Why step 4000: the trainer's own eval loss (every 500 steps; it redraws masks on every call, so it is noisy) was
4.276, 4.663, 4.138, 4.356, 4.338, 4.307, 4.350, 4.150, 4.224, 4.493 for steps 500..5000. Step 4000 is the
second lowest (1500 is lowest). No fixed-seed dev-loss run of these checkpoints is on record, so the choice of step
4000 over 1500 is not backed by a stronger measure here.

LoRA training time: 15:07:46 -> 19:52:23 (4.74 GPU-hours, V100). Training data: the quality-gated 37 h Maithili
manifest (sha 582b22a2) tokenised to `data/omnivoice_37h/tokens/{train,dev}`. Paths inside the configs are the
cluster's; they are kept unchanged so the files stay byte-exact.
