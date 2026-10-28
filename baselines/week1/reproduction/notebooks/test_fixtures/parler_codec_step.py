# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# http://www.apache.org/licenses/LICENSE-2.0
# Distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
"""Exact encoding step from the pinned Hugging Face Parler trainer.

Source: https://github.com/huggingface/parler-tts/blob/
d108732cd57788ec86bc857d99a6cabd66663d68/training/run_parler_tts_training.py
"""
def apply_audio_decoder(batch):
    len_audio = batch.pop("len_audio")
    audio_decoder.to(batch["input_values"].device).eval()
    if bandwidth is not None:
        batch["bandwidth"] = bandwidth
    elif "num_quantizers" in encoder_signature:
        batch["num_quantizers"] = num_codebooks
    elif "num_codebooks" in encoder_signature:
        batch["num_codebooks"] = num_codebooks
    elif "n_quantizers" in encoder_signature:
        batch["n_quantizers"] = num_codebooks

    with torch.no_grad():
        labels = audio_decoder.encode(**batch)["audio_codes"]
    output = {}
    output["len_audio"] = len_audio
    # (1, bsz, codebooks, seq_len) -> (bsz, seq_len, codebooks)
    output["labels"] = labels.squeeze(0).transpose(1, 2)

    # if `pad_to_max_length`, the maximum corresponding audio length of the current batch is max_duration*sampling_rate
    max_length = len_audio.max() if padding != "max_length" else max_target_length
    output["ratio"] = torch.ones_like(len_audio) * labels.shape[-1] / max_length
    return output
