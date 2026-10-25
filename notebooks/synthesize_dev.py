"""Generate matched internal samples in a separate process to release GPU memory.

Called by notebook 02. Uses the official Indic Parler two-tokenizer inference API.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer, set_seed

from rime_dev import DESCRIPTION, read_csv, sha256_file, write_csv, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--description-tokenizer", required=True)
    parser.add_argument("--sentences", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This generation script expects one visible CUDA GPU")
    set_seed(args.seed)
    run = Path(args.run_dir).resolve()
    target = run / "samples" / args.system
    if target.exists():
        raise FileExistsError(f"Choose a new run/system folder: {target}")
    target.mkdir(parents=True)
    # Float32 parameters + autocast matches the upstream training loading style.
    model = ParlerTTSForConditionalGeneration.from_pretrained(
        args.model, attn_implementation={"decoder": "eager", "text_encoder": "eager"}
    ).to("cuda").eval()
    prompt_tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    description_tokenizer = AutoTokenizer.from_pretrained(args.description_tokenizer)
    description = description_tokenizer(DESCRIPTION, return_tensors="pt").to("cuda")
    sample_rate = model.config.sampling_rate
    settings = dict(do_sample=False, max_new_tokens=2048, seed=args.seed,
                    description=DESCRIPTION, sample_rate=sample_rate)
    records = []
    for row in read_csv(args.sentences):
        prompt = prompt_tokenizer(row["text"], return_tensors="pt").to("cuda")
        if prompt.input_ids.shape[-1] + settings["max_new_tokens"] >= model.config.decoder.max_position_embeddings:
            raise ValueError("Sentence exceeds generation position budget; use shorter dev sentences")
        torch.cuda.synchronize()
        started = time.perf_counter()
        # bf16 is optional; fp32 fallback also works on older CUDA cards.
        use_bf16 = torch.cuda.is_bf16_supported()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            generation = model.generate(
                input_ids=description.input_ids, attention_mask=description.attention_mask,
                prompt_input_ids=prompt.input_ids, prompt_attention_mask=prompt.attention_mask,
                do_sample=False, max_new_tokens=settings["max_new_tokens"], return_dict_in_generate=True,
            )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        waveform = generation.sequences[0]
        if hasattr(generation, "audios_length") and generation.audios_length is not None:
            waveform = waveform[:int(generation.audios_length[0])]
        waveform = waveform.detach().float().cpu().numpy().squeeze()
        if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
            raise ValueError(f"Invalid generated waveform: {row['sentence_id']}")
        # A waveform approaching the token cap needs inspection; don't silently score it.
        hop = getattr(model.config.audio_encoder, "hop_length", 512)
        cap_seconds = (settings["max_new_tokens"] - model.config.decoder.num_codebooks) * hop / sample_rate
        if len(waveform) / sample_rate >= cap_seconds - 0.1:
            raise ValueError("Generation reached its length cap. Inspect/revise the generation limit equally for both systems.")
        audio = target / (row["sentence_id"] + ".wav")
        sf.write(audio, waveform, sample_rate, subtype="FLOAT")
        records.append(dict(system=args.system, sentence_id=row["sentence_id"], reference_text=row["text"],
                            audio_path=audio.relative_to(run).as_posix(), audio_sha256=sha256_file(audio),
                            duration_seconds=len(waveform) / sample_rate, generation_seconds=seconds))
        print(f"{args.system}: {row['sentence_id']}, {len(waveform) / sample_rate:.2f}s audio", flush=True)
    write_csv(target / "samples.csv", records,
              ["system", "sentence_id", "reference_text", "audio_path", "audio_sha256", "duration_seconds", "generation_seconds"])
    write_json(target / "generation_settings.json", settings)


if __name__ == "__main__":
    main()
