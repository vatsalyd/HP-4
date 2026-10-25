"""Generate matched internal samples in a separate process to release GPU memory.

Called by notebook 02. Uses the official Indic Parler two-tokenizer inference API.
"""
import argparse
import json
import time
from pathlib import Path

from rime_dev import (DESCRIPTION, read_csv, sha256_file, write_csv,
                      prepare_generation_resume, save_generation_progress)


def parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--description-tokenizer", required=True)
    parser.add_argument("--sentences", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--allow-length-cap", action="store_true",
                        help="Technical smoke output only; never a development quality result")
    return parser


def main():
    args = parser().parse_args()
    if not args.max_new_tokens > 0:
        raise ValueError("Choose a positive generation limit")
    if args.allow_length_cap and not args.system.startswith("smoke_"):
        raise ValueError("Length-capped outputs are permitted only for a smoke_ diagnostic system")
    import re
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.system) or args.system in (".", ".."):
        raise ValueError("Provide a safe output system name")
    rows = read_csv(args.sentences)
    if not rows or len({r["sentence_id"] for r in rows}) != len(rows):
        raise ValueError("Provide non-empty development rows with unique sentence IDs")
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", r["sentence_id"]) or r["sentence_id"] in (".", "..")
           or not r["text"].strip() for r in rows):
        raise ValueError("Development sentences need safe IDs and non-empty text")
    import numpy as np
    import soundfile as sf
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer, set_seed
    if not torch.cuda.is_available():
        raise RuntimeError("This generation script expects one visible CUDA GPU")
    set_seed(args.seed)
    run = Path(args.run_dir).resolve()
    target = run / "samples" / args.system
    # Float32 parameters + autocast matches the upstream training loading style.
    model, loading = ParlerTTSForConditionalGeneration.from_pretrained(
        args.model, attn_implementation={"decoder": "sdpa", "text_encoder": "eager"},
        output_loading_info=True,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Saved checkpoint did not reload cleanly: {loading}")
    model = model.to("cuda").eval()
    prompt_tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    description_tokenizer = AutoTokenizer.from_pretrained(args.description_tokenizer)
    description = description_tokenizer(DESCRIPTION, return_tensors="pt").to("cuda")
    sample_rate = model.config.sampling_rate
    weights = sorted(Path(args.model).glob("*.safetensors"))
    if not weights:
        raise ValueError("No saved local model weights to verify before generation")
    settings = dict(do_sample=False, max_new_tokens=args.max_new_tokens, seed=args.seed,
                    description=DESCRIPTION, sample_rate=sample_rate, attention="sdpa",
                    sentences_sha256=sha256_file(args.sentences),
                    weights={p.name: sha256_file(p) for p in weights},
                    description_tokenizer=str(Path(args.description_tokenizer).resolve()),
                    diagnostic_allow_length_cap=args.allow_length_cap)
    if args.max_new_tokens <= model.config.decoder.num_codebooks:
        raise ValueError("Generation limit must exceed the codec delay")
    records = prepare_generation_resume(target, settings, run)
    existing = {r["sentence_id"]: r for r in records}
    expected = {r["sentence_id"]: r["text"] for r in rows}
    if any(r["system"] != args.system or expected.get(r["sentence_id"]) != r["reference_text"] for r in records):
        raise ValueError("Generation progress does not match requested sentences/system")
    columns = ["system", "sentence_id", "reference_text", "audio_path", "audio_sha256",
               "duration_seconds", "generation_seconds", "length_cap_detected", "diagnostic_only"]
    for row in rows:
        if row["sentence_id"] in existing:
            continue
        prompt = prompt_tokenizer(row["text"], return_tensors="pt").to("cuda")
        prompt_positions = 0 if model.config.prompt_cross_attention else prompt.input_ids.shape[-1]
        if prompt_positions + settings["max_new_tokens"] >= model.config.decoder.max_position_embeddings:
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
        capped = len(waveform) / sample_rate >= cap_seconds - 0.1
        if capped and not args.allow_length_cap:
            raise ValueError("Generation reached its length cap. Inspect/revise the generation limit equally for both systems.")
        audio = target / (row["sentence_id"] + ".wav")
        partial = audio.with_name(audio.name + ".partial")
        sf.write(partial, waveform, sample_rate, subtype="FLOAT", format="WAV")
        partial.replace(audio)
        records.append(dict(system=args.system, sentence_id=row["sentence_id"], reference_text=row["text"],
                            audio_path=audio.relative_to(run).as_posix(), audio_sha256=sha256_file(audio),
                            duration_seconds=len(waveform) / sample_rate, generation_seconds=seconds,
                            length_cap_detected=capped, diagnostic_only=args.allow_length_cap))
        save_generation_progress(target, records, columns)
        print(f"{args.system}: {row['sentence_id']}, {len(waveform) / sample_rate:.2f}s audio", flush=True)
    write_csv(target / "samples.csv", records, columns)


if __name__ == "__main__":
    main()
