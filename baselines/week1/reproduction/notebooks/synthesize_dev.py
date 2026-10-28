"""Generate matched internal samples in a separate process to release GPU memory.

Called by notebook 02. Uses the official Indic Parler two-tokenizer inference API.
"""
import argparse
import contextlib
import hashlib
import json
import time
from pathlib import Path

from rime_dev import (DESCRIPTION, read_csv, sha256_file, write_csv,
                      prepare_generation_resume, save_generation_progress, write_json)


def sentence_seed(seed, sentence_id):
    return (seed + int(hashlib.sha256(sentence_id.encode("utf-8")).hexdigest()[:8], 16)) % (2**32)


@contextlib.contextmanager
def observe_decoder_stop(model):
    """Capture raw decoder termination before Parler replaces tokens with audio."""
    original = model._sample
    state = {}

    def sampled(input_ids, *args, **kwargs):
        initial_length = input_ids.shape[-1]
        output = original(input_ids, *args, **kwargs)
        sequences = getattr(output, "sequences", output)
        config = kwargs["generation_config"]
        eos = config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        last = sequences[:, -1].detach().cpu().tolist()
        finished = bool(last) and all(token in eos_ids for token in last)
        state.update(raw_decoder_length=sequences.shape[-1],
                     generated_decoder_steps=sequences.shape[-1] - initial_length,
                     prepared_max_length=config.max_length,
                     reached_length_limit=sequences.shape[-1] >= config.max_length,
                     all_codebooks_ended_with_eos=finished,
                     last_decoder_tokens=last,
                     length_cap_detected=sequences.shape[-1] >= config.max_length and not finished)
        return output

    model._sample = sampled
    try:
        yield state
    finally:
        model._sample = original


def parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--description-tokenizer", required=True)
    parser.add_argument("--sentences", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--generation-mode", choices=("checkpoint", "greedy"), default="checkpoint")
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
    do_sample = bool(model.generation_config.do_sample) if args.generation_mode == "checkpoint" else False
    generation_config = json.loads(model.generation_config.to_json_string())
    generation_config.update(do_sample=do_sample, num_beams=1, num_return_sequences=1,
                             max_new_tokens=args.max_new_tokens)
    settings = dict(do_sample=do_sample, max_new_tokens=args.max_new_tokens, seed=args.seed,
                    generation_mode=args.generation_mode, generation_config=generation_config,
                    seed_policy="(base seed + first 32 SHA256 bits of sentence_id) mod 2^32",
                    stop_detection="raw decoder tokens before waveform decoding",
                    synthesis_script_sha256=sha256_file(__file__),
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
               "duration_seconds", "generation_seconds", "length_cap_detected", "diagnostic_only", "generation_seed"]
    for row in rows:
        if row["sentence_id"] in existing:
            continue
        prompt = prompt_tokenizer(row["text"], return_tensors="pt").to("cuda")
        prompt_positions = 0 if model.config.prompt_cross_attention else prompt.input_ids.shape[-1]
        if prompt_positions + settings["max_new_tokens"] >= model.config.decoder.max_position_embeddings:
            raise ValueError("Sentence exceeds generation position budget; use shorter dev sentences")
        torch.cuda.synchronize()
        started = time.perf_counter()
        item_seed = sentence_seed(args.seed, row["sentence_id"])
        set_seed(item_seed)
        # bf16 is optional; fp32 fallback also works on older CUDA cards.
        use_bf16 = torch.cuda.is_bf16_supported()
        with observe_decoder_stop(model) as stop, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            generation = model.generate(
                input_ids=description.input_ids, attention_mask=description.attention_mask,
                prompt_input_ids=prompt.input_ids, prompt_attention_mask=prompt.attention_mask,
                do_sample=do_sample, num_beams=1, num_return_sequences=1,
                max_new_tokens=settings["max_new_tokens"], return_dict_in_generate=True,
            )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        waveform = generation.sequences[0]
        if hasattr(generation, "audios_length") and generation.audios_length is not None:
            waveform = waveform[:int(generation.audios_length[0])]
        waveform = waveform.detach().float().cpu().numpy().squeeze()
        if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
            raise ValueError(f"Invalid generated waveform: {row['sentence_id']}")
        if not stop:
            raise RuntimeError("No decoder termination observed; check the pinned Parler generation API")
        capped = stop["length_cap_detected"]
        # Preserve failures in the evaluated set instead of improving a score by dropping them.
        write_json(target / (row["sentence_id"] + ".termination.json"), stop)
        audio = target / (row["sentence_id"] + ".wav")
        partial = audio.with_name(audio.name + ".partial")
        sf.write(partial, waveform, sample_rate, subtype="FLOAT", format="WAV")
        partial.replace(audio)
        records.append(dict(system=args.system, sentence_id=row["sentence_id"], reference_text=row["text"],
                            audio_path=audio.relative_to(run).as_posix(), audio_sha256=sha256_file(audio),
                            duration_seconds=len(waveform) / sample_rate, generation_seconds=seconds,
                            length_cap_detected=capped, diagnostic_only=args.allow_length_cap,
                            generation_seed=item_seed))
        save_generation_progress(target, records, columns)
        reason = "LENGTH CAP: inspect output" if capped else "EOS" if stop["all_codebooks_ended_with_eos"] else "other stopping criterion"
        print(f"{args.system}: {row['sentence_id']}, {len(waveform) / sample_rate:.2f}s audio; stop={reason}", flush=True)
    write_csv(target / "samples.csv", records, columns)
    capped_count = sum(str(r["length_cap_detected"]).lower() == "true" for r in records)
    write_json(target / "generation_summary.json", dict(sentences=len(records),
               length_capped_items=capped_count, all_outputs_preserved=True,
               note="Finite output is not a quality pass. Inspect and report capped/failed speech; do not omit it from aggregate scores."))


if __name__ == "__main__":
    main()
