"""Pinned Whisper development CER; run separately after TTS generation.

CPU is the default. Maithili has no native Whisper language token, so any
Maithili run requires an explicit proxy note and is labelled provisional.
No model or inference dependency is imported until main() is invoked.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import unicodedata
from pathlib import Path

from rime_dev import edit_distance, read_csv, sha256_file, write_csv, write_json
from vaani_source import retry_network_call

MODEL = "openai/whisper-large-v3"
REVISION = "06f233fe06e710322aca913c1bc4249a0d71fce1"


def normalize_text(text):
    text = unicodedata.normalize("NFC", text).lower()
    return " ".join("".join(c for c in text if not unicodedata.category(c).startswith("P")).split())


def score_text(reference, hypothesis):
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    if not ref:
        raise ValueError("Reference is empty after PS normalization")
    errors = edit_distance(ref, hyp)
    return dict(normalized_reference=ref, normalized_hypothesis=hyp,
                errors=errors, reference_characters=len(ref), cer=errors / len(ref))


def language_status(text_language, whisper_language, proxy_note):
    proxy = whisper_language == "auto" or text_language != whisper_language
    if proxy and not proxy_note.strip():
        raise ValueError("This language configuration is a proxy. Supply --proxy-note and disclose it; it is not an approved Maithili language setting.")
    return "provisional_language_proxy" if proxy else "specified_language"


def termination_status(ids, generated_steps, eos_token_id, max_new_tokens):
    """Use actual decoder steps; total sequence length also includes prompt tokens."""
    eos = set(eos_token_id if isinstance(eos_token_id, (tuple, list)) else [eos_token_id])
    ended = bool(ids) and ids[-1] in eos
    return dict(asr_generated_steps=generated_steps, asr_sequence_tokens=len(ids),
                asr_ended_with_eos=ended,
                asr_length_capped=generated_steps >= max_new_tokens and not ended)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", required=True, help="Generated samples.csv with reference_text, audio_path and audio_sha256")
    p.add_argument("--audio-root", required=True, help="Root used by audio_path in samples.csv")
    p.add_argument("--output", required=True)
    p.add_argument("--text-language", required=True, choices=("mai", "hi", "ta", "en"))
    p.add_argument("--whisper-language", required=True, choices=("auto", "hi", "ta", "en"))
    p.add_argument("--proxy-note", default="")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return p


def main():
    args = parser().parse_args()
    status = language_status(args.text_language, args.whisper_language, args.proxy_note)
    samples, root, output = Path(args.samples).resolve(), Path(args.audio_root).resolve(), Path(args.output).resolve()
    rows = read_csv(samples)
    if not rows or len({r["sentence_id"] for r in rows}) != len(rows):
        raise ValueError("Provide a non-empty sample manifest with unique sentence IDs")
    paths = []
    for row in rows:
        if str(row.get("diagnostic_only", "")).lower() in ("true", "1"):
            raise ValueError("Smoke outputs cannot be used as voice quality scores")
        path = (root / row["audio_path"]).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != row["audio_sha256"]:
            raise ValueError("Generated audio is missing, moved or changed")
        score_text(row["reference_text"], "")  # Validate the reference before a download.
        paths.append(path)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Protecting existing scores; choose a new output directory")

    import soundfile as sf
    import torch
    import torchaudio
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; finish training/release its GPU before ASR")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    started = time.perf_counter()
    snapshot = retry_network_call(lambda: snapshot_download(
        repo_id=MODEL, revision=REVISION, max_workers=1, etag_timeout=60,
        allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"]), label="Whisper checkpoint")
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(snapshot, local_files_only=True,
                torch_dtype=dtype, use_safetensors=True, low_cpu_mem_usage=True,
                attn_implementation="sdpa").to(args.device).eval()
    # Explicit task/language already override the checkpoint's legacy forced IDs.
    # Clear them to remove the warning without changing the requested decoding.
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    settings = dict(model=MODEL, revision=REVISION, task="transcribe", do_sample=False,
                    num_beams=1, max_new_tokens=440, text_language=args.text_language,
                    whisper_language=args.whisper_language, device=args.device,
                    dtype=str(dtype), status=status, proxy_note=args.proxy_note,
                    normalization="Unicode NFC; lowercase; delete Unicode punctuation; collapse whitespace",
                    averaging="arithmetic mean of per-item CER; CER is not clamped",
                    forced_decoder_ids=None,
                    asr_length_cap_policy="retain complete returned hypothesis and all items; flag affected CER as provisional")
    results = []
    language_ids = {v: k for k, v in model.generation_config.lang_to_id.items()}
    for row, path in zip(rows, paths):
        audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if len(audio) == 0 or len(audio) / sample_rate > 30:
            raise ValueError("This short-dev scorer requires non-empty clips of at most 30 seconds; it never silently truncates")
        wave = torch.from_numpy(audio)
        if sample_rate != 16000:
            wave = torchaudio.functional.resample(wave, sample_rate, 16000)
        inputs = processor(wave.numpy(), sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        inputs = inputs.to(args.device)
        inputs["input_features"] = inputs["input_features"].to(dtype=dtype)
        with torch.inference_mode():
            generated = model.generate(**inputs, task="transcribe",
                    language=None if args.whisper_language == "auto" else args.whisper_language,
                    do_sample=False, num_beams=1, max_new_tokens=440,
                    return_dict_in_generate=True, output_scores=True)
        tokens = generated.sequences
        ids = tokens[0].detach().cpu().tolist()
        termination = termination_status(ids, len(generated.scores), model.generation_config.eos_token_id, 440)
        hypothesis = processor.batch_decode(tokens, skip_special_tokens=True)[0]
        result = dict(sentence_id=row["sentence_id"], audio_sha256=row["audio_sha256"],
                      length_cap_detected=str(row.get("length_cap_detected", "")).lower() in ("true", "1"),
                      reference_text=row["reference_text"], whisper_transcript=hypothesis,
                      model_language_token=next((language_ids[t] for t in ids if t in language_ids), "not_returned"),
                      **termination,
                      **score_text(row["reference_text"], hypothesis))
        results.append(result)
        suffix = " [ASR TOKEN LIMIT: provisional; transcript retained]" if result["asr_length_capped"] else ""
        print(f"{row['sentence_id']}: CER={result['cer']:.4f}{suffix}", flush=True)
        # Scores are used only to count generated steps, not kept across clips.
        del generated, tokens
    asr_caps = sum(r["asr_length_capped"] for r in results)
    summary = dict(items=len(results), whisper_cer_mean=sum(r["cer"] for r in results)/len(results),
                   length_capped_items=sum(r["length_cap_detected"] for r in results),
                   asr_length_capped_items=asr_caps,
                   metric_status="provisional_asr_length_capped" if asr_caps else "completed_within_asr_budget",
                   corpus_cer_extra=sum(r["errors"] for r in results)/sum(r["reference_characters"] for r in results),
                   settings=settings, samples_sha256=sha256_file(samples),
                   wall_seconds=time.perf_counter()-started,
                   note="ASR error can reflect recognition error. All input items remain in the mean; capped hypotheses are retained unchanged and make this a provisional bounded-ASR CER. Inspect whisper_items.csv and pair with native listening. Language-proxy status, if any, is separately recorded in settings.")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "whisper_items.csv", results, list(results[0]))
    write_json(output / "whisper_dev_results.json", summary)
    write_csv(output / "whisper_dev_results.csv", [dict(metric="whisper_cer_mean", value=summary["whisper_cer_mean"],
              items=len(results), status=status, text_language=args.text_language,
              whisper_language=args.whisper_language, notes=args.proxy_note)],
              ["metric", "value", "items", "status", "text_language", "whisper_language", "notes"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
