"""Run the Part 4 public evaluator on the PS clip manifest.

Naturalness: public SpeechMOS UTMOS22 strong. Speaker similarity: cosine from
WavLM-base-plus-sv. Pronunciation: disclosed Whisper CER proxy. Minimal-pair
word decision: decode actual audio, then match the two supplied candidates;
otherwise abstain as ``unclear``.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import unicodedata
from math import gcd
from pathlib import Path
from typing import Any

from rime.part4_evaluator.contracts import read_manifest, write_score_csv, write_score_diagnostics


SPEECHMOS_COMMIT = "ed25eacbfa42b99156c36ebec67a733b5dbb9b79"
UTMOS_WEIGHT_NAME = "utmos22_strong_step7459_v1.pt"
UTMOS_WEIGHT_URL = "https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/" + UTMOS_WEIGHT_NAME
WAVLM_MODEL = "microsoft/wavlm-base-plus-sv"
WAVLM_REVISION = "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
WHISPER_MODEL = "openai/whisper-large-v3"
WHISPER_REVISION = "06f233fe06e710322aca913c1bc4249a0d71fce1"
CANONICAL_SAMPLE_RATE = 16000


def normalize_text(value: str) -> str:
    text = unicodedata.normalize("NFC", value).casefold()
    return " ".join("".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text).split())


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Whitespace-normalized CER for the disclosed ASR proxy."""
    ref, hyp = normalize_text(reference).replace(" ", ""), normalize_text(hypothesis).replace(" ", "")
    if not ref:
        raise ValueError("reference text is empty after normalization")
    previous = list(range(len(hyp) + 1))
    for row_index, rchar in enumerate(ref, start=1):
        current = [row_index]
        for col_index, hchar in enumerate(hyp, start=1):
            current.append(min(current[-1] + 1, previous[col_index] + 1, previous[col_index - 1] + (rchar != hchar)))
        previous = current
    return previous[-1] / len(ref)


def heard_candidate(hypothesis: str, target: str, contrast: str) -> str:
    """Map actual ASR tokens to one candidate; ambiguous/missing evidence abstains."""
    normalized_hyp = f" {normalize_text(hypothesis)} "
    target_norm, contrast_norm = normalize_text(target), normalize_text(contrast)
    if not target_norm or not contrast_norm or target_norm == contrast_norm:
        raise ValueError("minimal-pair candidates must be non-empty and different")
    target_found = f" {target_norm} " in normalized_hyp
    contrast_found = f" {contrast_norm} " in normalized_hyp
    if target_found == contrast_found:
        return "unclear"
    return target if target_found else contrast


def _load_wave(path: Path, sf: Any, np: Any, torch: Any, torchaudio: Any):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"empty or non-finite audio: {path}")
    if not isinstance(sr, (int, np.integer)) or sr <= 0:
        raise ValueError(f"invalid audio sample rate {sr!r}: {path}")

    # Always downmix first. Resampling changes the sample grid while preserving
    # elapsed time, so it does not speed up or slow down the speaker.
    wave = torch.from_numpy(audio.mean(axis=1))
    if sr != CANONICAL_SAMPLE_RATE:
        try:
            wave = torchaudio.functional.resample(
                wave.unsqueeze(0), orig_freq=sr, new_freq=CANONICAL_SAMPLE_RATE
            ).squeeze(0)
        except Exception as primary_error:
            # Polyphase fallback covers valid rates even if the torchaudio
            # backend cannot handle a particular input/backend combination.
            try:
                from scipy.signal import resample_poly

                factor = gcd(int(sr), CANONICAL_SAMPLE_RATE)
                converted = resample_poly(
                    wave.detach().cpu().numpy(),
                    up=CANONICAL_SAMPLE_RATE // factor,
                    down=int(sr) // factor,
                ).astype(np.float32, copy=False)
                wave = torch.from_numpy(converted)
            except Exception as fallback_error:
                raise RuntimeError(
                    f"could not resample {path} from {sr} Hz to {CANONICAL_SAMPLE_RATE} Hz "
                    "with torchaudio or the scipy polyphase fallback "
                    f"(torchaudio error: {primary_error}; fallback error: {fallback_error})"
                ) from fallback_error
    if wave.ndim != 1 or wave.numel() == 0:
        raise ValueError(f"audio conversion did not produce non-empty mono audio: {path}")
    return wave


def _load_whisper(model_id: str, revision: str, cache: Path, local_only: bool, device: str):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(model_id, revision=revision, cache_dir=cache, local_files_only=local_only)
    # Whisper's pinned checkpoint is stored in fp16. Keep its native dtype to
    # avoid doubling model memory during local inference, especially on CPU.
    model = WhisperForConditionalGeneration.from_pretrained(
        model_id,
        revision=revision,
        cache_dir=cache,
        local_files_only=local_only,
        dtype=torch.float16,
    )
    # Some published Whisper snapshots predate Transformers' language/task
    # generation maps. Rebuild them from the pinned tokenizer's own special
    # tokens so language detection and explicit hi/ta transcription work.
    _configure_whisper_generation(model.generation_config, processor.tokenizer)
    model.to(device).eval()
    return processor, model


def _configure_whisper_generation(generation_config: Any, tokenizer: Any) -> None:
    token_to_id = tokenizer.get_vocab()
    language_tokens = {
        token: int(token_to_id[token])
        for token in token_to_id
        if re.fullmatch(r"<\|[a-z]{2,3}\|>", token)
    }
    task_tokens = ("<|transcribe|>", "<|translate|>")
    missing = [token for token in task_tokens if token not in token_to_id]
    if not language_tokens or missing:
        raise ValueError("pinned Whisper tokenizer is missing language/task special tokens")
    generation_config.lang_to_id = language_tokens
    generation_config.task_to_id = {token[2:-2]: int(token_to_id[token]) for token in task_tokens}
    generation_config.is_multilingual = True


def _transcribe(wave: Any, language: str, processor: Any, model: Any, torch: Any, device: str) -> str:
    inputs = processor(wave.cpu().numpy(), sampling_rate=16000, return_tensors="pt")
    features = inputs.input_features.to(device=device, dtype=next(model.parameters()).dtype)
    if language == "hi":
        prompt_language = "hindi"
    elif language == "ta":
        prompt_language = "tamil"
    else:  # Hinglish is code-mixed; let Whisper detect the language/script.
        prompt_language = None
    with torch.inference_mode():
        tokens = model.generate(input_features=features, task="transcribe", language=prompt_language)
    return processor.batch_decode(tokens, skip_special_tokens=True)[0]


def _speaker_embedding(wave: Any, processor: Any, model: Any, torch: Any, device: str):
    if wave.ndim != 1 or wave.numel() == 0:
        raise ValueError("speaker embedding expects non-empty mono audio")
    inputs = processor(
        wave.cpu().numpy(), sampling_rate=CANONICAL_SAMPLE_RATE, return_tensors="pt", padding=True
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        embeddings = model(**inputs).embeddings
    return torch.nn.functional.normalize(embeddings, dim=-1)


def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    cache = args.model_cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_CACHE"] = str(cache / "hub")
    from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

    clips = read_manifest(args.manifest, allowed_roots=args.allowed_root, require_reference=False)

    speechmos_source = args.speechmos.resolve()
    if not speechmos_source.is_dir():
        raise ValueError(f"pinned SpeechMOS checkout not found: {speechmos_source}")
    revision = subprocess.check_output(["git", "-C", str(speechmos_source), "rev-parse", "HEAD"], text=True).strip()
    if revision != SPEECHMOS_COMMIT:
        raise ValueError(f"SpeechMOS checkout revision {revision} does not match pinned {SPEECHMOS_COMMIT}")
    sys.path.insert(0, str(speechmos_source))
    from speechmos.utmos22.strong.model import UTMOS22Strong

    weights = args.utmos_weights.resolve()
    if not weights.exists():
        if not args.allow_downloads:
            raise FileNotFoundError(f"UTMOS checkpoint missing; pass --allow-downloads to fetch it: {weights}")
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(UTMOS_WEIGHT_URL, str(weights))
    utmos = UTMOS22Strong()
    utmos.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    utmos.to(args.device).eval()

    has_references = any(clip.reference_audio_path is not None for clip in clips)
    wavlm_processor = None
    wavlm = None
    if has_references:
        wavlm_processor = AutoFeatureExtractor.from_pretrained(
            WAVLM_MODEL, revision=WAVLM_REVISION, cache_dir=cache, local_files_only=not args.allow_downloads
        )
        wavlm = AutoModelForAudioXVector.from_pretrained(
            WAVLM_MODEL, revision=WAVLM_REVISION, cache_dir=cache, local_files_only=not args.allow_downloads
        ).to(args.device).eval()
    else:
        print("No speaker references supplied; speaker_similarity scores will be blank.", flush=True)
    whisper_processor, whisper = _load_whisper(
        WHISPER_MODEL, WHISPER_REVISION, cache, not args.allow_downloads, args.device
    )
    score_rows = []
    diagnostics = []
    for index, clip in enumerate(clips, start=1):
        audio = _load_wave(clip.audio_path, sf, np, torch, torchaudio)
        with torch.inference_mode():
            utmos_value = float(utmos(audio.unsqueeze(0).to(args.device), 16000).item())
        naturalness = min(1.0, max(0.0, (utmos_value - 1.0) / 4.0))
        hypothesis = _transcribe(audio, clip.language, whisper_processor, whisper, torch, args.device)
        cer = character_error_rate(clip.text, hypothesis)
        pronunciation_proxy = 1.0 - min(1.0, cer)
        if clip.reference_audio_path is None:
            speaker_similarity = ""
            diagnostics.append({
                "clip_id": clip.clip_id,
                "criterion": "speaker_similarity",
                "status": "unavailable",
                "detail": "reference_audio_path is blank; no speaker-similarity score was computed",
            })
        else:
            reference = _load_wave(clip.reference_audio_path, sf, np, torch, torchaudio)
            generated_embedding = _speaker_embedding(audio, wavlm_processor, wavlm, torch, args.device)
            reference_embedding = _speaker_embedding(reference, wavlm_processor, wavlm, torch, args.device)
            cosine = float(torch.nn.functional.cosine_similarity(generated_embedding, reference_embedding).item())
            speaker_similarity = min(1.0, max(0.0, (cosine + 1.0) / 2.0))
        predicted = heard_candidate(hypothesis, clip.target_word, clip.contrast) if clip.is_minimal_pair else ""
        for criterion, score in (
            ("naturalness", naturalness),
            ("pronunciation", pronunciation_proxy),
            ("speaker_similarity", speaker_similarity),
        ):
            if score != "" and not math.isfinite(score):
                raise ValueError(f"non-finite {criterion} score for {clip.clip_id}")
            score_rows.append({"clip_id": clip.clip_id, "criterion": criterion, "score": score, "predicted_word": predicted})
        print(f"scored {index}/{len(clips)} clips", flush=True)
    write_score_csv(args.output, clips, score_rows)
    diagnostic_path = args.output.with_name(f"{args.output.stem}_diagnostics.csv")
    write_score_diagnostics(diagnostic_path, diagnostics)
    if diagnostics:
        print(
            f"Completed with {len(diagnostics)} unavailable speaker_similarity scores; "
            f"details: {diagnostic_path}",
            flush=True,
        )
    return score_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--speechmos", required=True, type=Path)
    parser.add_argument("--utmos-weights", required=True, type=Path)
    parser.add_argument("--model-cache", required=True, type=Path, help="Folder holding the pinned Hugging Face model assets")
    parser.add_argument("--allowed-root", action="append", type=Path, help="Repeat for each approved input root")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--allow-downloads", action="store_true", help="Fetch pinned model assets into --model-cache")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
