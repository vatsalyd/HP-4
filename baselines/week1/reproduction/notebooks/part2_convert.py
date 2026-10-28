"""Nine frozen public Seed-VC conversions; inference only."""
import argparse
import json
import os
import shutil
import sys
import types
from pathlib import Path

from part2_common import (LANGUAGES, PINS, SEED_CODE, SEED_CONFIG, SEED_WEIGHTS,
                         snapshot, source_checkout, freeze_json)
from rime_dev import read_csv, sha256_file, write_csv, write_json


def conversion_jobs(root):
    root = Path(root).resolve()
    voices = read_csv(root / "enrollments.csv")
    if len(voices) != 3 or {v["enrollment_language"] for v in voices} != set(LANGUAGES):
        raise ValueError("Expected three prepared enrollment references, one per language")
    jobs = []
    for language in LANGUAGES:
        sources = read_csv(root / "tts" / language / "samples" / "public_parler" / "samples.csv")
        if len(sources) != 1:
            raise ValueError("Expected one prepared public TTS source per target language")
        source = sources[0]
        source_path = root / "tts" / language / source["audio_path"]
        if sha256_file(source_path) != source["audio_sha256"]:
            raise ValueError("Public TTS source changed")
        for voice in voices:
            enrollment = root / voice["audio_path"]
            if sha256_file(enrollment) != voice["audio_sha256"] or not 0 < float(voice["duration_seconds"]) <= 25:
                raise ValueError("Changed/invalid enrollment; pinned Seed-VC uses at most its first 25 seconds")
            jobs.append(dict(language=language, voice=voice, source=source,
                source_path=str(source_path), enrollment=str(enrollment),
                sentence_id=f"{voice['voice_id']}_{language}"))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="artifacts/part2_week1")
    args = p.parse_args()
    root = Path(args.root).resolve()
    jobs = conversion_jobs(root)
    freeze_json(root / "vc_protocol.json", dict(models=PINS, code=SEED_CODE,
        wrapper_sha256=sha256_file(__file__), diffusion_steps=25, length_adjust=1.0,
        inference_cfg_rate=.7, f0_condition=False, fp16=True, base_seed=42))
    source = source_checkout()
    seed = snapshot("seed", [SEED_WEIGHTS, SEED_CONFIG])
    camp = snapshot("campplus", ["campplus_cn_common.bin"])
    whisper = snapshot("content_encoder", ["*.json", "*.txt", "*.safetensors"])
    vocoder = snapshot("vocoder", ["config.json", "bigvgan_generator.pt"])
    import yaml
    import torch
    import soundfile as sf
    import numpy as np
    from transformers import set_seed
    if not torch.cuda.is_available():
        raise RuntimeError("Use the Seed-VC CUDA environment on the SSH server")
    config = yaml.safe_load((seed / SEED_CONFIG).read_text())
    config["model_params"]["speech_tokenizer"]["name"] = str(whisper)
    config["model_params"]["vocoder"]["name"] = str(vocoder)
    runtime_config = root / "seed_runtime_config.yml"
    runtime_config.write_text(yaml.safe_dump(config), encoding="utf-8")
    sys.path.insert(0, str(source))
    os.chdir(source)
    import inference
    def fixed_aux(repo, model_filename="pytorch_model.bin", config_filename=None):
        if (repo, model_filename, config_filename) != ("funasr/campplus", "campplus_cn_common.bin", None):
            raise ValueError("Unexpected auxiliary download; add an explicit pin before running")
        return str(camp / model_filename)
    inference.load_custom_model_from_hf = fixed_aux
    base = dict(checkpoint=str(seed / SEED_WEIGHTS), config=str(runtime_config),
        f0_condition=False, auto_f0_adjust=False, semi_tone_shift=0,
        diffusion_steps=25, length_adjust=1.0, inference_cfg_rate=.7, fp16=True)
    # Load once before setting per-item seeds; avoid initialization changing retry RNG.
    models = inference.load_models(types.SimpleNamespace(**base))
    inference.load_models = lambda unused: models
    records = []
    for index, job in enumerate(jobs):
        name = job["sentence_id"]
        target = root / "converted" / (name + ".wav")
        receipt = target.with_suffix(".json")
        if target.exists() and receipt.exists():
            row = json.loads(receipt.read_text())
            if (sha256_file(target) != row["audio_sha256"]
                or row.get("source_audio_sha256") != job["source"]["audio_sha256"]
                or row.get("enrollment_sha256") != job["voice"]["audio_sha256"]
                or row.get("reference_text") != job["source"]["reference_text"]):
                raise ValueError("Existing conversion or its inputs changed")
        else:
            folder = root / "seed_outputs" / name
            if folder.exists() and any(folder.iterdir()):
                raise ValueError("Partial conversion output exists; inspect before retrying")
            set_seed(42+index)
            inference.main(types.SimpleNamespace(**base, source=job["source_path"],
                target=job["enrollment"], output=str(folder)))
            files = list(folder.glob("*.wav"))
            if len(files) != 1:
                raise ValueError("Expected exactly one converted waveform")
            wave, sr = sf.read(files[0], dtype="float32", always_2d=True)
            if len(wave) == 0 or not np.isfinite(wave).all():
                raise ValueError("Invalid conversion waveform; do not fabricate a score")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(files[0], target)
            row = dict(sentence_id=name, reference_text=job["source"]["reference_text"],
                audio_path=target.relative_to(root).as_posix(), audio_sha256=sha256_file(target),
                language=job["language"], voice_id=job["voice"]["voice_id"],
                source_audio_sha256=job["source"]["audio_sha256"],
                enrollment_path=job["voice"]["audio_path"], enrollment_sha256=job["voice"]["audio_sha256"],
                enrollment_language=job["voice"]["enrollment_language"], duration_seconds=len(wave)/sr,
                length_cap_detected=job["source"].get("length_cap_detected", False), diagnostic_only=False)
            write_json(receipt, row)
        records.append(row)
        print("Converted:", name, flush=True)
    for language in LANGUAGES:
        rows = [r for r in records if r["language"] == language]
        write_csv(root / f"samples_{language}.csv", rows, list(rows[0]))
    write_csv(root / "samples_all.csv", records, list(records[0]))
    print("Nine baseline outputs ready. No fine-tuning was run.")


if __name__ == "__main__":
    main()
