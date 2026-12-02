#!/usr/bin/env python3
"""Part 2 scored baseline: public Indic Parler-TTS (unadapted) renders each sentence, then Seed-VC v1 converts it to the
enrolled voice. Same pins and settings as the approved Week-1 baseline (baselines/week1/reproduction/notebooks/
part2_common.py, part2_tts_sources.py, part2_convert.py; read-only there), applied to the end-term inputs.

  stage tts      python -B scripts/inference/part2_baseline_generate.py tts --inputs <inputs.csv> --out <dir> \
                     --model <indic-parler snapshot> --description-tokenizer <flan-t5-large snapshot> --seed 42
  stage convert  python -B scripts/inference/part2_baseline_generate.py convert --inputs <inputs.csv> --enr-root <dir> \
                     --out <dir> --seedvc-code <seed-vc checkout @51383efd> --seedvc-weights <Plachta/Seed-VC snapshot> \
                     --whisper <whisper-small snapshot> --vocoder <bigvgan snapshot> --campplus <campplus snapshot> --seed 42

Inputs CSV: item_id, enrollment_path, target_language, text (the Part 2 system's format). tts writes <out>/tts/<item>.wav
(Parler env); convert writes <out>/<item>.wav (Seed-VC env). Both resumable, with receipts.csv. Seed-VC reads at most the
first 25 s of the reference (its own limit). Run each stage in its own environment, as in Week 1.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import types
from pathlib import Path

PINS = {
    "tts": ("ai4bharat/indic-parler-tts-pretrained", "faa38664b5cd23884dfa2a80ecd36a8c10f606e1"),
    "description_tokenizer": ("google/flan-t5-large", "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a"),
    "seed": ("Plachta/Seed-VC", "257283f9f41585055e8f858fba4fd044e5caed6e"),
    "campplus": ("funasr/campplus", "e4b6ede7ce16997aff4ae69fbca1f0175e2afede"),
    "content_encoder": ("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d"),
    "vocoder": ("nvidia/bigvgan_v2_22khz_80band_256x", "633ff708ed5b74903e86ff1298cf4a98e921c513"),
}
SEED_CODE = "51383efd921027683c89e5348211d93ff12ac2a8"
SEED_WEIGHTS = "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth"
SEED_CONFIG = "config_dit_mel_seed_uvit_whisper_small_wavenet.yml"
DESCRIPTION = ("A female speaker delivers a slightly expressive and animated speech with a moderate speed and pitch. "
               "The recording is very high quality, with the speaker's voice sounding clear and very close up.")
VC = dict(f0_condition=False, auto_f0_adjust=False, semi_tone_shift=0, diffusion_steps=25, length_adjust=1.0,
          inference_cfg_rate=0.7, fp16=True)
MAX_NEW_TOKENS = 2048


def item_seed(seed: int, item_id: str) -> int:
    """Week-1 policy: (base seed + first 32 SHA-256 bits of the id) mod 2^32."""
    return (seed + int(hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:8], 16)) % (2**32)


def stem(item_id: str) -> str:
    return item_id.replace("/", "__")


def read_inputs(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"item_id", "enrollment_path", "target_language", "text"}
    if not rows or need - set(rows[0]):
        sys.exit(f"STOP: {path} needs columns {sorted(need)}")
    if len({r["item_id"] for r in rows}) != len(rows):
        sys.exit("STOP: duplicate item_id in inputs")
    return rows


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def done_ids(rec: Path) -> set[str]:
    if not rec.exists():
        return set()
    with open(rec, encoding="utf-8", newline="") as f:
        return {r["item_id"] for r in csv.DictReader(f) if r["status"] == "ok"}


def append(rec: Path, row: dict) -> None:
    new = not rec.exists()
    with open(rec, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["item_id", "status", "seed", "audio_sha256", "detail"])
        if new:
            w.writeheader()
        w.writerow(row)


def check_seedvc(code: Path) -> None:
    import subprocess
    head = subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(code), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if head != SEED_CODE or dirty:
        sys.exit(f"STOP: Seed-VC checkout must be clean at {SEED_CODE}, found {head}{' (dirty)' if dirty else ''}")


def stage_tts(a, rows) -> None:
    import soundfile as sf
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer, set_seed

    out, rec = a.out / "tts", a.out / "tts" / "receipts.csv"
    out.mkdir(parents=True, exist_ok=True)
    have = done_ids(rec)
    model = ParlerTTSForConditionalGeneration.from_pretrained(a.model, attn_implementation="sdpa").to("cuda").eval()
    prompt_tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    desc_tok = AutoTokenizer.from_pretrained(a.description_tokenizer)
    description = desc_tok(DESCRIPTION, return_tensors="pt").to("cuda")
    gen = model.generation_config
    gen.update(do_sample=bool(gen.do_sample), num_beams=1, num_return_sequences=1, max_new_tokens=MAX_NEW_TOKENS)
    for r in rows:
        if r["item_id"] in have:
            continue
        s = item_seed(a.seed, r["item_id"])
        set_seed(s)
        try:
            prompt = prompt_tok(r["text"], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                y = model.generate(input_ids=description.input_ids, attention_mask=description.attention_mask,
                                   prompt_input_ids=prompt.input_ids, prompt_attention_mask=prompt.attention_mask,
                                   generation_config=gen)
            y = y.detach().float().cpu().numpy().squeeze()
            p = out / f"{stem(r['item_id'])}.wav"
            sf.write(p, y, model.config.sampling_rate)
            append(rec, dict(item_id=r["item_id"], status="ok", seed=s, audio_sha256=sha256_file(p), detail=""))
        except Exception as e:  # recorded, never hidden
            append(rec, dict(item_id=r["item_id"], status="failed", seed=s, audio_sha256="", detail=str(e)[:300]))
        print(r["item_id"], "tts", flush=True)


def stage_convert(a, rows) -> None:
    import shutil
    import yaml
    from transformers import set_seed

    check_seedvc(a.seedvc_code)
    rec = a.out / "receipts.csv"
    have = done_ids(rec)
    config = yaml.safe_load((a.seedvc_weights / SEED_CONFIG).read_text())
    config["model_params"]["speech_tokenizer"]["name"] = str(a.whisper)
    config["model_params"]["vocoder"]["name"] = str(a.vocoder)
    runtime = a.out / "seed_runtime_config.yml"
    a.out.mkdir(parents=True, exist_ok=True)
    runtime.write_text(yaml.safe_dump(config), encoding="utf-8")
    sys.path.insert(0, str(a.seedvc_code))
    cwd = os.getcwd()
    os.chdir(a.seedvc_code)
    import inference

    def fixed_aux(repo, model_filename="pytorch_model.bin", config_filename=None):
        if (repo, model_filename, config_filename) != ("funasr/campplus", "campplus_cn_common.bin", None):
            raise ValueError("unexpected auxiliary download; pin it first")
        return str(a.campplus / model_filename)

    inference.load_custom_model_from_hf = fixed_aux
    base = dict(checkpoint=str(a.seedvc_weights / SEED_WEIGHTS), config=str(runtime), **VC)
    models = inference.load_models(types.SimpleNamespace(**base))
    inference.load_models = lambda unused: models
    try:
        for r in rows:
            if r["item_id"] in have:
                continue
            src = a.out / "tts" / f"{stem(r['item_id'])}.wav"
            s = item_seed(a.seed, r["item_id"])
            folder = a.out / "seed_outputs" / stem(r["item_id"])
            try:
                if not src.is_file():
                    raise FileNotFoundError(f"no TTS source {src}")
                if folder.exists():
                    shutil.rmtree(folder)
                set_seed(s)
                inference.main(types.SimpleNamespace(**base, source=str(src), target=str(a.enr_root / r["enrollment_path"]),
                                                     output=str(folder)))
                files = list(folder.glob("*.wav"))
                if len(files) != 1:
                    raise ValueError("expected exactly one converted waveform")
                dst = a.out / f"{stem(r['item_id'])}.wav"
                shutil.copyfile(files[0], dst)
                append(rec, dict(item_id=r["item_id"], status="ok", seed=s, audio_sha256=sha256_file(dst), detail=""))
            except Exception as e:  # recorded, never hidden
                append(rec, dict(item_id=r["item_id"], status="failed", seed=s, audio_sha256="", detail=str(e)[:300]))
            print(r["item_id"], "convert", flush=True)
    finally:
        os.chdir(cwd)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("tts", "convert"))
    ap.add_argument("--inputs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--enr-root", type=Path)
    ap.add_argument("--model")
    ap.add_argument("--description-tokenizer")
    for k in ("seedvc-code", "seedvc-weights", "whisper", "vocoder", "campplus"):
        ap.add_argument(f"--{k}", type=Path)
    a = ap.parse_args(argv)
    rows = read_inputs(a.inputs)
    need = (("model", "description_tokenizer") if a.stage == "tts"
            else ("enr_root", "seedvc_code", "seedvc_weights", "whisper", "vocoder", "campplus"))
    missing = [k for k in need if getattr(a, k) is None]
    if missing:
        sys.exit(f"STOP: stage {a.stage} needs --{', --'.join(m.replace('_', '-') for m in missing)}")
    (stage_tts if a.stage == "tts" else stage_convert)(a, rows)
    rec = a.out / ("tts/receipts.csv" if a.stage == "tts" else "receipts.csv")
    with open(rec, encoding="utf-8", newline="") as f:
        last = {x["item_id"]: x["status"] for x in csv.DictReader(f)}
    failed = [r["item_id"] for r in rows if last.get(r["item_id"]) != "ok"]
    if failed:
        sys.exit(f"STOP: {len(failed)} items failed in {a.stage}, first {failed[0]}; rerun to retry")
    print("PART2_BASELINE_DONE", a.stage)


if __name__ == "__main__":
    main()
