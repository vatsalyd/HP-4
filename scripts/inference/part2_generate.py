#!/usr/bin/env python3
"""Part 2 system: one output WAV per input, settings routed by target language (configs/part2_voice/final_system.json).

Input CSV columns: item_id, enrollment_path (relative to --enr-root), target_language (hi | ta | en | mai), text.
For every distinct enrollment, the voice prompt is its leading SraVaani pieces up to the language's prompt_max_s, with
the SraVaani transcript of those pieces and a final sentence mark (made once per enrollment and prompt length). Each
item is generated with OmniVoice (arm C weights) using its language's arm, seeded from --seed and its item_id.

  python -B scripts/inference/part2_generate.py --inputs <inputs.csv> --enr-root <dir> \
      --model <2_omnivoice_lora_merged> --seed {OFFICIAL_SEED} --out <outputs/part2>

Writes <out>/<item_id with "/" as "__">.wav and <out>/receipts.csv (item, language, seed, settings, sha256, timings).
Resumable: an item whose WAV and receipt exist is skipped. Run in the omnivoice env on one GPU.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/part2_voice/final_system.json"
COLS = ["item_id", "target_language", "enrollment_path", "text", "seed", "arm", "prompt_max_s", "prompt_seconds",
        "prompt_text", "status", "audio_sha256", "duration_seconds", "gen_seconds", "error"]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/inference/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PROBE = _load("omnivoice_anchor_probe")
TRANS = _load("enrollment_transcripts")


def item_seed(seed: int, item_id: str) -> int:
    return int(hashlib.sha256(f"{seed}|{item_id}".encode()).hexdigest(), 16) % 2**31


def read_inputs(path: Path, languages: set[str]) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"item_id", "enrollment_path", "target_language", "text"}
    if not rows or need - set(rows[0]):
        sys.exit(f"STOP: {path} needs columns {sorted(need)}")
    ids = [r["item_id"] for r in rows]
    if len(set(ids)) != len(ids):
        sys.exit("STOP: duplicate item_id in inputs")
    bad = sorted({r["target_language"] for r in rows} - languages)
    if bad:
        sys.exit(f"STOP: no settings for target language(s) {bad}")
    if any(not r["text"].strip() for r in rows):
        sys.exit("STOP: empty text in inputs")
    return rows


def make_prompt(asr, wav: Path, max_s: float, piece_s: float, tmp: Path, key: str):
    """(prompt wav path, prompt text, prompt seconds) from the leading pieces of one enrollment."""
    import soundfile as sf

    x, sr = sf.read(wav, dtype="float32")
    x = x.mean(axis=1) if x.ndim > 1 else x
    bounds = [0, *TRANS.cut_points(x, sr, piece_s), len(x)]
    k = TRANS.prompt_pieces(bounds, sr, max_s)
    paths = []
    for j in range(k):
        p = tmp / f"{key}_{j:02d}.wav"
        sf.write(p, x[bounds[j]:bounds[j + 1]], sr)
        paths.append(str(p))
    texts = [h.text.strip() for h in asr.transcribe(paths, batch_size=4, return_hypotheses=True)]
    text = TRANS.end_sentence(" ".join(t for t in texts if t))
    if not text:
        raise ValueError(f"empty prompt transcript for {wav}")
    out = tmp / f"{key}_prompt.wav"
    sf.write(out, x[:bounds[k]], sr)
    return out, text, bounds[k] / sr


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True, type=Path)
    ap.add_argument("--enr-root", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--config", type=Path, default=CONFIG)
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    langs = cfg["languages"]
    for lang, s in langs.items():
        PROBE.check_arms([s["arm"]], False, cfg["native_tempo"], (lang,))
    rows = read_inputs(a.inputs, set(langs))
    missing = sorted({r["enrollment_path"] for r in rows if not (a.enr_root / r["enrollment_path"]).is_file()})
    if missing:
        sys.exit(f"STOP: {len(missing)} enrollment files missing, first {missing[0]}")
    a.out.mkdir(parents=True, exist_ok=True)
    rec_path = a.out / "receipts.csv"
    done = set()
    if rec_path.exists():
        with open(rec_path, encoding="utf-8", newline="") as f:
            done = {r["item_id"] for r in csv.DictReader(f) if r["status"] == "ok"}
    todo = [r for r in rows if r["item_id"] not in done]
    print(f"{len(rows)} items, {len(todo)} to generate", flush=True)
    if not todo:
        print("PART2_GENERATE_DONE (nothing to do)")
        return

    import numpy as np
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice
    from transformers import AutoModel

    asr = AutoModel.from_pretrained(TRANS.SRAVAANI[0], revision=TRANS.SRAVAANI[1], trust_remote_code=True).to("cuda").eval()
    prompts = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for n, key in enumerate(sorted({(r["enrollment_path"], langs[r["target_language"]]["prompt_max_s"]) for r in todo})):
            prompts[key] = make_prompt(asr, a.enr_root / key[0], key[1], cfg["max_piece_s"], tmp, f"p{n:04d}")
        del asr
        torch.cuda.empty_cache()
        model = OmniVoice.from_pretrained(a.model, device_map="cuda:0", dtype=torch.float16)
        clone = {k: model.create_voice_clone_prompt(ref_audio=str(v[0]), ref_text=v[1]) for k, v in prompts.items()}
        sr = model.sampling_rate
        new_file = not rec_path.exists()
        with open(rec_path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, COLS)
            if new_file:
                w.writeheader()
            for r in todo:
                lang = r["target_language"]
                s = langs[lang]
                key = (r["enrollment_path"], s["prompt_max_s"])
                seed = item_seed(a.seed, r["item_id"])
                row = dict(item_id=r["item_id"], target_language=lang, enrollment_path=r["enrollment_path"],
                           text=r["text"], seed=seed, arm=json.dumps(s["arm"], sort_keys=True),
                           prompt_max_s=s["prompt_max_s"], prompt_seconds=f"{prompts[key][2]:.2f}",
                           prompt_text=prompts[key][1])
                wav = a.out / (r["item_id"].replace("/", "__") + ".wav")
                t0 = time.perf_counter()
                try:
                    PROBE.set_seed(seed)
                    tt = (PROBE.native_tokens(r["text"], lang, cfg["native_tempo"], s["arm"].get("floor"))
                          if s["arm"]["duration_from"] == "native" else None)
                    y, _ = PROBE.generate_arm(model, r["text"], lang, s["arm"], clone[key], target_tokens=tt)
                    y = np.asarray(y, dtype="float32").squeeze()
                    if not (y.ndim == 1 and y.size > 0 and np.isfinite(y).all()):
                        raise ValueError("invalid audio")
                    part = wav.with_suffix(".partial.wav")
                    sf.write(part, y, sr, subtype="PCM_16")
                    os.replace(part, wav)
                    row.update(status="ok", audio_sha256=PROBE.sha256_file(wav), duration_seconds=f"{y.size / sr:.3f}")
                except Exception as e:  # recorded, never hidden; the run reports failures at the end
                    row.update(status="failed", error=f"{type(e).__name__}: {e}"[:300])
                row["gen_seconds"] = f"{time.perf_counter() - t0:.3f}"
                w.writerow(row)
                f.flush()
                print(f"{r['item_id']} {lang} {row['status']} {row['gen_seconds']}s", flush=True)
    with open(rec_path, encoding="utf-8", newline="") as f:
        last = {x["item_id"]: x["status"] for x in csv.DictReader(f)}  # the latest attempt of each item counts
    failed = [i for i in (r["item_id"] for r in rows) if last.get(i) != "ok"]
    if failed:
        sys.exit(f"STOP: {len(failed)} items failed, first {failed[0]}; rerun to retry them")
    print("PART2_GENERATE_DONE", a.out)


if __name__ == "__main__":
    main()
