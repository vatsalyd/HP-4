#!/usr/bin/env python3
"""Generate the anchor-schedule probe arms with OmniVoice (one process per GPU; run in the omnivoice env).

Same per-item procedure as the 17 Nov devtest worker (omnivoice_ft/devtest_v2/gen_worker.py): the item's seed is
set (python, numpy, torch, cuda) before every generation, one voice prompt per speaker (enrollment clip + its stored
Whisper transcript), OmniVoice defaults, batch 1, fp16, PCM_16 WAV. Every arm goes through
rime.part2_voice.anchor_schedule.generate_scheduled; the "raw" arm must reproduce the devtest A audio byte for byte.
An arm with an "instruct" string (e.g. "american accent") instead calls OmniVoice.generate(..., instruct=...) with
the enrolled prompt; such arms must keep switch_step 0 and duration_from "enroll". An arm with "keep_layers": k
runs two passes (pass 1 without a voice prompt, pass 2 cloning on top of pass 1's layers 0..k-1; see
anchor_schedule). An arm with "duration_from": "native" gets its length from the config's "native_tempo" (native
rate per target language and measured speech seconds per token); with "clamp": [lo, hi] that length stays within
lo..hi x the enrolled-prompt length. An arm with "reclone_from": "<earlier arm>" is method 2 of the two-pass test:
pass 1 = that arm's clip (normal cloning), pass 2 = clone the same sentence again with pass 1's clip + the sentence
as the voice prompt. --anchors is needed only when an arm uses an anchor.

  python -B scripts/inference/omnivoice_anchor_probe.py --config configs/part2_voice/anchor_probe.json \
      --dt-dir <devtest_v2> --enr-dir <part2_dev_open_v1> --anchors <anchors.csv> --model <OmniVoice dir> \
      --out <probe dir> --rank 0 --world 2
  ... --self-check 3     compare generate_scheduled(raw) with model.generate() on 3 items, then exit
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.common import tempo  # noqa: E402
from rime.part2_voice.anchor_schedule import generate_scheduled, native_target_tokens, validate  # noqa: E402


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_items(dt_dir: Path, langs: list[str], n_expected: int) -> list[dict]:
    with open(dt_dir / "devtest_manifest.csv", encoding="utf-8", newline="") as f:
        items = [r for r in csv.DictReader(f) if r["target_language"] in langs]
    if len(items) != n_expected:
        sys.exit(f"STOP: expected {n_expected} items in {langs}, found {len(items)}")
    return items


def load_anchors(path: Path) -> dict[tuple[str, str], str]:
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["speaker_id"], r["target_language"]): r["anchor_speaker_id"] for r in csv.DictReader(f)}


def reclone_prompt(model, src_dir: Path, stem: str, text: str):
    """Method 2, pass 2 prompt: pass 1's output clip (the source arm, normal cloning with the enrollment) with the
    same sentence as its transcript. A failed or missing pass 1 is an error, never a silent enrollment fallback."""
    rec, wav = src_dir / f"{stem}.json", src_dir / f"{stem}.wav"
    if not rec.exists() or not wav.exists():
        raise FileNotFoundError(f"pass 1 output missing: {wav}")
    src = json.loads(rec.read_text(encoding="utf-8"))
    if src.get("status") != "ok":
        raise ValueError(f"pass 1 failed for {stem}: {src.get('error', '?')}")
    if sha256_file(wav) != src.get("audio_sha256"):
        raise ValueError(f"pass 1 audio does not match its receipt: {wav}")
    prompt = model.create_voice_clone_prompt(ref_audio=str(wav), ref_text=text)
    return prompt, dict(pass1_arm=src_dir.name, pass1_audio_sha256=src["audio_sha256"])


BREAKS = ",;:।?!"


def phone_units(word: str) -> int:
    """Rough phone count of one word: consonants + vowel nuclei for Indic script (त्र = t, r, a -> 3), letters for
    Latin. Used to scale the per-word floor with word length."""
    if tempo._LATIN_WORD.search(word):
        return sum(c.isalpha() for c in word)
    cons = sum(1 for c in word if (o := tempo._offset(c)) is not None and tempo._is_consonant(o))
    return cons + tempo.syllables(word)


def native_tokens(text: str, language: str, native_tempo: dict, floor: dict | None = None) -> int:
    """Native-rate length; with a floor, never shorter than every word getting its minimum time plus pause_s per
    inner break mark. Minimum per word: min_word_s (flat), or min_phone_s x phone_units(word) (proportional to word
    length: a flat 0.25 s made a lone short word such as 'त्र' sound slow, PS-lead review 30 Nov); never less than the
    word's native-rate time. Short isolated words were dropped when a whole sentence was shortened (29 Nov)."""
    rate, spt = native_tempo["rate"][language], native_tempo["speech_seconds_per_token"][language]
    n = native_target_tokens(tempo.syllables(text), rate, spt)
    if not floor:
        return n
    words = [w for w in tempo._strip_punctuation(text).split() if w]
    breaks = sum(text.rstrip(BREAKS + " '\"").count(b) for b in BREAKS)
    if "min_phone_s" in floor:
        least = lambda w: floor["min_phone_s"] * phone_units(w)  # noqa: E731
    else:
        least = lambda w: floor["min_word_s"]  # noqa: E731
    sec = sum(max(least(w), tempo.syllables(w) / rate) for w in words) + floor["pause_s"] * breaks
    return max(n, round(sec / spt))


def check_arms(arms: list[dict], have_anchors: bool, native_tempo: dict | None = None,
               languages: tuple = ()) -> None:
    """Stop before loading the model if an arm cannot run as configured."""
    names = [a["name"] for a in arms]
    for i, arm in enumerate(arms):
        if not isinstance(arm.get("seed_offset", 0), int) or arm.get("seed_offset", 0) < 0:
            sys.exit(f"STOP: arm {arm['name']}: seed_offset must be a non-negative integer")
        if "reclone_from" in arm:
            if arm["reclone_from"] not in names[:i]:
                sys.exit(f"STOP: arm {arm['name']}: reclone_from must name an EARLIER arm (pass 1 is read from disk)")
            if (arm["switch_step"], arm["duration_from"], arm.get("keep_layers", 0)) != (0, "enroll", 0) \
                    or {"instruct", "clamp", "stretch"} & set(arm):
                sys.exit(f"STOP: arm {arm['name']}: reclone arms are plain cloning with the pass-1 prompt")
        if "stretch" in arm:
            sys.exit(f"STOP: arm {arm['name']} is made by scripts/inference/stretch_arm.py, not generated here")
        if "clamp" in arm:
            c = arm["clamp"]
            if arm["duration_from"] != "native" or not (isinstance(c, list) and len(c) == 2 and 0 < c[0] <= 1 <= c[1]):
                sys.exit(f"STOP: arm {arm['name']}: clamp needs duration_from 'native' and [lo, hi], 0 < lo <= 1 <= hi")
        if arm["duration_from"] == "native":
            if (arm["switch_step"], arm.get("keep_layers", 0), arm.get("instruct")) != (0, 0, None):
                sys.exit(f"STOP: arm {arm['name']}: native-tempo arms are plain cloning (no switch/two-pass/instruct)")
            for lang in languages:
                if not native_tempo or lang not in native_tempo["rate"] \
                        or lang not in native_tempo["speech_seconds_per_token"]:
                    sys.exit(f"STOP: arm {arm['name']}: config native_tempo has no values for {lang}")
        if arm.get("instruct") is not None and (arm["switch_step"], arm["duration_from"]) != (0, "enroll"):
            sys.exit(f"STOP: arm {arm['name']}: instruct arms need switch_step 0 and duration_from 'enroll'")
        if (arm["switch_step"] > 0 or arm["duration_from"] == "anchor") and not have_anchors:
            sys.exit(f"STOP: arm {arm['name']} needs --anchors")
        try:
            validate(arm["switch_step"], 32, arm["duration_from"], True, arm.get("keep_layers", 0))
        except ValueError as e:
            sys.exit(f"STOP: arm {arm['name']}: {e}")
        fl = arm.get("floor")
        if fl is not None and (arm["duration_from"] != "native" or not isinstance(fl, dict)
                               or set(fl) not in ({"min_word_s", "pause_s"}, {"min_phone_s", "pause_s"})
                               or not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in fl.values())):
            sys.exit(f"STOP: arm {arm['name']}: floor needs duration_from 'native', pause_s and one of min_word_s / min_phone_s, all in [0, 1]")
        if "accent_instruct" in arm and (arm.get("instruct") is not None or not isinstance(arm["accent_instruct"], str)
                                         or not arm["accent_instruct"].strip() or arm["switch_step"] or arm.get("keep_layers")):
            sys.exit(f"STOP: arm {arm['name']}: accent_instruct needs a non-empty string, no instruct, no switch/two-pass")
        if "tail_s" in arm and (arm.get("instruct") is not None or not isinstance(arm["tail_s"], (int, float))
                                or not 0 <= arm["tail_s"] <= 1):
            sys.exit(f"STOP: arm {arm['name']}: tail_s needs a number of seconds in [0, 1] and no instruct")
        if "pad_duration" in arm and (arm.get("instruct") is not None or not isinstance(arm["pad_duration"], (int, float))
                                      or not 0 <= arm["pad_duration"] <= 1):
            sys.exit(f"STOP: arm {arm['name']}: pad_duration needs a number of seconds in [0, 1] and no instruct")
        if arm.get("instruct") is not None and arm.get("keep_layers"):
            sys.exit(f"STOP: arm {arm['name']}: instruct and two-pass cannot be combined")


def generate_arm(model, text: str, language: str, arm: dict, enroll_prompt, anchor_prompt=None,
                 target_tokens: int | None = None):
    """One item for one arm. Returns (audio, diagnostics dict)."""
    if arm.get("instruct") is None:
        extra = {}
        if "pad_duration" in arm:   # silence OmniVoice adds after its 0.1 s fade (default 0.1 s per side)
            from omnivoice.models.omnivoice import OmniVoiceGenerationConfig
            extra["gen_config"] = OmniVoiceGenerationConfig(pad_duration=float(arm["pad_duration"]))
        return generate_scheduled(model, text, language, enroll_prompt, anchor_prompt,
                                  switch_step=arm["switch_step"], duration_from=arm["duration_from"],
                                  keep_layers=arm.get("keep_layers", 0), target_tokens=target_tokens,
                                  target_clamp=tuple(arm["clamp"]) if "clamp" in arm else None,
                                  tail_s=float(arm.get("tail_s", 0.0)), instruct=arm.get("accent_instruct"), **extra)
    y = model.generate(text=text, language=language, voice_clone_prompt=enroll_prompt, instruct=arm["instruct"])[0]
    return y, dict(instruct=arm["instruct"])


def prompt_wav(dt_dir: Path, enr_dir: Path, ref: dict) -> Path:
    """Voice prompt audio: the short prompt piece if the refs file names one (relative to the refs folder), else
    the full enrollment clip."""
    return dt_dir / ref["prompt_path"] if ref.get("prompt_path") else enr_dir / ref["enrollment_path"]


def set_seed(seed: int) -> None:
    import numpy as np
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--dt-dir", required=True, type=Path)
    ap.add_argument("--enr-dir", required=True, type=Path)
    ap.add_argument("--anchors", type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--self-check", type=int, default=0)
    a = ap.parse_args(argv)
    cfg_bytes = a.config.read_bytes()
    cfg = json.loads(cfg_bytes)
    check_arms(cfg["arms"], a.anchors is not None, cfg.get("native_tempo"), tuple(cfg["items"]["languages"]))

    import numpy as np
    import soundfile as sf
    import torch
    from omnivoice.models.omnivoice import OmniVoice

    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    items = load_items(a.dt_dir, cfg["items"]["languages"], cfg["items"]["n_expected"])[a.rank::a.world]
    refs = json.loads((a.dt_dir / "enrollment_ref_text.json").read_text(encoding="utf-8"))
    anchors = load_anchors(a.anchors) if a.anchors else {}

    model = OmniVoice.from_pretrained(a.model, device_map="cuda:0", dtype=torch.float16)
    # prompt_path (enrollment_transcripts.py --prompt-max-s): a short leading piece of the enrollment with its own
    # transcript; OmniVoice continues >20 s references into the output (test-set listening, 30 Nov)
    prompts = {sid: model.create_voice_clone_prompt(ref_audio=str(prompt_wav(a.dt_dir, a.enr_dir, r)),
                                                    ref_text=r["ref_text"]) for sid, r in refs.items()}
    sr = model.sampling_rate

    if a.self_check:
        bad = 0
        for it in items[:a.self_check]:
            seed = int(it["seed"])
            set_seed(seed)
            y1 = np.asarray(model.generate(text=it["text"], language=it["target_language"],
                                           voice_clone_prompt=prompts[it["speaker_id"]])[0], dtype="float32").squeeze()
            set_seed(seed)
            y2, _ = generate_scheduled(model, it["text"], it["target_language"], prompts[it["speaker_id"]])
            y2 = np.asarray(y2, dtype="float32").squeeze()
            same = y1.shape == y2.shape and np.array_equal(y1, y2)
            bad += not same
            print(f"self-check {it['item_id']}: {'IDENTICAL' if same else 'DIFFERENT'} ({y1.size} vs {y2.size} samples)")
        if bad:
            sys.exit(f"STOP: {bad} self-check item(s) differ from OmniVoice.generate()")
        print("SELF_CHECK_OK")
        return

    t_start, done = time.time(), 0
    for it in items:
        anchor_id = anchors.get((it["speaker_id"], it["target_language"]))
        for arm in cfg["arms"]:
            name = arm["name"]
            out_dir = a.out / name
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = it["item_id"].replace("/", "__")
            wav, rec = out_dir / f"{stem}.wav", out_dir / f"{stem}.json"
            if rec.exists():
                old = json.loads(rec.read_text(encoding="utf-8"))
                if old.get("config_sha256") != cfg_sha:
                    sys.exit(f"STOP: {rec} was made with another config; use a new --out")
                continue
            needs_anchor = arm["switch_step"] > 0 or arm["duration_from"] == "anchor"
            if needs_anchor and anchor_id is None:
                sys.exit(f"STOP: no anchor for {it['speaker_id']} -> {it['target_language']}")
            seed = int(it["seed"]) + int(arm.get("seed_offset", 0))  # best-of-N: one arm per extra seed
            row = dict(arm=name, item_id=it["item_id"], speaker_id=it["speaker_id"],
                       enrollment_language=it["enrollment_language"], target_language=it["target_language"],
                       sentence_id=it["sentence_id"], text=it["text"], seed=seed, model=a.model,
                       anchor_speaker_id=anchor_id if needs_anchor else "", config_sha256=cfg_sha)
            t0 = time.perf_counter()
            try:
                prompt, extra = prompts[it["speaker_id"]], {}
                if "reclone_from" in arm:
                    prompt, extra = reclone_prompt(model, out_dir.parent / arm["reclone_from"], stem, it["text"])
                set_seed(seed)
                tt = (native_tokens(it["text"], it["target_language"], cfg["native_tempo"], arm.get("floor"))
                      if arm["duration_from"] == "native" else None)
                y, diag = generate_arm(model, it["text"], it["target_language"], arm, prompt,
                                       prompts[anchor_id] if needs_anchor else None, target_tokens=tt)
                diag.update(extra)
                y = np.asarray(y, dtype="float32").squeeze()
                if not (y.ndim == 1 and y.size > 0 and np.isfinite(y).all()):
                    raise ValueError("invalid audio")
                tmp = wav.with_suffix(".partial.wav")
                sf.write(tmp, y, sr, subtype="PCM_16")
                os.replace(tmp, wav)
                row.update(status="ok", audio_sha256=sha256_file(wav), sample_rate=sr,
                           duration_seconds=round(y.size / sr, 3), **diag)
            except Exception as e:  # recorded, never hidden
                row.update(status="failed", error=f"{type(e).__name__}: {e}"[:400], trace=traceback.format_exc()[-800:])
            row["gen_seconds"] = round(time.perf_counter() - t0, 3)
            rec.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
            done += 1
            print(f"[rank {a.rank}] {done} {name} {it['item_id']} {row['status']} {row.get('duration_seconds', '-')}s",
                  flush=True)
    print(f"[rank {a.rank}] GEN_DONE in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
