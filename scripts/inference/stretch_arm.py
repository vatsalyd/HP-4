#!/usr/bin/env python3
"""Make a time-stretched arm from an already generated arm (no GPU; run in the scoring env).

For every item of the config's languages: speech rate = syllables(text) / speech seconds (rime.common.tempo); if it
is faster than the config's native rate of the target language, the clip is slowed down with WSOLA
(rime.part2_voice.stretch) by up to the arm's max_factor; otherwise the source file is copied byte for byte. Each
output gets a receipt (source receipt + stretch fields), so score_anchor_probe.py scores it like a generated arm.

  python -B scripts/inference/stretch_arm.py --config configs/part2_voice/native_tempo_v4.json \
      --dt-dir <devtest_v2> --src <v3 probe>/out/native_shrink --out <v4 probe>/out/native_stretch
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.common import tempo  # noqa: E402
from rime.part2_voice.stretch import stretch_factor, wsola  # noqa: E402


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stretch_arm_of(cfg: dict) -> dict:
    arms = [a for a in cfg["arms"] if "stretch" in a]
    if len(arms) != 1:
        raise ValueError(f"config needs exactly one arm with 'stretch', found {len(arms)}")
    s = arms[0]["stretch"]
    if not (isinstance(s.get("from_arm"), str) and 1.0 <= float(s.get("max_factor", 0)) <= 2.0):
        raise ValueError("stretch needs from_arm and 1 <= max_factor <= 2")
    return arms[0]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--dt-dir", required=True, type=Path)
    ap.add_argument("--src", required=True, type=Path, help="folder of the source arm (wav + json receipts)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    cfg_bytes = a.config.read_bytes()
    cfg = json.loads(cfg_bytes)
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    arm = stretch_arm_of(cfg)
    max_factor = float(arm["stretch"]["max_factor"])
    rates = cfg["native_tempo"]["rate"]

    import numpy as np
    import soundfile as sf

    with open(a.dt_dir / "devtest_manifest.csv", encoding="utf-8", newline="") as f:
        items = [r for r in csv.DictReader(f) if r["target_language"] in cfg["items"]["languages"]]
    if len(items) != cfg["items"]["n_expected"]:
        sys.exit(f"STOP: expected {cfg['items']['n_expected']} items, found {len(items)}")
    a.out.mkdir(parents=True, exist_ok=True)
    n_stretched = 0
    for it in items:
        stem = it["item_id"].replace("/", "__")
        src_rec, src_wav = a.src / f"{stem}.json", a.src / f"{stem}.wav"
        rec, wav = a.out / f"{stem}.json", a.out / f"{stem}.wav"
        if rec.exists():
            if json.loads(rec.read_text(encoding="utf-8")).get("config_sha256") != cfg_sha:
                sys.exit(f"STOP: {rec} was made with another config; use a new --out")
            continue
        if not src_rec.exists():
            sys.exit(f"STOP: source receipt missing: {src_rec}")
        row = json.loads(src_rec.read_text(encoding="utf-8"))
        row.update(arm=arm["name"], source_arm=arm["stretch"]["from_arm"], config_sha256=cfg_sha)
        if row["status"] != "ok":  # a failed source stays failed, visibly
            rec.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
            continue
        x, sr = sf.read(src_wav, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        sec = tempo.speech_seconds(x, sr)
        if sec <= 0:
            sys.exit(f"STOP: no speech found in {src_wav}")
        factor = stretch_factor(tempo.syllables(it["text"]), sec, rates[it["target_language"]], max_factor)
        tmp = wav.with_suffix(".partial.wav")
        if factor > 1.0:
            y = wsola(x, sr, factor).astype("float32")
            if not np.isfinite(y).all():
                sys.exit(f"STOP: non-finite audio after stretching {src_wav}")
            sf.write(tmp, np.clip(y, -1.0, 1.0), sr, subtype="PCM_16")
            n_stretched += 1
        else:
            shutil.copyfile(src_wav, tmp)
        os.replace(tmp, wav)
        row.update(source_audio_sha256=row.get("audio_sha256"), audio_sha256=sha256_file(wav),
                   duration_seconds=round(sf.info(wav).frames / sr, 3), stretch_factor=round(factor, 4),
                   speech_rate_before=round(tempo.syllables(it["text"]) / sec, 4))
        rec.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    print(f"STRETCH_DONE {len(items)} items, {n_stretched} stretched (max factor {max_factor})")


if __name__ == "__main__":
    main()
