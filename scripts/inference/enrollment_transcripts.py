#!/usr/bin/env python3
"""Enrollment transcripts for OmniVoice voice cloning, made with SraVaani-1.0 (the team's ASR choice for Hindi, Tamil
and English, 23 Nov). OmniVoice needs the text of the enrollment clip (ref_text); this writes the
enrollment_ref_text.json that scripts/inference/omnivoice_anchor_probe.py reads.

Enrollment clips can be 15-30 s; each is cut at its quietest points into pieces of at most --max-piece-s seconds
(SraVaani was only used on <= 15 s clips before), every piece is transcribed, and the texts are joined in order.

  python -B scripts/inference/enrollment_transcripts.py --speakers <enr_dir>/speakers.csv --enr-dir <enr_dir> \
      --out <dt_dir>/enrollment_ref_text.json [--prompt-max-s 10]

--speakers: CSV with speaker_id, language, enrollment_path (relative to --enr-dir). Run in the omnivoice env, 1 GPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

SRAVAANI = ("ARTPARK-IISc/SraVaani-1.0", "a7254684e699e464fb70d10ad301e28fa0330cad")


def cut_points(x, sr: int, max_s: float, frame_s: float = 0.02) -> list[int]:
    """Sample indices that split x into pieces of at most max_s seconds, each cut at the quietest 20 ms frame of the
    last half of the allowed window (so words are not cut in half when a pause exists)."""
    import numpy as np

    n, step, cuts, start = len(x), int(max_s * sr), [], 0
    hop = max(1, int(frame_s * sr))
    while n - start > step:
        lo, hi = start + step // 2, start + step
        frames = [(float(np.mean(x[i:i + hop] ** 2)), i) for i in range(lo, hi - hop, hop)]
        cut = min(frames)[1] + hop // 2 if frames else hi
        cuts.append(cut)
        start = cut
    return cuts


def prompt_pieces(bounds: list[int], sr: int, max_s: float) -> int:
    """Number of leading pieces whose total length stays within max_s (at least 1)."""
    k = 1
    while k + 1 < len(bounds) and bounds[k + 1] / sr <= max_s:
        k += 1
    return k


def end_sentence(text: str) -> str:
    """OmniVoice joins ref_text and the target text into one string (ref_text + " " + text). SraVaani gives no
    punctuation, so without a final mark the model blurs the boundary and speaks the end of the enrollment text in
    the output (dev run 30 Nov: "Us Ramanand ki khoj karta hai. The tea at this shop..."). Add "।" after Devanagari,
    "." otherwise, unless the text already ends with a sentence mark."""
    text = text.strip()
    if not text or text[-1] in "।॥.?!":
        return text
    return text + ("।" if "ऀ" <= text[-1] <= "ॿ" else ".")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speakers", required=True, type=Path)
    ap.add_argument("--enr-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-piece-s", type=float, default=12.0)
    ap.add_argument("--prompt-max-s", type=float, default=None,
                    help="also write a voice prompt of the leading pieces up to this length (at least one piece), "
                         "with its own transcript as ref_text; the full text is kept as full_text")
    a = ap.parse_args(argv)
    if a.out.exists():
        sys.exit(f"STOP: {a.out} exists; use a new --out")
    with open(a.speakers, encoding="utf-8-sig", newline="") as f:
        speakers = list(csv.DictReader(f))
    missing = [s["enrollment_path"] for s in speakers if not (a.enr_dir / s["enrollment_path"]).is_file()]
    if missing:
        sys.exit(f"STOP: {len(missing)} enrollment files missing, first {missing[0]}")

    import numpy as np
    import soundfile as sf
    from transformers import AutoModel

    model = AutoModel.from_pretrained(SRAVAANI[0], revision=SRAVAANI[1], trust_remote_code=True).to("cuda").eval()
    refs = {}
    with tempfile.TemporaryDirectory() as tmp:
        for s in speakers:
            x, sr = sf.read(a.enr_dir / s["enrollment_path"], dtype="float32")
            x = x.mean(axis=1) if x.ndim > 1 else x
            bounds = [0, *cut_points(x, sr, a.max_piece_s), len(x)]
            paths = []
            for k, (b0, b1) in enumerate(zip(bounds, bounds[1:])):
                p = os.path.join(tmp, f"{s['speaker_id']}_{k:02d}.wav")
                sf.write(p, x[b0:b1], sr)
                paths.append(p)
            texts = [h.text.strip() for h in model.transcribe(paths, batch_size=4, return_hypotheses=True)]
            text = end_sentence(" ".join(t for t in texts if t))
            if not text:
                sys.exit(f"STOP: empty transcript for {s['speaker_id']}")
            ref = dict(language=s["language"], enrollment_path=s["enrollment_path"], seconds=f"{len(x) / sr:.2f}",
                       ref_text=text, pieces=len(paths), asr=f"{SRAVAANI[0]}@{SRAVAANI[1][:8]}")
            if a.prompt_max_s:
                k = prompt_pieces(bounds, sr, a.prompt_max_s)
                ptext = end_sentence(" ".join(t for t in texts[:k] if t))
                if not ptext:
                    sys.exit(f"STOP: empty prompt transcript for {s['speaker_id']}")
                rel = f"prompts/{s['speaker_id']}.wav"
                (a.out.parent / "prompts").mkdir(parents=True, exist_ok=True)
                sf.write(a.out.parent / rel, x[:bounds[k]], sr)
                ref.update(full_text=text, ref_text=ptext, prompt_path=rel, prompt_seconds=f"{bounds[k] / sr:.2f}")
            refs[s["speaker_id"]] = ref
            print(f"{s['speaker_id']}: {len(paths)} pieces, {len(text)} chars", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(refs, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ENROLLMENT_TRANSCRIPTS_DONE", a.out)


if __name__ == "__main__":
    main()
