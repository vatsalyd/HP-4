#!/usr/bin/env python3
"""Native speaking rate of a language from a manifest of real recordings (development; feeds native_tempo configs).

Draws --n rows with a fixed seed (rime.common.protocol.select, sorted-id order, so the draw is reproducible), and for
each clip computes syllables(text) / speech seconds (rime.common.tempo: edge silence and pauses >= 0.25 s are not
counted). If the manifest has start/end columns (milliseconds), only that span of the file is measured. Writes the
per-clip rates and prints the mean, median and middle-80% range; the mean is what a native_tempo config takes.

  python -B scripts/evaluation/native_rate.py --manifest <manifest.csv> --id-col <col> --audio-col <col> \
      --text-col <col> [--audio-root <dir>] [--start-col start_ms --end-col end_ms] --n 200 --seed 20261123 \
      --out <dir>/native_rate_mai.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.common import tempo  # noqa: E402
from rime.common.protocol import select  # noqa: E402


def summarize(rates: list[float]) -> dict:
    if not rates:
        raise ValueError("no usable clips")
    q = sorted(rates)
    lo, hi = q[int(0.1 * (len(q) - 1))], q[int(0.9 * (len(q) - 1))]
    return dict(n=len(q), mean=round(st.mean(q), 3), median=round(st.median(q), 3), p10=round(lo, 3), p90=round(hi, 3))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--id-col", required=True)
    ap.add_argument("--audio-col", required=True)
    ap.add_argument("--text-col", required=True)
    ap.add_argument("--audio-root", type=Path, help="prefix for relative audio paths")
    ap.add_argument("--start-col")
    ap.add_argument("--end-col")
    ap.add_argument("--sha-col", help="column with each file's SHA-256: every drawn file is checked against it")
    ap.add_argument("--keep", help="COL=V1,V2: draw only rows whose COL is one of these values (e.g. tier=A,B)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if (a.start_col is None) != (a.end_col is None):
        sys.exit("STOP: give both --start-col and --end-col, or neither")

    import soundfile as sf

    with open(a.manifest, encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))
    rows = {r[a.id_col]: r for r in all_rows}
    if len(rows) != len(all_rows):
        sys.exit(f"STOP: {len(all_rows) - len(rows)} duplicate values in {a.id_col!r}; pick a unique id column")
    keep_col, keep_vals = (a.keep.split("=", 1)[0], set(a.keep.split("=", 1)[1].split(","))) if a.keep else (None, None)
    for col in filter(None, (a.audio_col, a.text_col, a.start_col, a.end_col, keep_col, a.sha_col)):
        if col not in all_rows[0]:
            sys.exit(f"STOP: column {col!r} not in {a.manifest}")
    if keep_col:
        rows = {i: r for i, r in rows.items() if r[keep_col] in keep_vals}
        if not rows:
            sys.exit(f"STOP: no rows with {a.keep}")
        print(f"rows with {a.keep}: {len(rows)} of {len(all_rows)}")
    ids = select(a.seed, "native_rate", rows, min(a.n, len(rows)))
    out, skipped = [], 0
    for i in ids:
        r = rows[i]
        p = Path(r[a.audio_col])
        p = p if p.is_absolute() or a.audio_root is None else a.audio_root / p
        if a.sha_col and hashlib.sha256(p.read_bytes()).hexdigest() != r[a.sha_col]:
            sys.exit(f"STOP: {p} does not match its manifest SHA-256 (different copy of the audio?)")
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if a.start_col:
            x = x[int(float(r[a.start_col]) * sr / 1000):int(float(r[a.end_col]) * sr / 1000)]
        sec, syl = tempo.speech_seconds(x, sr), tempo.syllables(r[a.text_col])
        if sec <= 0 or syl == 0:  # recorded as skipped, not silently dropped
            skipped += 1
            out.append(dict(id=i, syllables=syl, speech_seconds=round(sec, 3), rate=""))
            continue
        out.append(dict(id=i, syllables=syl, speech_seconds=round(sec, 3), rate=round(syl / sec, 4)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    s = summarize([r["rate"] for r in out if r["rate"] != ""])
    print(f"clips drawn {len(ids)}, usable {s['n']}, skipped {skipped}")
    print(f"rate (syllables per speech second): mean {s['mean']}  median {s['median']}  p10-p90 {s['p10']}-{s['p90']}")
    print("NATIVE_RATE_DONE")


if __name__ == "__main__":
    main()
