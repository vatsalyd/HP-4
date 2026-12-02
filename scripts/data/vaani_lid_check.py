#!/usr/bin/env python3
"""How much of a Vaani language folder is really that language? (MMS-LID per clip; development check.)

For each given parquet shard: every clip (first 30 s, 16 kHz mono) gets MMS-LID (facebook/mms-lid-126, pinned
revision) and the probability of --lang. Writes one row per clip to --out (shard, row, state, duration, top label,
p_lang) and prints hours per shard and the share at top-1 / p >= 0.5 / p >= 0.8, plus a scale-up to --n-shards.
Rerunning with the same --out skips shards already written (resumable).

  python -B scripts/data/vaani_lid_check.py --lang eng --n-shards 150 --out <dir>/lid_clips.csv \
      <raw>/audio/English/train-00000-of-00150.parquet ...
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from collections import defaultdict
from pathlib import Path

MMS_LID = ("facebook/mms-lid-126", "53da6e311f3ce48f324fe335924216187e3109a4")
COLUMNS = ["shard", "row", "state", "duration", "top", "p_lang"]


def summarize(rows: list[dict], n_shards: int) -> dict:
    """Hours per shard and overall shares; rows as written to the CSV."""
    by = defaultdict(lambda: dict(h=0.0, top=0.0, p5=0.0, p8=0.0))
    for r in rows:
        s, d, p = by[r["shard"]], float(r["duration"]), float(r["p_lang"])
        s["h"] += d / 3600
        s["top"] += d / 3600 if str(r["is_top"]) == "1" else 0
        s["p5"] += d / 3600 if p >= 0.5 else 0
        s["p8"] += d / 3600 if p >= 0.8 else 0
    tot = {k: sum(v[k] for v in by.values()) for k in ("h", "top", "p5", "p8")}
    k = len(by)
    scale = {key: (tot[key] / k * n_shards if k else 0.0) for key in tot}
    return dict(per_shard=dict(by), total=tot, scaled=scale, shards=k)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shards", nargs="+", type=Path)
    ap.add_argument("--lang", required=True, help="MMS-LID label, e.g. eng")
    ap.add_argument("--n-shards", type=int, required=True, help="shards in the full folder, for the scale-up")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)

    done = set()
    if a.out.exists():
        with open(a.out, encoding="utf-8", newline="") as f:
            done = {r["shard"] for r in csv.DictReader(f)}
    todo = [p for p in a.shards if p.name not in done]
    if todo:
        import pyarrow.parquet as pq
        import soundfile as sf
        import torch
        import torchaudio
        from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification

        fe = AutoFeatureExtractor.from_pretrained(MMS_LID[0], revision=MMS_LID[1])
        model = Wav2Vec2ForSequenceClassification.from_pretrained(MMS_LID[0], revision=MMS_LID[1]).to("cuda").half().eval()
        labels = model.config.id2label
        idx = next((int(i) for i, l in labels.items() if l == a.lang), None)
        if idx is None:
            sys.exit(f"STOP: {a.lang!r} is not an MMS-LID label")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        new = not a.out.exists()
        with open(a.out, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, COLUMNS + ["lang", "is_top"])
            if new:
                w.writeheader()
            for path in todo:
                t = pq.read_table(path, columns=["audio", "duration", "state"]).to_pylist()
                for i, r in enumerate(t):
                    x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
                    wav = torchaudio.functional.resample(torch.from_numpy(x.mean(1)), sr, 16000)[:16000 * 30]
                    with torch.no_grad():
                        v = fe(wav.numpy(), sampling_rate=16000, return_tensors="pt")["input_values"].to("cuda").half()
                        p = model(input_values=v).logits.float().softmax(-1)[0]
                    top = int(p.argmax())
                    w.writerow(dict(shard=path.name, row=i, state=r["state"], duration=float(r["duration"] or 0),
                                    top=labels[top], p_lang=round(float(p[idx]), 4), lang=a.lang,
                                    is_top=int(top == idx)))
                f.flush()
                print(f"scored {path.name}: {len(t)} clips", flush=True)

    with open(a.out, encoding="utf-8", newline="") as f:
        s = summarize(list(csv.DictReader(f)), a.n_shards)
    for name, v in sorted(s["per_shard"].items()):
        print(f"{name}: {v['h']:.2f} h | top-{a.lang} {v['top']:.2f} | p>=0.5 {v['p5']:.2f} | p>=0.8 {v['p8']:.2f}")
    t = s["total"]
    print(f"{s['shards']} shards, {t['h']:.2f} h: top-{a.lang} {t['top'] / t['h']:.0%}, p>=0.5 {t['p5'] / t['h']:.0%}, "
          f"p>=0.8 {t['p8'] / t['h']:.0%}")
    print(f"scaled to {a.n_shards} shards (~{s['scaled']['h']:.0f} h): p>=0.5 ~{s['scaled']['p5']:.0f} h, "
          f"p>=0.8 ~{s['scaled']['p8']:.0f} h")
    print("LID_CHECK_DONE")


if __name__ == "__main__":
    main()
