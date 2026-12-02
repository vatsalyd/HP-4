#!/usr/bin/env python3
"""Punctuation probe input (development only): the Maithili dev sentences that contain a comma, a quote or a question
mark, one speaker per sentence, each in three text variants with the same seed, so only the text differs:

  orig      the sentence as written
  danda     every "," replaced by "।" (the only pause mark in the Maithili training text: 4,572 of 27,571 texts had
            "।", none had ",")
  ellipsis  every "," replaced by "..."

Writes <out>/devtest_manifest.csv, <out>/enrollment_ref_text.json (copied) and <out>/config.json (the given probe
config with only its "raw" arm and the new item count), ready for scripts/inference/omnivoice_anchor_probe.py.

  python3 -B scripts/evaluation/punct_variants.py --dt-dir ~/omnivoice_probe_runs/mai_last20 \
      --config configs/part2_voice/native_tempo_mai.json --out ~/punct_probe/dt
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

VARIANTS = {"orig": lambda t: t, "danda": lambda t: t.replace(",", "।"), "ellipsis": lambda t: t.replace(",", "...")}
MARKS = (",", "?", "'", '"')


def pick(items: list[dict]) -> list[dict]:
    """Sentences with a comma, quote or question mark; each once, speakers in rotation among those who have it."""
    by = {tuple(i["item_id"].split("/")): i for i in items if any(m in i["text"] for m in MARKS)}
    have: dict[str, list[str]] = {}
    for spk, s in sorted(by):
        have.setdefault(s, []).append(spk)
    return [by[(have[s][k % len(have[s])], s)] for k, s in enumerate(sorted(have))]


def variant_rows(items: list[dict]) -> list[dict]:
    rows = []
    for it in pick(items):
        for name, f in VARIANTS.items():
            if name != "orig" and "," not in it["text"]:
                continue                      # no comma: the variants would be identical to orig
            rows.append(dict(it, item_id=f"{it['item_id']}__{name}", sentence_id=f"{it['sentence_id']}__{name}",
                             text=f(it["text"])))
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dt-dir", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    with open(a.dt_dir / "devtest_manifest.csv", encoding="utf-8-sig", newline="") as f:
        items = list(csv.DictReader(f))
    rows = variant_rows(items)
    if not rows:
        sys.exit("STOP: no sentence with a comma, quote or question mark")
    if a.out.exists():
        sys.exit(f"STOP: {a.out} exists; use a new --out")
    a.out.mkdir(parents=True)
    with open(a.out / "devtest_manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(items[0]))
        w.writeheader()
        w.writerows(rows)
    shutil.copy2(a.dt_dir / "enrollment_ref_text.json", a.out / "enrollment_ref_text.json")
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    cfg["arms"] = [x for x in cfg["arms"] if x["name"] == "raw"]
    cfg["items"]["n_expected"] = len(rows)
    cfg["_note"] = "Punctuation probe (scripts/evaluation/punct_variants.py), raw arm only. " + cfg.get("_note", "")
    (a.out / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"PUNCT_VARIANTS_DONE {len(rows)} items ({len(pick(items))} sentences) -> {a.out}")


if __name__ == "__main__":
    main()
