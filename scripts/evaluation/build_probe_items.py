#!/usr/bin/env python3
"""Build a probe item set (devtest format) for one target language: every enrolled speaker x every sentence.

Writes <out>/devtest_manifest.csv (columns read by omnivoice_anchor_probe.py) and copies the enrollment transcripts
(<out>/enrollment_ref_text.json) so the folder is a complete --dt-dir. Each item's seed is derived from --seed and the
item id (rime.common.protocol.hash_int), so the set is reproducible and independent of row order.

  python -B scripts/evaluation/build_probe_items.py --refs <devtest_v2>/enrollment_ref_text.json \
      --sentences <dev_sentences.csv> --lang mai --seed 20261123 --out <dir>/mai_dev
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.common.protocol import hash_int  # noqa: E402

COLUMNS = ["item_id", "speaker_id", "enrollment_language", "enrollment_path", "target_language", "sentence_id",
           "text", "seed"]


def build(refs: dict, sentences: list[dict], lang: str | None, seed: int) -> list[dict]:
    """lang=None: each sentence row carries its own 'language' (mixed-language item sets)."""
    ids = [s["sentence_id"] for s in sentences]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate sentence_id")
    if any(not s["text"].strip() for s in sentences):
        raise ValueError("empty sentence text")
    if lang is None and any(not s.get("language") for s in sentences):
        raise ValueError("no --lang and a sentence row has no language")
    rows = []
    for spk in sorted(refs):
        for s in sentences:
            tgt = lang or s["language"]
            item_id = f"{spk}/{tgt}_{s['sentence_id']}"
            rows.append(dict(item_id=item_id, speaker_id=spk, enrollment_language=refs[spk]["language"],
                             enrollment_path=refs[spk]["enrollment_path"], target_language=tgt,
                             sentence_id=s["sentence_id"], text=s["text"].strip(),
                             seed=hash_int(f"{seed}|{item_id}") % 2 ** 31))
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refs", required=True, type=Path)
    ap.add_argument("--sentences", required=True, type=Path, help="CSV with columns sentence_id, text")
    ap.add_argument("--lang", help="target language for all rows; omit when the CSV has a language column")
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if (a.out / "devtest_manifest.csv").exists():
        sys.exit(f"STOP: {a.out} already has a manifest; use a new --out")
    refs = json.loads(a.refs.read_text(encoding="utf-8"))
    with open(a.sentences, encoding="utf-8-sig", newline="") as f:
        sentences = list(csv.DictReader(f))
    if not sentences or not {"sentence_id", "text"} <= set(sentences[0]):
        sys.exit("STOP: sentences CSV needs columns sentence_id, text")
    rows = build(refs, sentences, a.lang, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.refs, a.out / "enrollment_ref_text.json")
    with open(a.out / "devtest_manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"ITEMS_DONE {len(rows)} items = {len(refs)} speakers x {len(sentences)} sentences -> {a.out}")


if __name__ == "__main__":
    main()
