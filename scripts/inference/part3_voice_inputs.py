#!/usr/bin/env python3
"""Part 3 voice step input converter (post-freeze, team 9984): reader or sarvam-m JSONL -> part2_generate.py inputs.

Reads one or more JSONL files with rows {"id": <pooled_id>, "lang": hi|ta|hi-en|ta-en, "clean": <text to speak>} and
writes the inputs CSV of scripts/inference/part2_generate.py (item_id, enrollment_path, target_language, text). The
target language is the Indic language of the pair (hi-en -> hi, ta-en -> ta); the text goes in unchanged. With
--replies, the IDs must equal the released part3/replies.csv pooled_id set.

  python -B scripts/inference/part3_voice_inputs.py --jsonl pairs_hi.jsonl pairs_ta.jsonl --speaker 5709_spk2.wav \
      --replies inputs/part3/replies.csv --out inputs.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

LANG = {"hi": "hi", "ta": "ta", "hi-en": "hi", "ta-en": "ta"}


def convert(jsonl: list[Path], speaker: str, replies: Path | None) -> list[dict]:
    rows = [json.loads(line) for p in jsonl for line in open(p, encoding="utf-8") if line.strip()]
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids):
        sys.exit("STOP: duplicate id in the JSONL input")
    bad = [r.get("id") for r in rows if r.get("lang") not in LANG or not str(r.get("clean") or "").strip()]
    if bad:
        sys.exit(f"STOP: {len(bad)} rows with an unknown lang or empty clean text, first {bad[0]}")
    if replies:
        with open(replies, encoding="utf-8-sig", newline="") as f:
            want = {r["pooled_id"] for r in csv.DictReader(f)}
        if set(ids) != want:
            sys.exit(f"STOP: ids differ from {replies}: {len(set(ids) - want)} extra, {len(want - set(ids))} missing")
    return [dict(item_id=r["id"], enrollment_path=speaker, target_language=LANG[r["lang"]], text=r["clean"]) for r in rows]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jsonl", required=True, nargs="+", type=Path)
    ap.add_argument("--speaker", required=True, help="enrollment file name, relative to part2_generate's --enr-root")
    ap.add_argument("--replies", type=Path, help="released part3/replies.csv, to check the id set")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    rows = convert(a.jsonl, a.speaker, a.replies)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["item_id", "enrollment_path", "target_language", "text"])
        w.writeheader()
        w.writerows(rows)
    print("PART3_INPUTS_DONE", len(rows), a.out)


if __name__ == "__main__":
    main()
