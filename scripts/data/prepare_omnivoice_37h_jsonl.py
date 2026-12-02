import csv
import hashlib
import json
import os
import sys

def main():
    manifest_path = "/home/techmeet/HP-4/runs/part1_data/quality_gated/manifest_quality_gated.csv"
    hp4_root = "/home/techmeet/HP-4"
    out_dir = "/home/techmeet/HP-4/data/omnivoice_37h"
    os.makedirs(out_dir, exist_ok=True)

    print(f"Reading manifest from {manifest_path}...")
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    total_rows = len(rows)
    print(f"Total rows in manifest: {total_rows}")

    train_path = os.path.join(out_dir, "train_37h.jsonl")
    dev_path = os.path.join(out_dir, "dev_37h.jsonl")

    # Score each row deterministically by SHA256 of "dev_selection|<segment_id>"
    # Select exactly 200 clips with smallest hash as dev, remainder as train.
    scored_rows = []
    missing_files = []

    for r in rows:
        seg_id = r["segment_id"].replace("#", "_")
        rel_audio = r["audio_path"]
        abs_audio = os.path.join(hp4_root, rel_audio)
        if not os.path.isfile(abs_audio):
            missing_files.append(abs_audio)
            continue
        
        h = hashlib.sha256(f"dev_selection|{r['segment_id']}".encode("utf-8")).hexdigest()
        scored_rows.append((h, r, seg_id, abs_audio))

    if missing_files:
        print(f"ERROR: {len(missing_files)} audio files missing! Sample: {missing_files[:3]}")
        sys.exit(1)

    scored_rows.sort(key=lambda x: (x[0], x[2]))

    dev_items = scored_rows[:200]
    train_items = scored_rows[200:]

    assert len(dev_items) == 200, f"Expected 200 dev items, got {len(dev_items)}"
    assert len(train_items) == total_rows - 200, f"Expected {total_rows - 200} train items, got {len(train_items)}"

    dev_sec = 0.0
    with open(dev_path, "w", encoding="utf-8") as f:
        for _, r, seg_id, abs_audio in dev_items:
            speech_sec = float(r["speech_seconds"])
            dev_sec += speech_sec
            rec = {
                "id": seg_id,
                "audio_path": abs_audio,
                "text": r["text"].strip(),
                "language_id": "mai",
                "start_ms": int(r["start_ms"]),
                "end_ms": int(r["end_ms"]),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    train_sec = 0.0
    with open(train_path, "w", encoding="utf-8") as f:
        for _, r, seg_id, abs_audio in train_items:
            speech_sec = float(r["speech_seconds"])
            train_sec += speech_sec
            rec = {
                "id": seg_id,
                "audio_path": abs_audio,
                "text": r["text"].strip(),
                "language_id": "mai",
                "start_ms": int(r["start_ms"]),
                "end_ms": int(r["end_ms"]),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    train_h = hashlib.sha256(open(train_path, "rb").read()).hexdigest()
    dev_h = hashlib.sha256(open(dev_path, "rb").read()).hexdigest()

    print(f"Successfully generated JSONL files:")
    print(f"  Train: {len(train_items)} clips | {train_sec/3600:.4f} h | SHA-256: {train_h}")
    print(f"  Dev:   {len(dev_items)} clips | {dev_sec/3600:.4f} h | SHA-256: {dev_h}")
    print(f"  Total: {len(train_items) + len(dev_items)} clips | {(train_sec + dev_sec)/3600:.4f} h")

if __name__ == "__main__":
    main()
