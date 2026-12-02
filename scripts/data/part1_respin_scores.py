#!/usr/bin/env python3
"""Run 1, last step of a chunk: RESPIN Maithili and Hindi KenLM scores for every transcript (recorded only).

Reads <run_dir>/candidates.csv written by the team's export stage and writes, atomically:
  <run_dir>/respin_scores.csv   one row per segment
  <run_dir>/respin_scores.json  model hashes, input hash, counts
Scores (KenLM log10, sentence boundaries, per word = total / (words + 1)):
  mai_lp, hin_lp  per-word log10 probability under each model (higher = more fluent for that model)
  lid_score       mai_lp - hin_lp (positive = reads more like Maithili than Hindi)
  mai_ppl         10 ** -mai_lp
Nothing is filtered here; Run 2 chooses thresholds on calibration. Run with the p1-asr environment (kenlm).
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
COLUMNS = ["segment_id", "source_id", "respin_status", "words", "mai_lp", "hin_lp", "lid_score",
           "mai_oov", "hin_oov", "mai_ppl"]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, text):
    tmp = path.with_name("." + path.name + ".partial")
    with open(tmp, "w", encoding="utf-8", newline="") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--models", default=str(REPO / ".cache/models/respin_kenlm"))
    args = parser.parse_args()
    run, models = REPO / args.run_dir, Path(args.models)
    source = run / "candidates.csv"
    if not source.exists():
        sys.exit("STOP: no candidates.csv; run export first")
    provenance = json.loads((models / "provenance.json").read_text(encoding="utf-8"))
    hashes = {}
    for lang in ("mai", "hin"):
        found = sha256_file(models / f"{lang}.bin")
        if found != provenance[lang]["sha256"]:
            sys.exit(f"STOP: {lang}.bin differs from provenance.json; preserve it and investigate")
        hashes[lang] = found
    input_sha = sha256_file(source)
    record_path = run / "respin_scores.json"
    if record_path.exists() and (run / "respin_scores.csv").exists():
        old = json.loads(record_path.read_text(encoding="utf-8"))
        if old.get("input_sha256") == input_sha and old.get("model_sha256") == hashes:
            print(json.dumps(dict(skipped="already scored", rows=old.get("rows"))))
            return
    import kenlm
    from rime.part1_data.denoise import normalize_text  # same normalization the team's KenLM step used
    mai, hin = kenlm.Model(str(models / "mai.bin")), kenlm.Model(str(models / "hin.bin"))
    with open(source, encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    out, counts = [], {}
    for r in rows:
        row = dict.fromkeys(COLUMNS, "")
        row.update(segment_id=r["segment_id"], source_id=r["source_id"])
        if r.get("asr_status") != "complete":
            row["respin_status"] = "no_transcript"
        else:
            text = normalize_text(r.get("asr_text", ""))
            words = text.split()
            if not words:
                row.update(respin_status="empty_hypothesis", words=0)
            else:
                n = len(words)
                m = mai.score(text, bos=True, eos=True) / (n + 1)
                h = hin.score(text, bos=True, eos=True) / (n + 1)
                row.update(respin_status="scored", words=n, mai_lp=f"{m:.5f}", hin_lp=f"{h:.5f}",
                           lid_score=f"{m - h:.5f}", mai_oov=sum(w not in mai for w in words),
                           hin_oov=sum(w not in hin for w in words), mai_ppl=f"{10 ** (-m):.2f}")
        counts[row["respin_status"]] = counts.get(row["respin_status"], 0) + 1
        out.append(row)
    import io
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
    atomic_write(run / "respin_scores.csv", buffer.getvalue())
    record = dict(input="candidates.csv", input_sha256=input_sha, rows=len(out), status_counts=counts,
                  model_sha256=hashes, models={k: {x: provenance[k][x] for x in ("repo", "revision", "file", "license")}
                                               for k in ("mai", "hin")},
                  orders=dict(mai=mai.order, hin=hin.order), output_sha256=sha256_file(run / "respin_scores.csv"),
                  note="Scores are recorded only; no clip is dropped in Run 1.")
    atomic_write(record_path, json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(rows=len(out), status_counts=counts)))


if __name__ == "__main__":
    main()
