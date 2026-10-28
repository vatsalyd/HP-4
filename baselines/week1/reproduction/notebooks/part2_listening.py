"""Prepare and score the tiny Part 2 naturalness/pronunciation listening check."""
import argparse
import json
import random
import shutil
from pathlib import Path

from part2_common import LANGUAGES
from rime_dev import _binary, read_csv, sha256_file, write_csv, write_json


def prepare(root):
    root = Path(root).resolve()
    destination = root / "listening"
    if destination.exists():
        raise FileExistsError("Protecting existing listening work; reuse its sheets")
    rows = read_csv(root / "samples_all.csv")
    if len(rows) != 9 or any(sum(r["language"] == lang for r in rows) != 3 for lang in LANGUAGES):
        raise ValueError("Expected all nine outputs")
    random.Random(42).shuffle(rows)
    key, sheets = [], {lang: [] for lang in LANGUAGES}
    (destination / "audio").mkdir(parents=True)
    for i, row in enumerate(rows, 1):
        sample_id = f"sample_{i:03d}"
        source = root / row["audio_path"]
        if sha256_file(source) != row["audio_sha256"]:
            raise ValueError("Converted audio changed")
        relative = f"audio/{sample_id}.wav"
        shutil.copyfile(source, destination / relative)
        key.append(dict(sample_id=sample_id, language=row["language"],
            audio_path=relative, audio_sha256=row["audio_sha256"],
            reference_text=row["reference_text"], sentence_id=row["sentence_id"],
            length_cap_detected=row.get("length_cap_detected", False)))
        sheets[row["language"]].append(dict(sample_id=sample_id, language=row["language"],
            audio_path=relative, natural="", pronunciation_native="", notes=""))
    write_csv(destination / "private_key.csv", key, list(key[0]))
    for language, sheet in sheets.items():
        write_csv(destination / f"reviewer_{language}.csv", sheet, list(sheet[0]))
    print("Prepared three language sheets and nine audio files:", destination)


def score(root):
    root = Path(root).resolve()
    folder = root / "listening"
    originals = read_csv(folder / "private_key.csv")
    by_id = {r["sample_id"]: r for r in originals}
    result = {}
    for language in LANGUAGES:
        rows = read_csv(folder / f"reviewer_{language}.csv")
        expected = {r["sample_id"] for r in originals if r["language"] == language}
        if len(rows) != len(expected) or {r["sample_id"] for r in rows} != expected:
            raise ValueError("Missing, extra or duplicate language ratings")
        for row in rows:
            original = by_id[row["sample_id"]]
            if row["language"] != language or row["audio_path"] != original["audio_path"]:
                raise ValueError("Listening reference fields changed")
            if sha256_file(folder / row["audio_path"]) != original["audio_sha256"]:
                raise ValueError("Listening audio changed")
        result[language] = dict(items=len(rows), reviewers_for_this_language=1,
            natural_rate=sum(_binary(r["natural"]) for r in rows)/len(rows),
            native_pronunciation_rate=sum(_binary(r["pronunciation_native"]) for r in rows)/len(rows))
    report = dict(by_target_language=result,
        method="one quick binary review sheet per language; distinct human reviewer count not recorded",
        note="Preliminary dev listening, not official CMOS or points. Include all nine clips.")
    write_json(root / "part2_listening_results.json", report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "score"))
    parser.add_argument("--root", default="artifacts/part2_week1")
    args = parser.parse_args()
    (prepare if args.command == "prepare" else score)(args.root)
