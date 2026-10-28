"""One-reviewer preliminary voice check; does not claim official CMOS or CER."""
import argparse
import csv
import json
from pathlib import Path

from rime_dev import _binary, read_csv, sha256_file, write_json


def score(review_dir, reviewer="A"):
    root = Path(review_dir).resolve()
    originals = read_csv(root / "private_key.csv")
    by_id = {r["sample_id"]: r for r in originals}
    sheet = root / f"reviewer_{reviewer}.csv"
    # Excel's UTF-8 export can include a BOM; accept it for the human-entered sheet.
    with sheet.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len(rows) != len(by_id) or {r["sample_id"] for r in rows} != set(by_id):
        raise ValueError("Missing, extra or duplicate listening samples")
    values = []
    for row in rows:
        original = by_id[row["sample_id"]]
        if row["audio_path"] != original["audio_path"]:
            raise ValueError("Reviewer audio path changed")
        audio = (root / original["audio_path"]).resolve()
        if not audio.is_relative_to(root) or sha256_file(audio) != original["audio_sha256"]:
            raise ValueError("Listening audio changed after preparation")
        values.append((_binary(row["intelligible"]), _binary(row["natural"])))
    result = dict(sentences=len(rows), native_reviewers=1, reviewer=reviewer,
                  length_capped_items=sum(str(r.get("length_cap_detected", "")).lower() in ("true", "1") for r in originals),
                  intelligible_passed=sum(v[0] for v in values),
                  intelligible_rate=sum(v[0] for v in values)/len(values),
                  natural_passed=sum(v[1] for v in values),
                  natural_rate=sum(v[1] for v in values)/len(values),
                  reviewer_sheet_sha256=sha256_file(sheet),
                  note="Preliminary binary native listening check; all items retained, including flagged capped outputs. Not official CMOS, Whisper CER, word accuracy or speaker identity.")
    write_json(root / f"quick_listening_{reviewer}.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review-dir", required=True)
    p.add_argument("--reviewer", choices=("A", "B"), default="A")
    args = p.parse_args()
    print(json.dumps(score(args.review_dir, args.reviewer), indent=2))


if __name__ == "__main__":
    main()
