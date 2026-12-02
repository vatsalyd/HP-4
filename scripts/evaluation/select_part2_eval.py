#!/usr/bin/env python3
"""Official Appendix A selection for Part 2 evaluation (team 9984).

  part2_items_hi / part2_items_ta / part2_items_en : 25 pooled Part 2 items per language, own team excluded
  part2_opponents                                   : 3 other Track 1 teams

  python -B scripts/evaluation/select_part2_eval.py --items <pooled_part2_items.csv> --teams <track1_teams.txt> \
      --seed {OFFICIAL_SEED} --out <selection_dir>

--items: CSV with at least team_id, item_id, language (hi | ta | en); every other column is kept unchanged.
--teams: one Track 1 team id per line (or a CSV with a team_id column).
Writes <out>/part2_selected_items.csv (selection, pooled_id + the input columns, in selection order),
<out>/part2_opponents.txt and <out>/selection.json (seed, counts, sha256 of the inputs).
Candidate IDs are pooled IDs team_id/item_id (Appendix A); rank = SHA-256 of seed|selection|id, ties by ID bytes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.common.protocol import pooled_id, select  # noqa: E402

OWN_TEAM = "9984"
LANGS = ("hi", "ta", "en")
M_ITEMS, M_OPPONENTS = 25, 3


def select_items(rows: list[dict], seed: int, own: str = OWN_TEAM, m: int = M_ITEMS) -> list[dict]:
    out = []
    for lang in LANGS:
        cand = {pooled_id(r["team_id"], r["item_id"]): r for r in rows
                if r["language"] == lang and r["team_id"] != own}
        if len(cand) < m:
            raise ValueError(f"only {len(cand)} pooled {lang} items from other teams; need {m}")
        out += [dict(selection=f"part2_items_{lang}", pooled_id=i, **cand[i])
                for i in select(seed, f"part2_items_{lang}", cand, m)]
    return out


def select_opponents(teams: list[str], seed: int, own: str = OWN_TEAM, m: int = M_OPPONENTS) -> list[str]:
    others = sorted({t for t in teams if t and t != own})
    if len(others) < m:
        raise ValueError(f"only {len(others)} other Track 1 teams; need {m}")
    return select(seed, "part2_opponents", others, m)


def read_teams(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8-sig")
    if "team_id" in text.splitlines()[0]:
        return [r["team_id"].strip() for r in csv.DictReader(text.splitlines())]
    return [line.strip() for line in text.splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True, type=Path)
    ap.add_argument("--teams", required=True, type=Path)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    with open(a.items, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows, cols = list(reader), list(reader.fieldnames or [])
    need = {"team_id", "item_id", "language"}
    if need - set(cols):
        sys.exit(f"STOP: {a.items} needs columns {sorted(need)}")
    try:
        items = select_items(rows, a.seed)
        opponents = select_opponents(read_teams(a.teams), a.seed)
    except ValueError as e:
        sys.exit(f"STOP: {e}")
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "part2_selected_items.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["selection", "pooled_id", *cols])
        w.writeheader()
        w.writerows(items)
    (a.out / "part2_opponents.txt").write_text("\n".join(opponents) + "\n", encoding="utf-8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    (a.out / "selection.json").write_text(json.dumps(dict(
        seed=a.seed, own_team=OWN_TEAM, items_per_language=M_ITEMS, opponents=opponents,
        counts={lang: sum(r["language"] == lang for r in items) for lang in LANGS},
        items_sha256=sha(a.items), teams_sha256=sha(a.teams)), indent=1), encoding="utf-8")
    print("PART2_SELECTION_DONE", a.out)


if __name__ == "__main__":
    main()
