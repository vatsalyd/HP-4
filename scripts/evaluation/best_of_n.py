#!/usr/bin/env python3
"""Pick one of N seeded outputs per item and compare the pick with seed 0 on the PS measures (pure Python).

Inputs: the probe's scored items.csv (score_anchor_probe.py: one row per arm x item, incl. speaker_similarity = WavLM
cosine to the enrollment clip) and qwen_scores.csv (qwen_audio_scores.py: Qwen2-Audio Yes-minus-No margins, already
sign-flipped so higher = better). Two selectors, as in the team's notebook:

  rank  per item, rank the N candidates on natural, clear, robotic, noisy, pacing and speaker (1 = best, ties share
        the mean rank); score = (sum of the five Qwen ranks + 2 x speaker rank) / 7; lowest wins.
  sum   score = natural + clear + robotic + noisy + pacing + 5 x speaker; highest wins.

Values are rounded as in the notebook (margins 2 dp, speaker 3 dp) before ranking; ties go to the lower seed.
Writes selections.csv and items_selected.csv, and prints paired deltas (pick - seed0, Appendix A bootstrap) per
selector. Speaker similarity is a selection input, so its delta is inflated by construction.

  python -B scripts/evaluation/best_of_n.py --config configs/part2_voice/best_of_5.json --probe-dir <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.part2_voice import probe_report as pr  # noqa: E402

QWEN = ("natural", "clear", "robotic", "noisy", "pacing")


def ranks_desc(values: list[float]) -> list[float]:
    """Rank 1 = largest; tied values share the mean of their ranks (pandas rank(ascending=False))."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def pick(cands: list[dict], selector: str) -> int:
    """Index of the chosen candidate; cands are in seed order and carry the five Qwen margins and 'speaker'."""
    vals = {m: [round(c[m], 2) for c in cands] for m in QWEN}
    vals["speaker"] = [round(c["speaker"], 3) for c in cands]
    if selector == "rank":
        r = {m: ranks_desc(v) for m, v in vals.items()}
        score = [(sum(r[m][i] for m in QWEN) + 2 * r["speaker"][i]) / 7 for i in range(len(cands))]
        return min(range(len(cands)), key=lambda i: (score[i], i))
    if selector == "sum":
        score = [round(sum(vals[m][i] for m in QWEN) + 5 * vals["speaker"][i], 2) for i in range(len(cands))]
        return min(range(len(cands)), key=lambda i: (-score[i], i))
    raise ValueError(f"unknown selector {selector!r}")


def select_all(items: list[dict], qwen: list[dict], arms: list[str]) -> tuple[list[dict], dict[str, dict[str, str]]]:
    idx = pr.index(items)
    q = {(r["arm"], r["item_id"]): r for r in qwen}
    base = arms[0]
    item_ids = sorted({i for (a, i) in idx if a == base})
    picks: dict[str, dict[str, str]] = {"rank": {}, "sum": {}}
    for i in item_ids:
        cands = []
        for a in arms:
            row, qr = idx.get((a, i)), q.get((a, i))
            if row is None or qr is None or row.get("status") != "ok":
                raise ValueError(f"{i}: arm {a} missing, failed or unscored")
            cands.append(dict({m: float(qr[m]) for m in QWEN}, speaker=float(row["speaker_similarity"])))
        for sel in picks:
            picks[sel][i] = arms[pick(cands, sel)]
    rows = [r for r in items if r["arm"] == base]
    for sel, chosen in picks.items():
        rows += [dict(idx[(chosen[i], i)], arm=f"best_{sel}", picked_arm=chosen[i]) for i in item_ids]
    return rows, picks


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--probe-dir", required=True, type=Path)
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    arms = [x["name"] for x in sorted(cfg["arms"], key=lambda x: x.get("seed_offset", 0))]
    with open(a.probe_dir / "items.csv", encoding="utf-8-sig", newline="") as f:
        items = list(csv.DictReader(f))
    with open(a.probe_dir / "qwen_scores.csv", encoding="utf-8-sig", newline="") as f:
        qwen = list(csv.DictReader(f))
    rows, picks = select_all(items, qwen, arms)
    with open(a.probe_dir / "selections.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "pick_rank", "pick_sum"])
        w.writerows([i, picks["rank"][i], picks["sum"][i]] for i in sorted(picks["rank"]))
    with open(a.probe_dir / "items_selected.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[-1]), restval="")
        w.writeheader()
        w.writerows(rows)
    for sel in picks:
        print(f"{sel}: picks per seed {dict(sorted(Counter(picks[sel].values()).items()))}")
    deltas = pr.paired_deltas(rows, [arms[0], "best_rank", "best_sum"], arms[0], cfg["bootstrap_seed"])
    print(f"\npick - {arms[0]} (mean over hi/ta/en, 95% CI):")
    for d in deltas:
        if d["language"] == "mean" and d["measure"] in ("cer", "utmos", "speaker_similarity", "lid_source"):
            note = "  (selection input: inflated)" if d["measure"] == "speaker_similarity" else ""
            print(f"  {d['arm']:10s} {d['measure']:20s} {d['delta']:+.5f} [{d['ci_lo']:+.5f}, {d['ci_hi']:+.5f}]{note}")
    print("BEST_OF_N_DONE")


if __name__ == "__main__":
    main()
