#!/usr/bin/env python3
"""Summary, paired deltas vs the raw arm (Appendix A bootstrap) and the pre-registered GO / NO-GO per arm.
Pure Python (no GPU): python -B scripts/evaluation/report_anchor_probe.py --config <json> --probe-dir <dir>"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.part2_voice import probe_report as pr  # noqa: E402


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--probe-dir", required=True, type=Path)
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    with open(a.probe_dir / "items.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    failed = [r for r in rows if r["status"] != "ok"]
    if failed:
        sys.exit(f"STOP: {len(failed)} clips failed, first {failed[0]['arm']}/{failed[0]['item_id']}")
    arms = [x["name"] for x in cfg["arms"]]
    summary = pr.summarize(rows, arms)
    deltas = pr.paired_deltas(rows, arms, cfg["base_arm"], cfg["bootstrap_seed"])
    decision = pr.decide(deltas, cfg["rules"])
    write_csv(a.probe_dir / "summary.csv", summary)
    write_csv(a.probe_dir / "deltas_vs_raw.csv", deltas)
    (a.probe_dir / "decision.json").write_text(json.dumps(decision, indent=1), encoding="utf-8")
    print(f"{'arm':12s} {'lang':4s} " + " ".join(f"{m[:10]:>10s}" for m in pr.MEASURES))
    for s in summary:
        print(f"{s['arm']:12s} {s['language']:4s} " + " ".join(f"{s[m]!s:>10s}" for m in pr.MEASURES))
    for arm, v in decision.items():
        print(f"{arm:12s} {v['kind']:6s} {'GO' if v['go'] else 'NO-GO'}  " +
              "; ".join(f"{k}: {'ok' if ok else 'FAIL'}" for k, ok in v["checks"].items()))
    print("REPORT_DONE")


if __name__ == "__main__":
    main()
