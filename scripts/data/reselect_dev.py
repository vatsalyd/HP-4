"""Reselect P1 development clips with explicit unknown-speaker handling; offline."""
import argparse
import json
from pathlib import Path
import sys


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rime.part1_data.dev_reselect import DEFAULT_DEV, reselect_dev
from rime.part1_data.preparation import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--config", type=Path, default=REPO / "configs/part1_data/source_and_dev.json")
    parser.add_argument("--run-dir", default="runs/part1_data/source_v1")
    parser.add_argument("--output", default=DEFAULT_DEV)
    previous = parser.add_mutually_exclusive_group()
    previous.add_argument("--previous-dev", action="append", help="Repository-relative prior pack; repeat for all previous versions; default is v1")
    previous.add_argument("--no-previous-dev", action="store_true", help="Explicitly declare no previous development selection")
    parser.add_argument("--prior-use", choices=("unknown", "used", "unused"), default="unknown",
                        help="Default protects all prior clips and known speakers from the new audit")
    parser.add_argument("--baseline-manifest", type=Path, help="Read-only frozen manifest for prior-exposure reporting")
    args = parser.parse_args()
    try:
        report = reselect_dev(args.repo, load_config(args.config), args.run_dir, dev_dir=args.output,
                              previous_devs=[] if args.no_previous_dev else args.previous_dev,
                              prior_use=args.prior_use, baseline_manifest=args.baseline_manifest)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, RuntimeError, ImportError, OSError, KeyError, TypeError) as exc:
        print(f"Development reselection stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
