"""Offline SSH entry point for P1 source preparation (no model downloads)."""
import argparse
import json
from pathlib import Path
import sqlite3
import sys


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rime.part1_data.preparation import extract, load_config, preflight, select_dev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "extract", "select-dev"))
    parser.add_argument("--config", type=Path, default=REPO / "configs/part1_data/source_and_dev.json")
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--run-dir", default="runs/part1_data/source_v1")
    parser.add_argument("--shards-dir", type=Path)
    parser.add_argument("--baseline-manifest", type=Path, help="Read-only frozen manifest for dev-overlap reporting")
    parser.add_argument("--max-shards", type=int, help="Diagnostic extraction limit; does not publish a full inventory")
    args = parser.parse_args()
    if args.command != "select-dev" and args.shards_dir is None:
        parser.error("--shards-dir is required; use the original pinned HF snapshot")
    if args.max_shards is not None and args.command != "extract":
        parser.error("--max-shards only applies to extract")
    if args.baseline_manifest is not None and args.command != "select-dev":
        parser.error("--baseline-manifest only applies to select-dev")
    try:
        config = load_config(args.config)
        if args.command == "preflight":
            result = preflight(args.repo, config, args.shards_dir, args.run_dir)
        elif args.command == "extract":
            result = extract(args.repo, config, args.shards_dir, args.run_dir, max_shards=args.max_shards)
        else:
            result = select_dev(args.repo, config, args.run_dir, baseline_manifest=args.baseline_manifest)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result.get("status") == "complete_with_source_failures":
            print("Inspect source_failures.csv; no failed source was silently rejected.", file=sys.stderr)
            return 2
        return 0
    except (ValueError, RuntimeError, ImportError, OSError, sqlite3.Error) as exc:
        print(f"Preparation stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
