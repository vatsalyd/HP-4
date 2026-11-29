#!/usr/bin/env python3
"""Check Part 1's two final manifests, and every frozen file they were built from, against the frozen hashes.

Run on the team server from the repository root (standard library only; changes nothing):

  python3 -B scripts/data/reproduce_part1.py verify

The hashes are in configs/part1_data/reproduce_part1.json. Exit code 0 only if every file matches.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO / "configs/part1_data/reproduce_part1.json"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if "frozen" not in config:
        raise ValueError(f"{path}: missing section 'frozen'")
    for name, entry in config["frozen"].items():
        if not {"path", "sha256"} <= set(entry):
            raise ValueError(f"{path}: frozen entry {name!r} needs path and sha256")
        if len(entry["sha256"]) != 64:
            raise ValueError(f"{path}: frozen entry {name!r} has a short hash")
    return config


def check(label, path, expected):
    """One comparison line; returns True on a match. A missing file is a failure, never a skip."""
    path = Path(path)
    if not path.is_file():
        print(f"MISSING  {label}: {path}")
        return False
    actual = sha256_file(path)
    ok = actual == expected
    print(f"{'SAME    ' if ok else 'DIFFERS '} {label}: {actual[:12]}" + ("" if ok else f" (frozen {expected[:12]})"))
    return ok


def verify(config, root):
    results = [check(name, root / entry["path"], entry["sha256"]) for name, entry in config["frozen"].items()]
    return all(results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("verify",))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--root", default=str(REPO), help="folder holding runs/, artifacts/ and data/")
    args = parser.parse_args(argv)
    ok = verify(load_config(args.config), Path(args.root).resolve())
    print("RESULT", "ALL MATCH" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
