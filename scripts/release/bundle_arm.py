#!/usr/bin/env python3
"""Pack one Part 2 arm (configs/part2_voice/arms.json) for hand-over into code.zip.

Writes <out>/<arm>/ with every listed repo file at its repo path, plus BUNDLE.json (arm entry, file SHA-256s, git
commit and whether each file is tracked) and <out>/<arm>.tgz. Stops if a listed file is missing; reports untracked
files so they can be committed first (code.zip must come from a frozen commit).

  python -B scripts/release/bundle_arm.py --arm C --out runs/bundles
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def arm_files(spec: dict, arm: str) -> list[str]:
    if arm not in spec["arms"]:
        raise ValueError(f"unknown arm {arm!r}; known: {sorted(spec['arms'])}")
    return sorted(set(spec["shared"]) | set(spec["arms"][arm]["files"]) | {"configs/part2_voice/arms.json"})


def git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--arms", type=Path, default=ROOT / "configs/part2_voice/arms.json")
    a = ap.parse_args(argv)
    spec = json.loads(a.arms.read_text(encoding="utf-8"))
    try:
        files = arm_files(spec, a.arm)
    except ValueError as e:
        sys.exit(f"STOP: {e}")
    missing = [f for f in files if not (ROOT / f).is_file()]
    if missing:
        sys.exit(f"STOP: {len(missing)} listed files missing, first {missing[0]}")
    tracked = set(git("ls-files", "--", *files).splitlines())
    dest = a.out / a.arm
    if dest.exists():
        sys.exit(f"STOP: {dest} exists; use a new --out")
    rows = []
    for f in files:
        (dest / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dest / f)
        rows.append(dict(path=f, sha256=hashlib.sha256((ROOT / f).read_bytes()).hexdigest(), tracked=f in tracked))
    untracked = [r["path"] for r in rows if not r["tracked"]]
    (dest / "BUNDLE.json").write_text(json.dumps(dict(arm=a.arm, entry=spec["arms"][a.arm], git_commit=git("rev-parse", "HEAD"),
                                                      files=rows, untracked=untracked), indent=1), encoding="utf-8")
    with tarfile.open(a.out / f"{a.arm}.tgz", "w:gz") as t:
        t.add(dest, arcname=a.arm)
    print(f"arm {a.arm}: {len(rows)} files -> {a.out / (a.arm + '.tgz')}")
    if untracked:
        print(f"WARNING: {len(untracked)} files are not committed yet; commit them before code.zip:")
        print("\n".join("  " + u for u in untracked))
    print("BUNDLE_DONE")


if __name__ == "__main__":
    main()
