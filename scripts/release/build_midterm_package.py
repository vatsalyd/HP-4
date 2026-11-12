"""Stage and check the Track 1 mid-term submission (no ZIP is created).

  python -B scripts/release/build_midterm_package.py --team-code 9984 --out <folder>
         [--part4-source <folder with inputs/ and answers/>] [--final]

Writes two sibling folders under --out:

  <team_code>_midterm/   exactly report.pdf, results.csv and test_set/
                         (zip the contents of test_set/ as test_set.zip)
  extra_files/           everything that must NOT be submitted: internal notes,
                         unused files delivered with the test sets, the Part 4
                         clip-ID map and BUILD_INFO.json

report.pdf is not built here: compile contributed/report.tex with pdfLaTeX and
save the result as contributed/report.pdf; this tool copies and checks it.
`--final` exits non-zero while anything is FAIL or PENDING.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rime.pipeline.midterm_package import FAIL, OK, PENDING, build  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--team-code", help="registered team code used in <team_code>_midterm")
    ap.add_argument("--out", type=Path, default=REPO / "runs" / "midterm_submission")
    ap.add_argument("--part4-source", type=Path, default=None,
                    help="Part 4 test set as delivered (default: contributed/part_4)")
    ap.add_argument("--final", action="store_true", help="fail unless every check passes and nothing is pending")
    args = ap.parse_args()

    package, findings = build(REPO, args.out, args.team_code, args.part4_source)
    for level in (FAIL, PENDING, OK):
        for f in findings:
            if f.level == level:
                print(f"{level:<8}{f.where}: {f.message}")
    fails = sum(f.level == FAIL for f in findings)
    pending = sum(f.level == PENDING for f in findings)
    print(f"\n{package}\n{fails} failing, {pending} pending")
    if fails or (args.final and pending):
        return 1
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
