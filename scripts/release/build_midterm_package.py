"""Stage and check the Track 1 mid-term submission, and optionally write its ZIP.

  python -B scripts/release/build_midterm_package.py --team-code 9984 --out <folder>
         [--part4-source <folder with inputs/ and answers/>] [--final] [--zip <dir>]

With --zip, and only when no check fails, <team_code>_Rime.zip is written into
<dir>: exactly report.pdf, results.csv and test_set.zip (part1/ to part4/ at
its root). The name follows the organisers' instruction recorded as DC-34.

Writes two sibling folders under --out:

  <team_code>_midterm/   exactly report.pdf, results.csv and test_set/
                         (zip the contents of test_set/ as test_set.zip)
  extra_files/           everything that must NOT be submitted: internal notes,
                         unused files delivered with the test sets, the Part 4
                         clip-ID map and BUILD_INFO.json

report.pdf is not built here: compile submission/midterm/source/report.tex with
pdfLaTeX and save the result as submission/midterm/source/report.pdf; this tool
copies and checks it. The submitted mid-term record lives in submission/midterm/;
do not point --out there unless you mean to replace that record.
`--final` exits non-zero while anything is FAIL or PENDING.
"""
import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rime.pipeline.midterm_package import (  # noqa: E402
    FAIL, OK, PENDING, build, make_test_set_zip, make_zip, protect_zip, test_set_zip_name, zip_name,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--team-code", help="registered team code used in <team_code>_midterm")
    ap.add_argument("--out", type=Path, default=REPO / "runs" / "midterm_submission")
    ap.add_argument("--part4-source", type=Path, default=None,
                    help="Part 4 test set as delivered (default: contributed/part_4)")
    ap.add_argument("--final", action="store_true", help="fail unless every check passes and nothing is pending")
    ap.add_argument("--zip", type=Path, default=None, metavar="DIR",
                    help="also write <team_code>_Rime.zip into DIR, only if no check FAILs "
                         "(organisers' naming, docs/references/discord_clarifications.md DC-34)")
    ap.add_argument("--test-set-zip", type=Path, default=None, metavar="DIR",
                    help="also write DIR/<team_code>_test_set.zip alone (DC-35 test-set repairs), "
                         "only if no check FAILs")
    ap.add_argument("--password-env", metavar="VAR", default=None,
                    help="with --zip or --test-set-zip: protect the ZIP with the password held in environment "
                         "variable VAR (kept out of the command line and shell history)")
    args = ap.parse_args()

    password = None
    if args.password_env:
        password = os.environ.get(args.password_env, "")
        if not password:
            print(f"no ZIP written: environment variable {args.password_env} is empty or unset")
            return 1

    package, findings = build(REPO, args.out, args.team_code, args.part4_source)
    for level in (FAIL, PENDING, OK):
        for f in findings:
            if f.level == level:
                print(f"{level:<8}{f.where}: {f.message}")
    fails = sum(f.level == FAIL for f in findings)
    pending = sum(f.level == PENDING for f in findings)
    print(f"\n{package}\n{fails} failing, {pending} pending")
    if fails or (args.final and pending):
        if args.zip or args.test_set_zip:
            print("no ZIP written: fix the findings above first")
        return 1
    if args.test_set_zip:
        out = make_test_set_zip(package / "test_set", args.test_set_zip / test_set_zip_name(args.team_code), password)
        kind = " (password-protected, ZipCrypto)" if password else ""
        print(f"test set ZIP{kind}: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if args.zip:
        if not args.team_code:
            print("no ZIP written: --team-code is required")
            return 1
        out_zip = args.zip / zip_name(args.team_code)
        if password:
            plain = make_zip(package, out_zip.with_name(out_zip.name + ".plain"))
            try:
                protect_zip(plain, out_zip, password)
            finally:
                plain.unlink(missing_ok=True)
            print(f"ZIP (password-protected, ZipCrypto): {out_zip} ({out_zip.stat().st_size / 1e6:.1f} MB)")
        else:
            make_zip(package, out_zip)
            print(f"ZIP: {out_zip} ({out_zip.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
