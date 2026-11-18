# Mid-term submission (submitted 12 November 2026)

This folder is the record of what was uploaded for the mid-term. **Do not edit or rebuild into it.** To check that the record can still be reproduced, build to a scratch folder and compare (see the bottom of this page).

## What was uploaded

`9984_Rime.zip` (105,627,722 bytes; SHA-256 `d808e89f0c05f2b4d80f0f64150af618754742e418850252d084243227b56a61`). The file is git-ignored because it is over GitHub's 100 MB limit, so it exists only on the machine that built it.

- **Name:** `<teamcode>_<companyname>.zip`, from the organisers' Discord instruction ([DC-34](../../docs/references/discord_clarifications.md#dc-34)). It replaces the guideline PDF's `<team_code>_midterm.zip`.
- **Password:** ZipCrypto, so Windows Explorer and the macOS Archive Utility open it without extra software. The password came from the submission portal guidelines and is deliberately not stored anywhere in this repository. File names inside the ZIP are visible without the password, which is true of every encrypted ZIP; reading any file needs it.
- **Contents:** exactly `report.pdf`, `results.csv` and `test_set.zip`. The inner `test_set.zip` is not encrypted.

| Item | Detail |
|---|---|
| `report.pdf` | Compiled from `source/report.tex` at version `2026-11-12p`. 6 pages of main content plus 1 page of references. SHA-256 `c6bb0f1f…e0163` |
| `results.csv` | 52 rows: baseline and current for every part. SHA-256 `b4b6592c…a789b` |
| `test_set.zip` | 378 files: `part1/inputs`; `part2/inputs/{sentences.csv, enrollment_clips/}` and `part2/answers/reference_recordings/`; `part3/inputs` and `part3/answers/{accepted_readings_hi.jsonl, accepted_readings_ta.jsonl, name_recordings/}`; `part4/inputs` and `part4/answers/clip_metadata.csv` |

## Folders

| Path | Purpose |
|---|---|
| `9984_midterm/` | The unzipped package, byte-identical to the uploaded ZIP's contents |
| `extra_files/` | Everything that must not be uploaded: per-part READMEs and internal notes, unused delivered files, the Part 4 clip-ID map (`part4/clip_id_map.csv`) and `BUILD_INFO.json` (the build's file hashes and findings) |
| `source/report.tex`, `source/report.pdf` | The report source and the PDF compiled from it on Overleaf |
| `source/results.csv` | The results sheet that the packager copies into the package. `tests/unit/test_results_template.py` checks it |
| `source/Midterm_Results_Runbook.md` | The runbook used to produce the results. It is historical, and some paths in it are from before this folder existed |

The test sets themselves stay under [`contributed/part_*`](../../contributed/). The packager reads them from there and renames folders and files only in its output.

## Reproducing the record

The raw Part 4 delivery is not in the repository because of its size. Unzip the team's `part_4_test_set.zip` (kept in the shared mid-term resources, not in Git) to a scratch folder and pass that folder with `--part4-source`.

```bash
python -B scripts/release/build_midterm_package.py --team-code 9984 \
    --out <scratch folder> --part4-source <Part 4 delivery with inputs/ and answers/> --final
diff -r <scratch folder>/9984_midterm submission/midterm/9984_midterm
```

On 18 November 2026 this rebuild from the current layout matched `9984_midterm/` and `extra_files/` exactly.
