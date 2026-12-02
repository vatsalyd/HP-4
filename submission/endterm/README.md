# End-term work

## Test-set repair (DC-36): accepted, replaces the mid-term set

The organisers accept a repaired contributed test set as the **full test-set ZIP**, posted in our Discord thread with a short changelog ([DC-36](../../docs/references/discord_clarifications.md#dc-36)). Our mid-term feedback asked for more Part 3 name recordings. We posted `9984_test_set.zip` on 30 Nov 2026, and the organisers confirmed that **it replaces our mid-term set**, and that the ZIP name and the mid-term password are fine ([DC-37](../../docs/references/discord_clarifications.md#dc-37)). This is now our official, frozen contributed test set: do not edit it or rebuild over it.

| Item | Purpose |
|---|---|
| `9984_test_set/` | The full updated test set: `part1/` to `part4/` and nothing else. Parts 1, 2 and 4 are byte-identical to the mid-term submission; Part 3 is v5 (50 names, 50 recordings) |
| `9984_test_set.zip` | That folder zipped (`part1/` to `part4/` at the root), protected with the mid-term ZIP's password (ZipCrypto, deflated). Git-ignored; about 106 MB, so post it as a download link that opens without signing in |
| `CHANGES.md` | The short changelog to post with the ZIP |

The password is never written into this repository. Pass it to the build through an environment variable.

### Verifying it

Do not rebuild into `submission/endterm/`. To check the record, rebuild to a scratch folder and compare; the ZIP is written only if no check FAILs or is PENDING:

```bash
python -B scripts/release/build_midterm_package.py --team-code 9984 --out <scratch> \
    --part4-source <unzipped part_4_test_set.zip> --final \
    --test-set-zip <scratch> --password-env <VAR holding the password>
diff -r <scratch>/9984_midterm/test_set submission/endterm/9984_test_set
```

Encrypted ZIPs differ in bytes from run to run, so compare the folder, or the extracted ZIP contents, not the ZIP hash. The name list and recording status live in `contributed/part_3/internal/names_to_record.csv`; the tests check that it agrees with the WAVs, the replies and the answers.

## End-term submission

Part 1 freeze materials are compiled here under `part1/`, [freeze.txt](freeze.txt), and [freeze_part1.txt](freeze_part1.txt), aligned with [freeze_template.txt](freeze_template.txt), [submission/README.md](../README.md), and the End-Term Submission Guidelines.

- **Part 1 manifests (`part1/`):**
  - `pipeline_manifest.csv` (`582b22a2299322ef2018ca098bee076ede01213313641097b51fbfae3390cd57`, 22,555 pairs, 37.05 h)
  - `baseline_pipeline_manifest.csv` (`271fdc8a630b9fd8b3a90a30622ab00ff51279d68cdee39ce5224909b6629c36`, 10,031 pairs, 18.44 h)
- **Freeze documents:**
  - [freeze.txt](freeze.txt) — team Track 1 freeze following [freeze_template.txt](freeze_template.txt) (Parts 1, 2 and 4, Sections 1–3 and the fixed scoring tools filled; Part 3 still pending)
  - [freeze_part1.txt](freeze_part1.txt) — Part 1 standalone freeze extract (no pending Part 2/3/4 placeholders)
- **Part 1 voice scripts:** the Part 1 voice outputs were generated with `scripts/inference/omnivoice_anchor_probe_p1.py` and `scripts/evaluation/build_probe_items_p1.py`, byte-identical copies of the versions frozen for Part 1. The unsuffixed paths hold the later Part 2 versions.
- **End-term package format:** `9984_endterm.zip` (`report.pdf` <= 8 pages double-column + <= 4 pages appendix, `code.zip`, `outputs.zip` matching `outputs_hash.txt`, `evaluation.zip`, `data_manifest.csv`, `demo.mp4`, `summary.md`), using team code `9984` only.


No end-term submission guidelines have been supplied yet. The mid-term guidelines (§1.1) say the end-term report uses **double-column conference format**. Do not assume the mid-term layout, file names or ZIP name carry over; record any organiser instruction in [discord_clarifications.md](../../docs/references/discord_clarifications.md) first. The mid-term report's revised plan (Table 3 of [the submitted report](../midterm/9984_midterm/report.pdf)) is the starting point; [AGENTS.md](../../AGENTS.md) summarises it.
