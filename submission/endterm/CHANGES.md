# Team 9984 — updated test set, 9984_test_set.zip (test-set repair, 30 Nov 2026)

Mid-term feedback: "More name recordings, 17 is thin." Only Part 3 changed. Parts 1, 2 and 4 are byte-identical to the mid-term submission. The ZIP holds `part1/` to `part4/` at its root, the same layout as before, and is protected with the same password as our mid-term ZIP.

**Part 3 (`part3/`)**

- **Names: 17 → 50**, each with its own reference recording in `answers/name_recordings/` (50 WAVs, mono 16 kHz 16-bit, the same format as before). The original 17 names and recordings are kept unchanged.
  - 28 shared names are used once in a Hindi–English reply and once in a Tamil–English reply; one recording serves both scripts.
  - 11 Hindi-only names add aspirates, vocalic r and nukta (e.g. Dhruv, Rishabh, Chhavi, Megha, Zoya).
  - 11 Tamil-only names add ழ, ள, ண, ற and ன (e.g. Ezhil, Thenmozhi, Valli, Pandian, Vetri).
- **Every name is used exactly twice** across the 100 replies, instead of up to 8 times.
- **Only the name changed** in 67 replies (31 Hindi–English, 36 Tamil–English). Every other word, amount, date, time and ID, and every accepted reading, is unchanged. `accepted_readings_*.jsonl` changes only the name entity's `surface` and `name_recording_path`.
- **Fix:** `ta_004` had lost its name in an earlier edit while its answers still listed it. The name (மீரா) is restored to the reply text.
- Still 50 + 50 replies, each with at most 40 words and one name at the start.
