# Part 1 contributed test set

This folder holds our midterm `test_set.zip` contribution for Part 1. Only `inputs/sentences.csv` is packaged into `test_set.zip`; everything else here is internal provenance and never goes into the submission.

Rules come from [docs/references/midterm_submission_checklist.md](../../docs/references/midterm_submission_checklist.md) §5, the Rime midterm submission guidelines PDF, and [DC-24](../../docs/references/discord_clarifications.md#dc-24) (Ankit's confirmed Discord answer on names/dates/times/amounts in Part 1 sentences). Read all three before changing `inputs/sentences.csv`.

Key DC-24 points that override naive readings of the PDF:

- **Numbers are spelled as Maithili words in Devanagari — not digits or symbols** (so `२५` and `25` are both forbidden; use `पच्चीस`). This is the format rule that lets every team read the same words.
- Names, dates, times and amounts are allowed if the sentence still reads as an everyday 5–20 word sentence.
- IDs such as PNR or UPI IDs are **excluded** — they do not fit everyday sentences. We also exclude phone numbers (any run of ≥5 digits) under the same reasoning.
- Part 1 tests the chosen language; Part 3 is where readings of numbers and IDs are tested.

## Draft status — native-speaker review required before packaging

`inputs/sentences.csv` was seeded by Claude. It respects every structural rule we test for (count, IDs, 5–20 words, Devanagari + Latin only, no IIT identifier, no obvious Vaani overlap), but its **Maithili grammar, idiom, register and script choices have not been validated by a native Maithili speaker**. Treat it as a scaffolding draft. Before packaging into `test_set.zip`:

- A native Maithili speaker on the team must read every sentence and fix anything that sounds wrong, is actually Hindi, is ungrammatical Maithili, or is unidiomatic.
- Replace any sentence that cannot be rescued; keep the same `sentence_id` so downstream consumers do not shift.
- Re-run `python -B -m unittest tests.unit.test_part1_test_set` after every edit batch.
- Do a final anonymity sweep (grep for `IIT`, institute names, personal real names, roll numbers, email domains).

Do not submit the draft unreviewed. The contributed-test-sets criterion is 5 pts of the midterm and is judged on whether the set is correct and covers hard cases — ungrammatical Maithili would lose both.

## Structural rules we enforce

Tested in `tests/unit/test_part1_test_set.py`. Any change to `inputs/sentences.csv` must keep every bullet passing:

- UTF-8, exactly two columns in order: `sentence_id`, `text`.
- Exactly 100 data rows plus one header row.
- `sentence_id` values are unique, stable, and match the fixed `mai-\d{3}` pattern.
- Each `text` has **5 to 20 words inclusive**, where a word is a maximal run of non-whitespace separated by whitespace. Punctuation attached to a token does not add a word. Hyphenated compounds (e.g. `आइ-काल्हि`) count as one word.
- `text` characters come from an allowlist: Devanagari block (`ऀ`–`ॿ`), ASCII Latin letters, common punctuation `.,!?;:'"-–—()[]{}` and whitespace, plus the Devanagari danda `।`. No other scripts (no Bengali, Tamil, Gurmukhi, Chinese, emoji, etc.).
- `text` contains **no digits** (neither `0-9` nor `०-९`): numbers are spelled as Maithili words per DC-24.
- `text` contains **no run of ≥ 5 digit characters**: belt-and-braces against PNR/UPI/phone-style IDs sneaking back if the digit rule ever regresses.
- `text` contains no team-identifying substrings: case-insensitive `iit`, `9984`, any member's registered real name once we populate that list, `anthropic`, `claude`.
- `text` is not duplicated verbatim across rows.
- `text` is not drawn from the frozen Vaani source. We check this by audio/transcript hash overlap once the Part 1 source inventory is built on SSH; see `Vaani overlap check` below.

## Edge-case coverage plan

The ASR baseline we evaluate on this set has to handle the following at test time. The draft distributes 100 rows across categories so the native reviewer preserves this spread when editing:

| Rows | Category | Why it matters at evaluation |
|---|---|---|
| 001–035 | Pure Maithili, Devanagari only, everyday life (village, family, weather, food — includes a cooking-specific row `mai-033` and a health/doctor row `mai-034`) | Floor: the model must handle the basic language before anything else |
| 036–050 | Numerical amounts and quantities **spelled as Devanagari words** per DC-24 (`पच्चीस टाका`, `पाँच साल`, `डेढ़ सौ किलोमीटर`, `दू हजार क्विंटल`) | Lexical coverage of Maithili cardinals and compound numerals; the normalisation path is tested in Part 3, not here |
| 051–060 | Dates, times, weekdays, festivals as words (`पच्चीस दिसम्बर`, `साढ़े सात बजे`, `पन्द्रह अगस्त`, Chhath, Sama-Chakeva, Jur-Shital) | Maithili month/time vocabulary; festival vocabulary rarely in Hindi training data |
| 061–075 | Code-mixed Maithili + English in Latin script (`laptop`, `WhatsApp`, `Wi-Fi`, `password`, `COVID`, `software engineer`) | Script-switch handling; English token boundary detection; Hindi/unknown-language rejection must not reject these |
| 076–085 | Named entities (Maithili person names, Mithila places and rivers — Darbhanga, Madhubani, Sahrasa, Kosi, Kamala, Vidyapati) | Proper-noun robustness; region-specific NE coverage |
| 086–095 | Questions and imperatives (sentence-final `?`, imperative verb forms) | Intonation/punctuation variation; word-order variation |
| 096–100 | Exclamations and fillers (`बाप रे`, `वाह`, `अरे`, `ओह`, `हे भगवान्`) | Prosody and emotional speech; short utterances |

Length spread is intentional: short sentences (5–6 words) sit mostly in the greetings/questions/exclamations rows, long sentences (16–20 words) in the compound/narrative rows. Do not collapse the distribution; the judges score on coverage of hard cases.

**Numbers coverage note:** DC-24 means the ASR evaluation at midterm will not exercise ITN or digit-token handling on these sentences — only Maithili cardinal and compound-number vocabulary (`एक`, `दू`, `तीन`, `चारि`, `पाँच`, `छह`, `सात`, `आठ`, `नौ`, `दस`, `बारह`, `पन्द्रह`, `पच्चीस`, `तीस`, `पैंतालीस`, `साठि`, `सौ`, `डेढ़ सौ`, `हजार`, `साढ़े सात`). Digit-token/ITN handling is a Part 3 concern.

## Anonymity sweep

Required by the checklist §4 and §11. Before packaging `test_set.zip`:

- `rg -ni 'iit|9984|anthropic|claude' contributed/part_1/inputs/` → must return nothing.
- No team member's real name appears in `text`. Personas used in sentences (राम काका, सीता दीदी, कृष्ण बाबू, etc.) are generic Maithili names and not members of this team — confirm with the team roster.
- The CSV filename and column names contain no IIT identifier.
- No hidden Unicode (zero-width joiners, BOM, direction overrides) in `text`.

## Provenance ledger

Per checklist §9, this ledger is internal and never submitted.

| Field | Value |
|---|---|
| Set | Part 1 Maithili sentences (`mai`) for midterm `test_set.zip` |
| Count | 100 |
| Originated by | Claude draft, 2026-11-06, requires native-speaker review before submission |
| Source | Originated for this submission. Not drawn from Vaani, Common Voice, AI4Bharat corpora, Wikipedia or any other public text. |
| Used in training | No. Must never enter `data/raw/`, `data/processed/`, `runs/`, any training manifest, or any ASR fine-tune/pretrain. |
| Shared with other teams | No. |
| Consent | Not applicable (text-only, no human recordings). Appendix D consent is a Parts 2/3/4 concern. |

## Vaani overlap check (to run once SSH source inventory is available)

The checklist says sentences must not come from Vaani. We cannot grep the Vaani transcripts from the local environment because the raw Parquet shards live on SSH. After Part 1 source preparation has produced `data/manifests/source_inventory.csv` on SSH:

```bash
python -c "
import csv, pathlib
vaani = {r['original_transcript'].strip() for r in csv.DictReader(open('data/manifests/source_inventory.csv', encoding='utf-8'))}
ours  = [r for r in csv.DictReader(open('contributed/part_1/inputs/sentences.csv', encoding='utf-8'))]
dupes = [r['sentence_id'] for r in ours if r['text'].strip() in vaani]
print('Vaani overlap rows:', dupes)
"
```

Zero overlap is a hard gate. Any match must be rewritten by the native reviewer.

## Packaging

When ready to submit:

1. Native-speaker review complete; all unit tests pass.
2. Anonymity sweep clean.
3. Vaani overlap check: zero matches.
4. Copy `inputs/sentences.csv` into the staging `test_set.zip/part1/inputs/sentences.csv` — do **not** copy this `README.md` or any other file in `contributed/part_1/` into the ZIP.
5. The outer `<team_code>_midterm.zip` must contain exactly `report.pdf`, `results.csv`, `test_set.zip`. Use the registered team code, not `IIT_9984`.
