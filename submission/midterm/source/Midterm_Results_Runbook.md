# Midterm results.csv: how to measure every row

This runbook gives the steps to produce every value in `contributed/results.csv` for the midterm submission (deadline 11:59 PM, 12 Nov 2026).

**Sources:**
- Clarified problem statement: `archived/extracted_text/clarified_assessment.txt`, cited as **PS l.N** (line number).
- Organiser clarifications: `docs/references/discord_clarifications.md`, cited as **DC-NN**.
- Execution spec: `docs/references/Track_1_Full_Execution_and_Team_Task_Spec.md`, cited as **Spec §N**.

**Systems as of 12 Nov 2026:**
- **Part 2 baseline:** public Indic Parler-TTS (`faa38664`), no adaptation → Seed-VC V2 (`257283f9`).
- **Part 2 current:** Indic Parler-TTS fine-tuned on the Balanced manifest (27,571 pairs) → the same Seed-VC.
- **Part 2 planned:** OmniVoice (`k2-fsa/OmniVoice` @`c5fdb5cc`), tested zero-shot, not yet the current system.

**Status on 12 Nov 2026.** Every row of `results.csv` is filled except Part 1 `voice` (the voice-gain numbers are awaited). The sections below stay as the procedure for re-measuring a row or replacing a proxy:
- Part 2 `naturalness` and `pronunciation` currently hold the UTMOS22 and 1 − CER proxies.
- Part 3 holds the team ratings divided by their maximum (facts ÷ 3, naturalness ÷ 2).
- Part 4 holds values on fewer items than the PS coverage thresholds.

---

## 0. Rules for every row

1. **What the midterm asks for.** Show that each baseline runs and give first numbers on the PS measures, using our own dev data. "Small and rough is fine." State the data and the item counts (DC-10, DC-05).
2. **Automatic measures.** Compute these exactly as the PS specifies: Whisper-large-v3 CER and WavLM-base-plus-sv similarity (DC-04).
3. **Listener measures.** Precision, CMOS and facts/names may use a small team listening check or an automatic proxy for now. The report must say which was used (DC-04).
4. **Extra metrics are welcome** alongside the PS measures (DC-04). Any extra name must be added to `EXTRA` in `tests/unit/test_results_template.py`.
5. **Same items for both systems.** Baseline and current run on the same items, with the same seed, enrollment, scorer and normalisation. Join the two systems' outputs by item ID, never by row position.
6. **Failures stay in the denominator.** An empty clip, a crash or a collapsed output counts as the worst score (CER ≥ 1, a fail, or the lowest rating). Never drop it.
7. **Never use contributed test-set material for development.** That covers our own Part 1 sentences, Part 2 speakers, Part 3 replies and Part 4 clips. Use dev material only (DC-03; PS l.193).
8. **Never tune on the numbers you report.** Choose thresholds and checkpoints on other data.
9. **How each row is written.** One number per row, as `track,part,language,system,measure,value,n_items`. `n_items` is the number of items actually scored, not the pool size. If a value is missing, leave both `value` and `n_items` empty. The test enforces this.
10. **Uncertainty.** Where you can, report a paired 95% bootstrap CI over items in the report (PS l.969). Use the snippet below:

```python
import random
def paired_ci(cur, base, n=10000, seed=0):   # per-item scores, same item order
    rnd = random.Random(seed)
    d = [c - b for c, b in zip(cur, base)]
    m = sorted(sum(rnd.choices(d, k=len(d))) / len(d) for _ in range(n))
    return sum(d) / len(d), m[int(.025 * n)], m[int(.975 * n)]
```

11. **Anonymity.** No institute name, team identifier or member names in any file, sheet or CSV cell.

**Shared CER definition (Parts 1–2).**
- Normalise the reference and hypothesis: Unicode NFC, lowercase, delete Unicode punctuation, collapse whitespace.
- CER = character edit distance ÷ reference length, including spaces.
- Average per-item CER. Do **not** clamp it.
- This matches `score_whisper_dev.py` and the Part 2 OmniVoice scorer.

---

## Priority before the deadline

| Order | Row(s) | Effort | Blocker |
|---|---|---|---|
| 1 | Part 3 `facts_and_names`, `mixed_language_reading` (baseline = `sarvam-m`) | GPU run plus about 2 h of listening | `sarvam-m` 24B needs about 14 GB at 4-bit |
| 2 | Part 1 `pipeline_precision` (current) | About 1 h of listening | None |
| 3 | Part 2 baseline rerun on the 160 items | Under 1 h of GPU | None |
| 4 | Part 2 `naturalness`, `pronunciation` | About 1 h of listening | Row 3 |
| 5 | Part 1 `voice` | Fine-tune plus listening | An OmniVoice checkpoint per manifest |
| 6 | Part 4 rows | Listening on 30+ clips per language | Two native listeners per language |

---

## Part 1 (language `mai`)

### `pipeline_precision`

- **Definition** (PS l.230–238; Spec §12.2): a listener passes a pair only if all three hold:
  - the text is exactly what is said;
  - the audio is clean;
  - the speech is Maithili, not Hindi. Mixed-in Hindi or English words are fine, and any accepted spelling counts.

  Pair score = share of listeners who pass it. Precision = mean pair score.
- **Systems:**
  - Baseline = the frozen baseline manifest (10,031 pairs).
  - Current = the Balanced manifest (27,571 pairs, sha `d64f7f33…`).
- **Steps:**
  1. **Draw the samples.** Draw 50 pairs from each manifest with the Appendix A selection (Spec §12.6):
     - `key = SHA256("<seed>|part1_baseline_pairs|<pair_id>")` for the baseline manifest;
     - `key = SHA256("<seed>|part1_pipeline_pairs|<pair_id>")` for the current manifest;
     - sort by the integer value of the key, break ties by ID bytes, and take the first 50.

     Pick any decimal seed and record it. Don't hand-pick and don't stratify by tier.
  2. **Build one blind sheet.** Shuffle the 100 pairs together. Give each an opaque `item_id` and record the audio path and transcript. Keep `key.csv` (`item_id → manifest, pair_id`) in a separate file the raters never see.
  3. **Rate.** One native Maithili rater (two is better) fills `words_ok`, `clean_ok` and `maithili_ok` (0/1), plus a `reason` for each fail: wrong words, Hindi, noisy, cut, other.
  4. **Score.** `pass = words_ok AND clean_ok AND maithili_ok`. Average the raters per pair, then average over pairs per manifest. Join to `key.csv` by `item_id`.
  5. **Write the rows.**
     - `1,1,mai,baseline,pipeline_precision,<p_base>,50`
     - `1,1,mai,current,pipeline_precision,<p_cur>,50`
     - Replace the Week‑1 0.58 with the new same-session baseline value, and mention the Week‑1 value in the report.
  6. **Report.** Give the reason counts per manifest (errors by category) and a CI. At n = 50 the CI is about ±14 points; at n = 100 per side it is about ±10.

### `voice`

- **Official definition** (PS l.241–257): blind CMOS against other teams, plus a voice-gain baseline. The voice-gain baseline is the same recipe trained on the baseline manifest, with the same steps, seed, checkpoint selection and inference settings.
- **Midterm version** (DC-09): train the planned recipe on the baseline manifest and report Whisper CER plus a quick listening check. A rough provisional recipe is fine.
- **Systems for the midterm.** Use the Plan A pair as a provisional recipe, as DC-09 allows. These checkpoints already exist.
  - Baseline voice = `P1_B_TTS`: Indic Parler fine-tuned on the **baseline** manifest (10,031 pairs), then Seed-VC.
  - Current voice = `P1_I_TTS`: the **same** recipe on the **Balanced** manifest (27,571 pairs), then the same Seed-VC.
  - Seed-VC is required because the official voice test uses a cloned voice (PS l.241–245, l.274).
- **Conditions for using Plan A:**
  1. **Match the step count if you can.** `P1_B_TTS` ran 1,254 steps and `P1_I_TTS` ran 3,447, but the PS requires the same training steps. If a `P1_I_TTS` checkpoint from about step 1,254 was saved, use it. Otherwise state in the report that data and steps are confounded.
  2. **Say in the report that the recipe is provisional.** The Part 2 current system is OmniVoice. Under DC-09, the final voice-gain baseline must use the final system's recipe, so this pair is replaced by OmniVoice fine-tuned on each manifest at the same step count before the freeze.
  3. **Keep Seed-VC settings identical for both voices.** Use the Week‑1 settings: offline v1, 25 diffusion steps, CFG 0.7, length 1.0, FP16, no F0.
- **Reference arm (recommended, same sheet):** OmniVoice zero-shot (`c5fdb5cc`) on the same 20 sentences and enrollment.
  - Its pretraining already includes 131.37 h of Maithili (paper arXiv:2604.00688, Table 11; Vaani not among its sources). That is allowed because the checkpoint predates the problem statement (PS l.160–162).
  - It is **not** a `voice` row, because it uses no Part 1 data. Report it in the report as the bar that the fine-tuned voices must beat.
  - Shuffle its 20 clips into the same blind sheet, giving 60 clips.
- **Final (end-term) systems:** OmniVoice fine-tuned on each manifest with one recipe at an identical step count. The LoRA run on the baseline manifest overfit after about 2k steps, so choose the step count on a held-out Maithili dev loss.
- **Steps:**
  1. **Pick 20 Maithili dev sentences.** They must not come from our contributed `part1/inputs/sentences.csv` (Spec P1-10).
  2. **Pick one enrollment speaker** from `part2_dev_open_v1` (Hindi, Tamil or English), not one of our contributed speakers.
  3. **Generate.** Run the 20 sentences through both checkpoints with the same seed and settings, giving 40 clips.
  4. **Blind sheet.** Shuffle and use opaque IDs, with the key file kept separately. A native Maithili rater marks for each clip `intelligible` (0/1) and `same_speaker` (0/1, after hearing the enrollment). Optionally, also rate each matched pair on CMOS (−3 to +3) for current vs baseline, with the order randomised and the sign corrected afterwards.
  5. **Score.** `pass = intelligible AND same_speaker`; `voice` = mean pass over the 20 sentences. A collapsed or empty clip counts as a fail.
  6. **Write the rows.** `1,1,mai,baseline,voice,<v_base>,20` and `1,1,mai,current,voice,<v_cur>,20`. Say in the report that this is a team pass-rate proxy, not CMOS. Give gain = current − baseline with a paired CI, and the mean CMOS.
- **Don't substitute zero-shot OmniVoice for the current voice.** It doesn't use our Part 1 data, so it isn't the voice-gain comparison. If the Plan A pair can't be run in time, leave `voice` empty; the report already marks it pending.

### `voice_whisper_cer_proxy` (extra)

- **What it is:** auto-language Whisper-large-v3 CER on the same 40 clips as `voice`. Whisper has no Maithili token, so this is a disclosed proxy (Spec P1-10 step 5).
- **Steps:**
  1. Transcribe each clip with Whisper-large-v3: language **not** forced, greedy decoding, 1 beam.
  2. Compute the shared CER against the sentence text.
  3. Write `voice_whisper_cer_proxy` for both systems with `n_items = 20`. This replaces the Week‑1 0.928 (n = 5).

### `retained_hours` (extra) — already filled

- **What it is:** the sum of clip durations in each manifest, with `n_items` = the number of pairs.
- **Current values:** baseline 18.44 h (10,031 pairs); current 44.26 h (27,571 pairs).
- **To recompute:** sum `duration` over the manifest rows after the freeze step (Spec P1 freeze). Use the frozen manifests only.

---

## Part 2 (languages `hi`, `ta`, `en`)

**Dev set for all four measures:** `part2_dev_open_v1`, manifest sha `ca549ce1…`.
- 160 items: 60 hi, 50 ta, 50 en.
- 8 speakers, each cloned only into languages other than the enrollment language.
- 30 distinct sentences.

**Systems:**
- Baseline = zero-shot Parler (`faa38664`) + Seed-VC (`257283f9`), with the Week‑1 settings: Seed-VC offline v1, 25 diffusion steps, CFG 0.7, length 1.0, FP16, no F0.
- Current = OmniVoice zero-shot (`c5fdb5cc`), default settings, enrollment transcript from Whisper-large-v3.

**Step 0 (blocking).** The baseline rows currently hold the Week‑1 numbers from 3 FLEURS clips per language. Run the baseline on **all 160 items** with the **same** scorer (`score_p2dev.py`, sha `2a1f8d55…`) and overwrite them. Commit `score_p2dev.py` and `impostor_check.py` to the repo before quoting any number. The OmniVoice report requires this.

### `speaker_similarity`

- **Definition** (PS l.319–323; Spec §12.3): mean cosine between the enrollment clip and the output, using `microsoft/wavlm-base-plus-sv` @`feb593a6`, per target language.
- **Steps:**
  1. Resample both clips to 16 kHz.
  2. Take the x-vector embeddings, L2-normalise them, and compute the cosine per item.
  3. Average per target language.
- **Value written:** the raw mean cosine. Also give the reference value in the report: each speaker's own held-out real clips against their enrollment (0.971 hi, 0.980 ta, 0.976 en). Also give `ratio = clip01(own / reference)`. Never write the ratio into the `speaker_similarity` row; the report explains this convention.
- **Rows:** `1,2,<lang>,<system>,speaker_similarity,<mean>,<items>`, with 60 / 50 / 50 items.

### `intelligibility`

- **Definition** (PS l.324–327): mean Whisper-large-v3 CER (@`06f233fe`), target language **forced** (`hi`, `ta` or `en`), greedy decoding, using the shared CER definition. The PS ratio is `clip01((1 − CER_sys) / (1 − CER_real))`.
- **Value written:** the raw mean CER (lower is better), as with the existing rows.
- **Report:** give the real-recording CER (0.132 hi, 0.119 ta, 0.032 en from the reference pool). Note that the pool uses different sentences and speakers, so the ratio isn't meaningful yet. Also disclose any ASR token-cap hits.

### `naturalness` and `pronunciation`

- **Official definition** (PS l.328–336): blind CMOS by organiser listeners against other teams. Here, a team listening check is allowed (DC-04, DC-10).
- **Steps:**
  1. Take 10 items per language: 30 matched pairs, the same item IDs from both systems.
  2. Build a blind sheet. For each pair, play A and B in random order, with a key file kept separately.
  3. Have a native listener per language (or a fluent Indian-English speaker for `en`) give two separate 1–5 ratings for each clip:
     - **naturalness:** sounds like a real person;
     - **pronunciation:** sounds like a native speaker of that language.
  4. Value = mean rating per system per language, with `n_items = 10`.
  5. In the report, also give CMOS = mean(current − baseline) with a paired CI, and say it is a team proxy.
- **Automatic fallback** (if no listener is available): UTMOS22-strong as the naturalness proxy, at 16 kHz on the same items. Name it in the report. Don't use Whisper CER as the pronunciation value, because it duplicates `intelligibility`. Leave `pronunciation` empty instead.

---

## Part 3 (languages `hi-en`, `ta-en`)

> **Lead-part warning (PS l.358–362):** the Part 3 contribution must be **learned**, meaning weights the team trains or fine-tunes. Rules, lookup tables and prompting alone do not count, and a pretrained IndicXlit is not team-trained. The current three-pass reader is rules + lookups + pretrained IndicXlit, so it can be reported as the "current" system but is not yet a valid contribution. The report says so in §4.1.

**Systems** (PS l.364–370; Spec P3-02):
- **Baseline** = `sarvamai/sarvam-m` @`01534a53c46f2788e392dbb3d994e0fa8f04d3fd`, 4-bit or higher, local inference (not an API):
  - the Appendix C prompt **copied exactly**, with only `{reply}` substituted;
  - one user message, no system message;
  - the pinned chat template, with `enable_thinking` off.

  Its output text is read by the Part 2 voice (now OmniVoice zero-shot). The "Sarvam production normalisation pipeline" used in the team's 11 Nov report is **not** this baseline unless it is exactly the setup above.
- **Current** = our reader's output text, read by the **same** voice, speaker, seed and settings.

**Dev data:**
- 50 hi-en + 50 ta-en dev replies (`devset_hi_part3.jsonl`, `devset_ta_part3.jsonl`), not our contributed replies.
- For every amount, date, time and ID, list all accepted readings under Appendix B.
- For every name, record a reference pronunciation with consent.

**Voice for both systems:** one enrollment speaker from `part2_dev_open_v1`.

### `facts_and_names`

- **Definition** (PS l.421–429; Spec §12.4):
  - For each amount, date, time and ID, the listener writes the words they heard, in any script and without converting to digits. It is correct if it has the same words in the same order as an accepted reading; script, spelling, spacing and punctuation are ignored. An unlisted reading that follows Appendix B also counts; mark it as unlisted.
  - For each name, the listener plays the reference recording and answers whether the reply said it the same way.
  - Listener score for a reply = correct items ÷ facts and names in the reply. Reply score = mean over listeners. Measure = mean over replies.
- **Steps:**
  1. Synthesize all 100 replies with both systems, giving 200 clips. Shuffle them per language pair into a blind sheet with a hidden key.
  2. For each clip, the sheet lists the fact slots (e.g. "amount 1", "date 1", "name 1") **without** the expected reading.
  3. Two native listeners per language pair (hi-en, ta-en) fill in the heard words and a yes/no for each name.
  4. Grade each slot against the accepted-readings list after normalising script, spelling, spacing and punctuation. Keep a column for unlisted-but-valid readings.
  5. Compute the per-reply score, average over listeners, then average over replies, per language pair and system.
  6. Write the rows. `n_items` = the number of replies, usually 50.
- **ASR proxy (allowed by DC-10) if listeners are short:**
  1. Run Whisper-large-v3 forced to `hi` or `ta`.
  2. Check whether any accepted reading appears in the transcript after transliterating both into one script.
  3. Names can't be graded this way; mark them ungraded.
  4. State "ASR proxy" in the report.

### `mixed_language_reading`

- **Definition** (PS l.430–440). For each reply, a listener answers three yes/no questions:
  1. **Right language:** every word said with the sounds of its own language, and English words as an Indian English speaker says them.
  2. **Same person:** no change of speaker or quality jump at any switch.
  3. **Natural:** sounds like a fluent bilingual speaker, with no odd pauses, wrong stress or flat reading.

  Pass = all three are yes. Reply score = share of listeners who pass it. Measure = mean over replies.
- **Steps:** use the same clips and listeners as `facts_and_names`, adding three columns to the sheet. Score and write the rows the same way.

### `facts_team_text_rating`, `naturalness_team_text_rating` (extras) — already filled for `ta-en`

- **What they are:** text-level team ratings from the 11 Nov Part 3 report. Two annotators rated each **output text**:
  - facts 0–3 (abbreviations, IDs, loanwords and Tamil words rendered correctly);
  - naturalness 0–2 (how it would sound spoken).

  They are averaged per sentence over 50 Tamil–English replies.
- **For hi-en:** repeat the same rubric on 50 Hindi–English replies with both systems and write both rows. Disclose that the rules were developed on the rated sentences, so these are not held-out estimates.

---

## Part 4 (languages `hi`, `ta`): evaluator measures

**Systems** (DC-10; Spec P4-01):
- **Baseline** = the public evaluator:
  - UTMOS22-strong for naturalness;
  - Whisper-large-v3 CER as the pronunciation proxy;
  - WavLM-base-plus-sv cosine for speaker similarity;
  - an ASR word adapter for minimal pairs (free ASR decoding, then compare with the two candidate words, with an `unclear` rule).
- **Current** = our developed evaluator.

Both must produce the **output contract** (PS l.482–485): `clip_id,criterion,score`, plus `predicted_word` (the actual word or `unclear`) for minimal-pair items.

**Dev data:**
- A set of Hindi and Tamil clips **separate from our contributed Part 4 set**: several TTS systems plus human recordings, ≤ 20 s each.
- The same texts rendered by different systems, so ranking pairs exist.
- A reference recording for **every** clip (DC-26).
- At least 10 minimal-pair items per language.

Suggested size: 18 texts × 4 sources = 72 clips per language.

**Labels** (PS l.491–500):
- Two native listeners per language, working independently.
- Each rates every clip 1–5 on `naturalness`, `pronunciation` and `speaker_similarity`. Speaker similarity is rated after hearing the reference.
- For minimal-pair clips, each listener first writes the word they heard (`target_word`, `contrast` or `unclear`), **before** seeing the text (DC-28).
- Store the files as `ratings.csv` (`clip_id,criterion,rater_id,rating`) and `heard_words.csv` (`clip_id,rater_id,heard_word`).
- Freeze both evaluators **before** anyone looks at the ratings.

### `agreement_with_listeners`

- **Definition** (PS l.509–515; Spec §12.5; DC-27).
- **Steps:**
  1. For each language and criterion, keep only the clips where the two ratings differ by at most 1.
  2. Require at least 30 usable clips, variation in each listener's ratings, and variation in the mean rating. Otherwise that cell is not computable; record that.
  3. ρ = Spearman (average ranks for ties) between the evaluator score and the mean human rating. A constant prediction vector scores 0.
  4. Human reference = Spearman between listener 1 and listener 2 on the same clips.
  5. **Value written:** the mean ρ over the three criteria for that language. `n_items` = number of clips rated in that language.
- **Report:** per-criterion ρ, the human reference, and the normalised ratio `clip(ρ / reference, 0, 1)`.

### `word_identification`

- **Definition** (PS l.516–518):
  - Keep minimal-pair items where both listeners gave the same `heard_word`, including `unclear`.
  - Accuracy = share where `predicted_word` equals the agreed word.
  - An invalid label counts as wrong; never output the column names `target_word` or `contrast`.
- **Coverage:** at least 10 agreed items per language (PS l.534).
- **Value:** the accuracy. `n_items` = the number of agreed items.

### `pairwise_ranking`

- **Definition** (PS l.519–524):
  - For naturalness and speaker similarity separately, form every unordered pair with the same `text_id` and language and different `system_id`, where **both** listeners strictly prefer the same clip.
  - Speaker-similarity pairs must share the same reference.
  - Accuracy = share where the evaluator orders the pair the same way; a predicted tie is wrong.
  - Average the two criteria.
- **Coverage:** at least 10 usable pairs per criterion (PS l.535).
- **Value:** the mean of the two accuracies. `n_items` = usable pairs summed over both criteria.

### What we already have (not results.csv-eligible)

The 11 Nov mixed-corpus run (30 clips; one public rating per clip from MANGO / SpeechArena) gives:
- naturalness ρ: baseline −0.24 / 0.36 (hi / ta), current −0.27 / 0.54;
- equal mean of the six ρ: 0.256 → 0.281.

It has no two-listener filter, no human reference, no minimal pairs and no same-text pairs, so it stays in the report as "dev" evidence. Part 4 rows in results.csv stay empty until the labels above exist; `test_part4_rows_held_until_listener_ratings` enforces this. Remove that test when you fill the rows.

---

## After filling

1. Run `python -B -m unittest tests.unit.test_results_template`. It checks the header, the allowed names, paired `value`/`n_items`, numeric values and anonymity.
2. Update the matching rows of the results table in `contributed/report.html` §3, and remove the corresponding `class="pending"` items.
3. Rebuild and re-check the package: `python -B scripts/release/build_midterm_package.py --team-code <code>`.
4. Keep the per-item CSVs, sheets, key files and model hashes as evidence for the final `evaluation.zip`.
