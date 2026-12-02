# Instructions for coding agents

These instructions apply to the whole repository. This is **Rime Track 1**, team **IIT_9984**, Part 1 language **Maithili**, lead research **Part 3**. `IIT_9984` is an internal label: anything submitted uses the registered team code **`9984`** only and must never reveal the institute (see [submission/README.md](submission/README.md)).

## Read the reference documents before working

Use [docs/references/README.md](docs/references/README.md) to find the sources. Read the sections relevant to the assigned task in:

1. [Track_1_Full_Execution_and_Team_Task_Spec.md](docs/references/Track_1_Full_Execution_and_Team_Task_Spec.md): the required architecture, task sequence, interfaces, comparisons and acceptance gates.
2. [The clarified PS](docs/references/InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf): official task, data, scoring and deliverable rules.
3. [discord_clarifications.md](docs/references/discord_clarifications.md): organiser messages supplied by the user, with provenance and chronology. Confirmed later answers may clarify earlier rules; unanswered participant questions are not rules.
4. [The Track 1 Q&A](docs/references/Rime%20Lab%20Doubt%20Session_%20Track%201%20Q%26A.pdf): supporting answers where consistent with the revised PS and later confirmed clarifications.

For the **current state of the project** (what runs, what was measured, what failed and what comes next), the source of truth is the submitted mid-term report, [submission/midterm/9984_midterm/report.pdf](submission/midterm/9984_midterm/report.pdf), summarised in [State after the mid-term](#state-after-the-mid-term) below. Where it differs from the execution spec's original plan, the report records what was actually built and measured. The spec still governs task structure, interfaces and gates.

Use current references rather than archived plans. Do not infer missing scores, eligibility, dates, permissions or scientific results. Distinguish official requirements, our implementation decisions and untested hypotheses. If references conflict, identify the exact conflict and seek user direction for dependent work; continue independent work.

## Never alter the frozen baseline

**Treat existing files in `baselines/` as read-only.** Never edit, move, delete, overwrite, reformat or regenerate them. This includes source code, notebooks, tests, dependencies, manifests, model receipts, CSVs, human reviews, audio, submitted Markdown/PDF, ZIPs and preservation inventories.

**User-authorised transfer exception:** original baseline files recovered from SSH may be copied into a fresh, uniquely named directory under `baselines/week1/recovered_from_ssh/`. Preserve their exact bytes and verify source hashes. This permits new file transfers and their directory structure only; it does not permit editing existing files, replacing submissions, updating preservation hashes, or writing locally generated reports/README files inside `baselines/`. Put local transfer reports under `evaluation/dev/ssh_import_reports/`. Never overwrite a prior recovery folder.

- Read baseline artifacts for reference; implement improvements in the active workspace.
- Never run a baseline command that writes outputs or installs an environment into `baselines/`. Run experiments in `runs/`, `data/` or another new active location.
- Do not rename or replace a baseline file to make a test pass. If it is missing, report the missing evidence and use the SSH backup instructions.
- Preserve frozen bytes in Git: keep the `baselines/** -text` attribute. Do not normalize its line endings or introduce filters for these files.
- Run preservation checks before and after changes. A baseline hash difference is a release blocker, not a result to update in the inventory.
- A task requiring a baseline modification conflicts with these instructions. Stop that dependent action and explain the conflict to the user.

## Follow the architecture and assigned task

**Do not change the architecture.** Work according to [the execution spec](docs/references/Track_1_Full_Execution_and_Team_Task_Spec.md), one assigned task at a time. Do not swap models, routes, component responsibilities, training populations, baseline definitions or evaluation measures without an explicit user instruction approving that change. Proposed experimental options already described in the spec may be implemented only within the assigned scope and their stated controls.

**Part 1 path as built and reported at the mid-term:** original Vaani preservation → resample → pyannote voice-activity detection → IndicConformer encoder with RNN-T decoder → deterministic text cleanup (strip Vaani annotation tags such as `[UNK]`/`[NOISE]`/`[MUSIC]`/`[LAUGHTER]`/`[SILENCE]` and inline annotation brackets, normalise whitespace and Unicode NFC, canonicalise punctuation and digits) → gates (RESPIN Maithili-minus-Hindi KenLM score ΔL ≥ 0.4, 2.5–15 s, 6–20 characters/s, clipping ≤ 0.1%) → second recogniser (public Maithili w2v-BERT 2.0) → tiering into the Balanced manifest.

The spec's original plan put DeepFilterNet before VAD, promoted only after a passed paired check on the 100 calibration clips, and used KenLM filtering. Both were tested and **rejected on measurement**:
- DeepFilterNet deleted real speech: 34 empty transcripts against 11, on 9,978 paired clips.
- A KenLM trained on Vaani text leaked (it kept 84% of its own sentences against 73% of unseen text) and favoured Hindi.

Do not reintroduce either without a new controlled measurement and user approval.

Keep the other 100 audit clips sealed during tuning. The prescribed baseline bypasses DFN and VAD and retains original audio. Whisper is a diagnostic/prescribed ASR scorer; it is not the learned text reader. Preserve the P1 matched data-only control and the pre-P3 voice checkpoint distinction. Dev reservations must propagate through parent `source_id` and `source_sha256` ancestry, so that no derivative of a reserved parent (for example a DFN output, or the VAD children of that output) can enter training.

Downstream:
- **Part 2:** currently Indic Parler TTS → Seed-VC. The planned move is to OmniVoice on its own, with no Seed-VC stage.
- **Part 3:** the learned reader.
- **Part 4:** the evaluator.

**Code location matters.** Much of the reported Part 1–4 work ran on the team server, and its code is **not yet in this repository**. Run 2 selection scripts, the Part 2 scorers (`score_p2dev.py`, `impostor_check.py`) and the Part 3 and Part 4 pipelines are examples. This repository implements:
- Part 1 source preparation (P1-01) and the review pack / dev reselection (P1-02).
- The Part 2 dev-set builders (`src/rime/part2_voice/dev_set*.py`).
- The mid-term packager (`src/rime/pipeline/midterm_package.py`).
- The Part 3 Labeller_v4 data build and trainer (`src/rime/part3_reader/labeller/`, ported from the HP4 workspace; runbook [docs/Part_3_Labeller_Cluster_SSH.md](docs/Part_3_Labeller_Cluster_SSH.md)). Labeller_v4 replaces the fine-tuned MixLID of report Table 3 as the H3b token tagger (user approval, 2 December 2026). First trained on 2 December 2026 on the cluster (200 Hinglish + 200 Tanglish replies; run record [configs/part3_reader/labeller_v4_run_200.json](configs/part3_reader/labeller_v4_run_200.json)). This is after the 30 November freeze, so it is not part of the frozen system. Its validation accuracy is on its own synthetic split and is not an H3b result. The IndicXlit CT2 model and reranker used for Devanagari gold pairs are not here. Gold pairs: `scripts/data/gold_labels_finetuned_v4.py`.

When server code is brought in, commit it with tests before its numbers are cited again. Never describe a scaffold as implemented.

Do not fill every empty scaffold, implement future tasks or install speculative dependencies. The empty folders are intentional. Before coding, identify the task ID, inputs, output artifacts, dependencies, downstream consumer and completion gate. Keep new work in the appropriate `src/rime/`, `configs/`, `scripts/`, `environments/` and `tests/` locations described in [Structure_and_Integration.md](docs/Structure_and_Integration.md).

## State after the mid-term

Source: [the submitted mid-term report](submission/midterm/9984_midterm/report.pdf) (version `2026-11-12p`, submitted 12 November 2026) and its [results sheet](submission/midterm/9984_midterm/results.csv). These are **development measurements on our own data, not official scores**. Several are team proxies, labelled as such. Quote them with their item counts and caveats, and never present a proxy as the PS measure.

### Systems: baseline, current, planned

| Part | Baseline (runs) | Current (mid-term) | Planned next |
|---|---|---|---|
| 1 | PS seven-step manifest: 10,031 pairs, 18.44 h (`271fdc8a`). Voice-gain baseline: same TTS recipe trained on it | Balanced manifest: 27,571 pairs, 44.26 h (`d64f7f33`), tiers H+ 730 / H 4,963 / A 4,837 / B 17,041. Same recipe trained on it | Signal-to-noise gate; retrain the final recipe on each manifest at an identical step count |
| 2 | Public Indic Parler-TTS (`faa38664`) → Seed-VC V2 (`257283f9`; 30 diffusion steps, CFG 0.7, FP16) | Indic Parler-TTS fine-tuned on the Balanced manifest (3,447 steps; last decoder layer, 26.8 M of 937.8 M parameters) → same Seed-VC | **OmniVoice (`c5fdb5cc`) alone, without Seed-VC**. Fine-tune only with a Hindi/Tamil/English rehearsal mix; choose the step count on held-out loss (a LoRA run overfit after about 2k steps) |
| 3 (lead) | `sarvamai/sarvam-m` at revision `01534a53c46f2788e392dbb3d994e0fa8f04d3fd`, 4-bit or higher. PS Appendix C prompt unchanged as the only user message, own chat template, no system message, thinking off, greedy decoding, at most 1,024 new tokens. Its rewrites are synthesised with our TTS | Three-pass reader. Pass 0: Unicode and digit cleanup. Pass 1: ordered rules for amounts, dates, times, abbreviations and IDs. Pass 2: token labels from MixLID (`ce46ad81`), then ITRANS for Tamil, or lexicon then IndicXlit (`b4b83915`) for Hindi. **Not yet learned** | Fine-tune MixLID on token labels and IndicXlit on in-domain romanised pairs from the 2,500-reply-per-language synthetic corpus (Qwen3-14B, gold labeler); keep the rules as the first pass |
| 4 | UTMOS22-strong (`ed25eacb`) mapped to 0–1; 1 − min(1, CER) from Whisper-large-v3 (`06f233fe`); WavLM-base-plus-sv (`feb593a6`) cosine; heard word by matching the transcript to the minimal-pair candidates | Same, with the UTMOS final projection fine-tuned on MANGO (encoder frozen) | **Keep public UTMOS.** H4b first, H4c later (see below) |

### Results that decide the plan

- **Part 1.** `pipeline_precision` 0.28 → 0.50 (50 + 50 pairs, one blind session; difference +0.22, 95% CI 0.04–0.40). `voice` pass rate 0.25 → 0.45 (20 sentences, one rater, CI of the gain includes zero; data and steps are confounded, 1,254 against 3,447 steps). Audio-quality failures did not move (19/50 both); wrong-word and Hindi failures halved.
- **Part 2.** The current system is **worse** than the baseline. Whisper CER: Hindi 0.280 → 0.407, Tamil 0.406 → 0.553, English 0.054 → 0.156, on the 160-item `part2_dev_open_v1` set (8 public speakers, each cloned only into its two non-enrollment languages). Cause: Maithili-only adaptation degrades the shared layer (forgetting). Zero-shot OmniVoice, run alone on the same items, scores CER 0.037 / 0.047 / 0.003 with no clip above 0.5. That is evidence for H2b, not yet a results row. Caveat: the IndicTTS voices are in OmniVoice's training data.
- **Part 3.** The reader is rated above `sarvam-m` on 20 replies per pair (team-annotator proxy): Hindi–English 3.17 against 2.95 out of 5, Tamil–English 1.97 against 1.20 (paired +0.77, CI 0.10–1.42). Not held out: the rules were developed on these replies. IndicBART trained to imitate the gold labels matched the rules but did not beat them.
- **Part 4.** The adapted naturalness head fits the rating scale, not the ranking: on MANGO, Spearman is unchanged while mean absolute error falls. **H4a is not supported.** Every two-listener count is below the PS coverage thresholds.

### Open hypotheses (what end-term work must test)

- **H1:** precision ≥ 0.58 with ≥ 2× the baseline's hours. Missed at 0.50; the next lever is the noise gate.
- **H2b:** a system with no Maithili-only update of shared weights, or one trained with a Hindi/Tamil/English rehearsal mix, keeps CER at or below the baseline's on the same 160 items with the same scripts.
- **H3b (the learned contribution):** the reader with its token tagger and transliterator fine-tuned on our labelled corpus beats the same reader with off-the-shelf models, on the PS measures, same replies and same voice.
- **H4b:** a frozen, conservative CER text normalisation (NFC, whitespace, a documented punctuation rule, approved digit handling; no transliteration or rewriting) removes script- and punctuation-only disagreements. It must keep every real word error, and every changed text pair must be disclosed. Raw CER stays the baseline.
- **H4c:** acoustic evidence of the contrast word predicts listeners' heard-word judgments better than sentence CER, tested on held-out generators.

### Revised plan (report Table 3)

| # | Failure | Action | Success criterion |
|---|---|---|---|
| 1 | P1 noisy audio | Signal-to-noise gate, tuned on the 100 rated pairs and checked on a fresh blind sample | Audio failures below 19/50 and precision above 0.50, keeping 2× the hours |
| 2 | P1 voice gain confounded | Final recipe on each manifest at an identical step count; separate dev sentences; a second rater; zero-shot OmniVoice as a reference arm | Gain with a paired interval that excludes zero |
| 3 | P2 forgetting | OmniVoice alone (no Seed-VC), same scripts; rehearsal-mix fine-tuning only; ablate the description for the fine-tuned Parler | H2b on the 160 items, similarity not lower |
| 4 | P2 proxies | Blind listening on a stratified subset including the worst clips; minimal-pair target-word accuracy in place of 1 − CER | Naturalness and pronunciation from listeners |
| 5 | P3 not yet learned | Fine-tune MixLID and IndicXlit on in-domain labels; rules stay as the first pass | H3b on the PS measures, both language pairs |
| 6 | P3 rule gaps | Extend the abbreviation table and English keep-list; fix the one-character collapse and the "Dr." path; rate held-out replies | Abbreviation and loanword errors cleared on unseen replies |
| 7 | P4 few labels; CER proxy | Now: the raw-versus-normalised CER ablation, with the policy frozen first. Then: criterion-pure labels that reach the PS counts with leave-one-generator-out splits, and a target/contrast/`unclear` decision from audio | H4b with every changed pair disclosed; H4c on held-out generators |

### Choices where the PS is silent (keep unless the user approves a change)

- **Language gate:** RESPIN ΔL ≥ 0.4 alone. RESPIN pre-dates Vaani, so there is no leakage; the gate catches 25 of 27 non-Maithili clips among 144 labelled.
- **Maithili spelling:** Vaani's orthography for human text, otherwise the recogniser's Devanagari. No normalisation beyond the PS cleanup.
- **Part 2 dev speakers:** ungated public speech (IndicTTS, SLR65 Tamil, FLEURS for the Hindi reference pool). Our consented speakers belong to the contributed set and stay out of development.
- **Part 3 abbreviations:** spelled in native letter names.
- **Part 3 Tamil conversion:** MixLID labels, then rule-based ITRANS.
- **Part 3 training data:** synthetic replies from a local open LLM (Qwen3-14B). The PS requires open models for this data.

### Contributed test sets (frozen at the 30 Nov 2026 repair)

The official set is `9984_test_set.zip`, posted on 30 Nov 2026 and accepted by the organisers as the replacement for the mid-term set ([DC-37](docs/references/discord_clarifications.md#dc-37)). It is kept in [submission/endterm/](submission/endterm/README.md) as `9984_test_set/` and the git-ignored ZIP. The sources are under [contributed/](contributed/), and the packager renames folders only in its output. Do not train or tune on them, and do not edit them to make a check pass.
- **Part 1:** 100 Maithili sentences.
- **Part 2:** 3 consenting speakers (Hindi, Tamil and English enrollment), 60 reference recordings.
- **Part 3:** 50 + 50 replies with accepted readings and 50 name recordings, each name used exactly twice. The mid-term set had 17 names; only names changed ([CHANGES.md](submission/endterm/CHANGES.md)).
- **Part 4:** 144 clips per language from DhVaani-0.5, IndicF5, our Part 2 system and human readers, with 80 minimal-pair clips per language.

The 20 Part 1 voice-check sentences came from our own contributed set and were used for evaluation only. The report discloses this.

## Always create tests for new work

**Every new behavior, component, script, configuration contract or bug fix must include meaningful tests.** Add or extend tests in the active `tests/` tree. For documentation/reference changes, add or extend appropriate reference/link/provenance validation and run it. Do not edit frozen baseline tests or count only a syntax check as evidence that a new pipeline works.

Test the relevant happy path, failure cases and component handoffs. For data work, include ID/hash/provenance/coverage checks. For model changes within scope, include loading, actual inference and training/save/reload checks where applicable. Never generate fake human judgments or passing scientific results as fixtures claimed to be real evidence.

Run the relevant tests and existing regression checks before declaring completion. Preserve failures and fix the cause; do not weaken assertions, drop difficult items or update frozen expected hashes to hide a failure. Disclose checks that could not run and why; CPU/mock tests do not prove a real GPU/model path works.

Current repository checks:

```bash
python -B -m unittest discover -s tests/unit -p 'test_*.py'
```

The preserved legacy regression suite is read-only. If running it, disable bytecode in the environment as well as the parent Python process so subprocesses cannot create files in `baselines/`:

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s baselines/week1/reproduction/notebooks -p 'test_*.py'
```

On PowerShell, set `$env:PYTHONDONTWRITEBYTECODE = '1'` before the same Python command. Do not run legacy setup, build, training or scoring commands that write into the protected folder.

## Never break the pipeline

- Preserve existing interfaces, manifest columns, stable IDs, language handling, audio rates, hashes and downstream contracts. Add a tested adapter rather than silently changing a consumer's input.
- Verify end-to-end handoffs affected by a change. A component that passes a unit test but cannot feed the next component is incomplete.
- Keep outputs atomic and resumable with compatible input/model/config hashes. Missing work, processing failure and deliberate rejection must remain distinguishable.
- Never silently skip failed inputs, truncate speech/text, merge duplicate IDs or use review row order to associate shuffled text and audio.
- Keep data splits and `inputs/` versus `answers/` boundaries intact. Do not train/tune on contributed held-out material or use scoring answers during inference.
- Record run settings, model/data/code revisions, seeds and measured compute. Preserve all items and disclose capped/failed outputs in metrics.
- Pin tested environments separately where the components need incompatible dependencies. Do not upgrade a shared stack without checking all affected consumers.
- If no complete active pipeline exists yet, keep that status explicit and build the next specified handoff; do not advertise empty placeholders as implemented functionality.

## Scope, safety and reporting

- Do not start SSH sessions, GPU training, downloads, installations, long paid jobs or external submissions unless authorised by the user's task. The user normally executes SSH steps manually.
- Keep raw data, answers, weights, credentials and generated runtime outputs out of Git according to `.gitignore`. Never expose tokens or credential-bearing URLs in logs.
- Do not delete history or modify `archived/` merely to make an active document easier to read.
- **Submissions** live in [submission/](submission/README.md). `submission/midterm/` is the frozen record of what was uploaded: never edit it or rebuild into it. To verify it, rebuild to a scratch folder and compare. End-term work goes in `submission/endterm/`. A submitted package holds only the files the guidelines name, and everything else goes to its `extra_files/`. Submission ZIPs are git-ignored (over 100 MB), and their passwords are never written to any file, commit or log.
- Update `docs/references/discord_clarifications.md` only from messages the user supplies or verified original organiser messages. Keep authors/timestamps, supersession and uncertainty; do not copy the PS/Q&A into it as if those were Discord answers.
- Before committing, inspect the staged changes for protected baseline changes, secrets, unintended files and missing tests. Preserve unrelated user work.
- Finish with changed files, task covered, tests/results, integration impact and remaining limitations. Do not claim a push, model run or evaluation succeeded without checking its result.
