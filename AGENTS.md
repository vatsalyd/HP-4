# Instructions for coding agents

These instructions apply to the whole repository. This is **Rime Track 1**, team **IIT_9984**, Part 1 language **Maithili**, lead research **Part 3**.

## Read the reference documents before working

Use [docs/references/README.md](docs/references/README.md) to find the sources. Read the sections relevant to the assigned task in:

1. [Track_1_Full_Execution_and_Team_Task_Spec.md](docs/references/Track_1_Full_Execution_and_Team_Task_Spec.md): the required architecture, task sequence, interfaces, comparisons and acceptance gates.
2. [The clarified PS](docs/references/InterIIT_2026_Rime_Challenge_two_tracks_clarified.pdf): official task, data, scoring and deliverable rules.
3. [discord_clarifications.md](docs/references/discord_clarifications.md): organiser messages supplied by the user, with provenance and chronology. Confirmed later answers may clarify earlier rules; unanswered participant questions are not rules.
4. [The Track 1 Q&A](docs/references/Rime%20Lab%20Doubt%20Session_%20Track%201%20Q%26A.pdf): supporting answers where consistent with the revised PS and later confirmed clarifications.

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

The planned Part 1 path is original Vaani preservation → resample to 48 kHz → DeepFilterNet denoising (promoted only after a passed paired check on the 100 calibration clips) → resample to 16 kHz → pyannote voice-activity detection on clean 16 kHz audio → IndicConformer encoder with RNNT decoder → KenLM rescoring → deterministic parsing (text cleanup only: strip Vaani annotation tags such as `[UNK]`/`[NOISE]`/`[MUSIC]`/`[LAUGHTER]`/`[SILENCE]`, strip inline brackets/parentheses used as annotation, normalize whitespace and Unicode NFC, canonicalize punctuation and digits) → language-aware selection (Hindi/unknown-language rejection + keep/drop/repair). Downstream: Indic Parler TTS → Seed-VC, with the learned Part 3 reader and Part 4 evaluator. Keep the other 100 audit clips sealed during tuning. DeepFilterNet, VAD, RNNT/KenLM/parsing/selection implementation, model pins and results remain pending; the original extraction CLI does not denoise, VAD, transcribe, rescore, parse or select. The prescribed baseline bypasses DFN and VAD and retains original audio. Whisper is a diagnostic/prescribed ASR scorer; it is not the learned text reader. Preserve the P1 matched data-only control and the pre-P3 voice checkpoint distinction. Dev reservations must propagate through parent `source_id` and `source_sha256` ancestry so that neither a reserved parent's DFN derivative nor the VAD children of that derivative can enter training.

Do not fill every empty scaffold, implement future tasks or install speculative dependencies. The empty folders are intentional. Before coding, identify the task ID, inputs, output artifacts, dependencies, downstream consumer and completion gate. Keep new work in the appropriate `src/rime/`, `configs/`, `scripts/`, `environments/` and `tests/` locations described in [Structure_and_Integration.md](docs/Structure_and_Integration.md).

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
- Update `docs/references/discord_clarifications.md` only from messages the user supplies or verified original organiser messages. Keep authors/timestamps, supersession and uncertainty; do not copy the PS/Q&A into it as if those were Discord answers.
- Before committing, inspect the staged changes for protected baseline changes, secrets, unintended files and missing tests. Preserve unrelated user work.
- Finish with changed files, task covered, tests/results, integration impact and remaining limitations. Do not claim a push, model run or evaluation succeeded without checking its result.
