# Repository cleanup report

**Completed:** 29 October 2026 ? **Scope:** local repository only; no SSH connection, model run, dependency install, Git commit or change to Git internals.

## Frozen baseline preservation

- **228 baseline files** were moved and verified byte-for-byte against the pre-cleanup working tree.
- The original submitted folder, PDF, Markdown, ZIP, code, dependency files, tests, review labels and available local audio were preserved.
- Existing uncommitted baseline changes were included as found; no reset or old-file restoration was performed.
- Disposable Python bytecode was removed; its scientific source files were preserved.
- The submitted PDF SHA-256 remains `49410889918ad5902b4a3483e284f981fb6c23cc2f12077af970a1b1eef85aa7`.
- The submitted Markdown SHA-256 remains `ce1061f74dec16741cdf81d03056e2a52a1504ba223956089282362d110ab9c1`.
- The original submitted ZIP SHA-256 remains `fc64618ea490eb7c743d4a79f65be6f45d8f89dc60a9696947efd48ead2dfbe0`.
- **55 existing offline tests passed** from `baselines/week1/reproduction/`. No GPU/model performance test was run.

This proves local preservation, not that unavailable remote artifacts exist or that local source exactly matches every historical SSH run. See [Baseline_Preservation_Verification.json](Baseline_Preservation_Verification.json) and [the baseline snapshot inventory](../../baselines/week1/Local_Snapshot_SHA256.json).

## Main moves

| Old location | New location | Reason |
|---|---|---|
| Three requested official Track 1/reference PDFs | `docs/references/` | One authoritative reference collection; original PDF bytes unchanged |
| Root execution spec | `docs/references/Track_1_Full_Execution_and_Team_Task_Spec.md` | Current plan alongside its sources; links updated for the new layout |
| Original Week-1 Discord screenshot | `docs/references/` | Supporting evidence for clarification record |
| `week1_baseline_handoff/` | `baselines/week1/submission/` | Frozen submitted packet |
| `week1_baseline_handoff.zip` | `baselines/week1/submission.zip` | Preserve original submitted archive |
| `notebooks/` | `baselines/week1/reproduction/notebooks/` | Preserve complete legacy layout, imports, setup, tests and guides |
| `artifacts/` | `baselines/week1/reproduction/artifacts/` | Available local baseline evidence stays beside its reproduction code |
| Older Track 1/mixed research docs and reported evidence | `archived/docs/` | Useful history, superseded as active instructions |
| Source/checkpoint audits | `archived/audits/` | Debugging and provenance history |
| Earlier handoff packaging snapshot | `archived/build_artifacts/` | Preserve useful historical build without confusing it with the submitted packet |
| One-off packaging/PDF helpers | `archived/tools/` | No longer active; may help inspect previous packaging |
| Extracted source/report text | `archived/extracted_text/` | Searchable history; original PDFs remain authoritative |
| Older submission PDF | `archived/docs/Track_1_Week_1_Submission.pdf` | Draft history, not the frozen submission |

All move destinations and deletion targets were checked to stay within `D:\projects\HP-4`. No recursive operation targeted the workspace itself, `.git`, `.agents`, `.codex` or `.aws`.

## What was deleted and why

Deleted **1034 files** totalling **58.85 MiB**, plus empty obsolete parent directories. Most deleted files were headless-browser caches. Exact per-file names, former hashes and reasons are in [Deleted_Files.json](Deleted_Files.json).

| Deleted path/group | Files | Reason |
|---|---:|---|
| `Rime Lab Doubt Session_ Track 2 Questions and Answers.pdf` | 1 | Track 2 / track-choice work is out of scope after choosing Track 1 |
| `specs/Track_2_Execution_Spec.md` | 1 | Track 2 / track-choice work is out of scope after choosing Track 1 |
| `specs/Track_2_Deep_Understanding_Guide.md` | 1 | Track 2 / track-choice work is out of scope after choosing Track 1 |
| `specs/Track_Comparison_Spec.md` | 1 | Track 2 / track-choice work is out of scope after choosing Track 1 |
| `specs/Non_Coding_Team_Tasks_for_Track_Selection.md` | 1 | Track 2 / track-choice work is out of scope after choosing Track 1 |
| `tmp/handoff_render/Baselines.html` | 1 | Generated HTML can be recreated; submitted PDF remains preserved |
| `tmp/pdfs/edge-profile` | 209 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/edge-render-profile` | 261 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/edge-render.stderr.log` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/edge-render.stdout.log` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/edge.stderr.log` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/edge.stdout.log` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/handoff-final-footer-check.png` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/handoff-header-check.png` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/handoff-layout-dom.html` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/handoff-layout-profile` | 246 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/handoff-layout-stderr.txt` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/handoff-page-1.png` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/handoff-page-2.png` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/handoff-page-3.png` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/handoff-page-4.png` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/handoff-page-5.png` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/submission-page-1.png` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/submission-page-2.png` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/week1-handoff-edge` | 273 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/pdfs/week1_submission.html` | 1 | Disposable headless-browser profile, render preview, generated HTML or render log |
| `tmp/review_export_check` | 4 | One-off export smoke-test scripts and generated sample; not baseline production source |
| `notebooks/__pycache__` | 18 | Regenerable Python bytecode, not baseline source |
| `.dist` | 0 | Empty build-output directory |
| `output/pdf/Week1_Baselines_IIT_9984.pdf` | 1 | Exact byte-identical duplicate of the protected submitted Baseline.pdf |

The duplicate `output/pdf/Week1_Baselines_IIT_9984.pdf` was deleted only after verifying that its hash exactly matched the preserved submitted PDF. No baseline numerical-generation script was declared unused and deleted: the full source/test/setup bundle is retained because imports and reproduction depend on it. The deleted script group under `tmp/review_export_check/` was a one-off export smoke test, not the production data/training/scoring code.

The clarified organiser PDF still contains both tracks because it is an unchanged official source. Standalone Track 2 specs/Q&A, comparison and track-selection working docs were removed as requested.

## What was created or changed

- Root README, reference index, baseline preservation guide, structure/integration guide, SSH backup checklist and consolidated Discord answers.
- Empty future component/config/script/environment/test/data/evaluation/contribution scaffolds: **46 files**, all zero bytes (`__init__.py` or `.gitkeep`). No future implementation/dependency pins were added.
- Runtime/data/answer/checkpoint ignores and an ignore for old generated handoff builds. Existing baseline scientific files remain available.
- Current execution spec: path-only updates and version-log entry `1.0.1`; its 54 tasks and decisions remain. Exact original stored at `archived/docs/Full_Execution_Spec_before_path_update.md`.
- Before-cleanup inventory, action list, deleted-file record and baseline preservation checksums.

Historical archived docs and frozen reproduction guides may mention original paths or deleted Track 2 files. Their text remains historical; use active reference/navigation docs for the new layout. Some archived tools have hardcoded old paths and are not advertised as immediately runnable.

## Remaining external recovery

The full original manifest, trained TTS checkpoint, original machine scoring files and exact server environment/source still need verified SSH recovery. Follow [SSH_Baseline_Backup.md](../SSH_Baseline_Backup.md). No claim was made that the local review bundles constitute the complete training corpus.

## Audit records

- [Before_Cleanup_Inventory.json](Before_Cleanup_Inventory.json): all original working-file paths/sizes/hashes, excluding Git internals.
- [Cleanup_Actions.json](Cleanup_Actions.json): explicit source/destination moves and deletion reasons.
- [Deleted_Files.json](Deleted_Files.json): exact removed files and original hashes.
- [Baseline_Preservation_Verification.json](Baseline_Preservation_Verification.json): protected-file verification summary.
- [Structure_Verification.json](Structure_Verification.json): active links, empty scaffold, retained task IDs, runtime-ignore rules and test summary.
- [Local_Snapshot_SHA256.json](../../baselines/week1/Local_Snapshot_SHA256.json): original/new paths and hashes for the baseline bundle.
