"""Regenerate notebook frontends for the same tested SSH command-line workflow."""
import json
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(source):
    return dict(cell_type="markdown", metadata={}, source=textwrap.dedent(source).strip() + "\n")


def code(source):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                source=textwrap.dedent(source).strip() + "\n")


def save(name, cells):
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i:03d}"
    nb = dict(nbformat=4, nbformat_minor=5,
              metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                            language_info=dict(name="python", version="3.10")), cells=cells)
    (HERE / name).write_bytes((json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))


setup = code('''
import os, sys, json, subprocess, getpass
from pathlib import Path
assert (3,10) <= sys.version_info[:2] <= (3,11), "Use the remote server's supplied environment."
NB_DIR = next((p.resolve() for p in (Path.cwd(), Path.cwd()/"notebooks") if (p/"rime_cli.py").is_file()), None)
assert NB_DIR, "Start Jupyter from the cloned repository root or notebooks directory."
sys.path.insert(0, str(NB_DIR))
from rime_dev import run_logged, read_csv, score_pair_review, score_tts_review
PROJECT = NB_DIR.parent
if not os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = getpass.getpass("Hugging Face read token (hidden): ").strip()
assert os.environ["HF_TOKEN"]
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
print("Project:", PROJECT)
print("Python:", sys.executable)
''')

save("01_Maithili_Baseline_CSV_and_Dev_Score.ipynb", [
    md('''
    # 1. Prescribed Maithili baseline CSV and development pair precision

    Run on the Linux server after `bash notebooks/setup_server.sh`. Select the supplied virtual environment's Python kernel. See `REMOTE_RUNBOOK.md` for equivalent SSH commands; Jupyter is optional.

    **COMPLETE pool only.** We preserve original audio, apply only the prescribed baseline cleaning and retain every eligible unique clip from the pinned source. No ASR transcription/correction is used. The review sample is selected after the complete manifest is built; it does not limit the dataset.

    This data-only workflow produces a first development pair-precision estimate. The baseline rule comes from the clarified PS's Part 1 (pp. 4–6). No fixed Week-1 review quota is specified; the small review budget below is editable. A one-reviewer result is preliminary. The development review uses our seed; it does not impersonate the later official seeded sample. If you want Jupyter, install it separately; the CLI needs no notebook or GPU.
    '''),
    setup,
    code('''
DATA_ROOT = PROJECT / "artifacts" / "part1_maithili_full"
DATA_ROOT.mkdir(parents=True, exist_ok=True)
manifest = DATA_ROOT / "baseline_pipeline_manifest.csv"
REVIEW_PAIRS = 50  # Own dev review budget, NOT a dataset cap or organiser requirement.
REVIEWERS = 1     # Preliminary score; set 2 if available.
REVIEW_NAME = "dev_review"  # Use a new name if changing review settings after creation.
command = [sys.executable, str(NB_DIR/"rime_cli.py"), "build-baseline", "--output", str(DATA_ROOT),
           "--review-pairs", str(REVIEW_PAIRS), "--reviewers", str(REVIEWERS), "--review-name", REVIEW_NAME]
print("Complete baseline output:", DATA_ROOT)
'''),
    md('''
    ## Build

    Accept Vaani access first. The source revision is `9e6ed4f94f7060e633cbc500480623ae7521522c`; only pinned `audio/Maithili/train-*.parquet` files are read. This avoids inconsistent configuration naming in the repository metadata.

    Cleaning: start with non-empty transcripts; exclude the three forbidden markers case-insensitively; remove other square/angle tags but retain words between paired tags; delete curly-braced text and `--`; collapse whitespace and remove empty results. Do not normalize spelling, translate, filter Hindi with ASR, trim or resample the original recordings in this baseline.

    The full source is approximately 53.1 GB compressed. Shards are downloaded sequentially with temporary-network retries, cached, and read locally in small PyArrow batches. Allow disk for the entire shard cache plus retained original audio. No model weights are downloaded. Re-running an interrupted scan restarts source iteration while reusing cached shards and verified original-audio files; it is not a row-offset resume. Failed shards are never skipped.
    '''),
    code('''
run_logged(command, DATA_ROOT/"build.log", cwd=PROJECT)
summary = json.loads(manifest.with_suffix(".summary.json").read_text(encoding="utf-8"))
print(json.dumps({k:v for k,v in summary.items() if k != "source_files"}, indent=2))
print("Manifest:", manifest)
'''),
    md('''
    ## Native review: the actual first precision score

    The command creates review sheets in `dev_review/` for the configured sample and reviewer count. By default this is 50 pairs and one native Maithili listener for a preliminary result. These are our editable development settings, not Week-1 requirements. The native listener fills **all** of `audio_clean`, `words_match`, `language_maithili` with 1/0. When using two reviewers, keep their sheets independent. Paths are relative to `DATA_ROOT`.

    Ignore annotation tags and accept documented spellings. Hindi/English words inside an otherwise valid Maithili sentence do not automatically make it Hindi. A listener's vote is correct only when all three conditions hold. Average listener votes per pair, then average pairs. Blanks are rejected.

    This is your own development sample and denominator. The official later evaluation uses at least two native listeners, the organisers' seed, a fixed denominator of 200 and missing-position penalties. `baseline_dev_report.md` clearly separates automatic dataset statistics from the actual human-judged precision; it leaves the score pending until review is complete.
    '''),
    code('''
from IPython.display import Audio, display
REVIEWER, ROW = "A", 0
item = read_csv(DATA_ROOT/REVIEW_NAME/f"reviewer_{REVIEWER}.csv")[ROW]
print(item["pair_id"], item["transcript"])
display(Audio(filename=str(DATA_ROOT/item["audio_path"])))
'''),
    code('''
REVIEWS_COMPLETE = False  # Change only after every configured native listener finishes every row.
if REVIEWS_COMPLETE:
    print(json.dumps(score_pair_review(manifest, review_dir=DATA_ROOT/REVIEW_NAME), indent=2))
else:
    print("Score pending real native review; no score is prefilled.")
'''),
    md('''
    Keep the whole data directory with the CSV. This notebook gathers the prescribed baseline and measures first development pair precision only. Model training is a separate optional later workflow. This is not your improved pipeline's `pipeline_manifest.csv`.
    '''),
])

save("02_Indic_Parler_Training_and_Dev_Scores.ipynb", [
    md('''
    # 2. Baseline-data TTS control for the RTX 3060 12 GB

    **Optional later workflow: not needed for the current data-only task.** First run `bash notebooks/setup_server.sh train` on the remote GPU server. This notebook uses `rime_training_cli.py`, separately from the baseline-data CLI. All pairs in the complete baseline manifest are training data. Separate unseen text is used for development listening.

    Backbone: `ai4bharat/indic-parler-tts-pretrained`. To reduce optimizer/gradient memory, only the last decoder layer, final decoder normalization and audio-output heads train. Other weights are frozen. Batch size is 1, accumulation 8, attention uses SDPA and checkpointing is non-reentrant. This is partial fine-tuning, not full-model tuning or LoRA. Run the real GPU smoke test first; local contract tests do not establish GPU fit.

    **Output:** a baseline-data TTS checkpoint and native development samples. The complete formal voice-gain comparison additionally uses the identical Part 2 enrollment/voice-conversion backend and matched later training. These scripts do not implement Seed-VC or the official enrolled-speaker CMOS evaluation.
    '''),
    setup,
    code('''
MANIFEST = PROJECT/"artifacts/part1_maithili_full/baseline_pipeline_manifest.csv"
RUN_DIR = PROJECT/"artifacts/baseline_tts_3060_minimal_v4"
SMOKE_DIR = PROJECT/"artifacts/baseline_tts_smoke_v4"
EPOCHS = 1
MAX_STEPS = None  # Optional explicit early-budget override. Recorded honestly if set.
assert MANIFEST.is_file(), "Build the baseline CSV first, or set the correct manifest path."
RUN_DIR.mkdir(parents=True, exist_ok=True)
command = [sys.executable, str(NB_DIR/"rime_training_cli.py"), "train-baseline",
           "--manifest", str(MANIFEST), "--run-dir", str(RUN_DIR),
           "--epochs", str(EPOCHS), "--train-last-layers", "1"]
if MAX_STEPS is not None:
    command += ["--max-steps", str(MAX_STEPS)]
'''),
    md('''
    ## Prepare and train

    This authenticates, pins the official source/checkpoint/tokenizers, prepares audio-codec labels, checks data membership and runs the official trainer through the explicit low-memory wrapper. Dependencies and weights are downloaded only on this server.

    In full-baseline mode, the small validation split is a subset of training used only as a **training-loss monitor** because upstream preprocessing expects that split. It is **not held-out performance**. Development listening below uses separately supplied unseen text.

    Start a new run directory if you change data, seeds, steps or trainable layers. The upstream optimizer resume can reshuffle data: record interruptions and do not assume uninterrupted sample-order equivalence. No eligible clip is silently discarded or shortened to fit GPU memory.
    '''),
    code('''
if not (SMOKE_DIR/"smoke_completed.json").exists():
    run_logged([sys.executable, str(NB_DIR/"rime_training_cli.py"), "smoke-test",
                "--manifest", str(MANIFEST), "--run-dir", str(SMOKE_DIR), "--train-last-layers", "1"],
               SMOKE_DIR/"driver.log", cwd=PROJECT)
assert (SMOKE_DIR/"smoke_completed.json").is_file(), "Pass the GPU smoke test before full training."
print("Smoke output is diagnostic only, not a baseline score.")
'''),
    code('''
run_logged(command, RUN_DIR/"driver.log", cwd=PROJECT)
print(json.dumps(json.loads((RUN_DIR/"training_completed.json").read_text()), indent=2))
print("Model:", RUN_DIR/"model")
print("Exact trainable parameters:", RUN_DIR/"trainable_parameters.json")
'''),
    md('''
    ## Supply independent development text

    Create a template and fill all five `text` cells with native-checked Maithili sentences, not exact training text. Use native words in Devanagari and English words in Latin. **Do not use your 100 contributed official held-out sentences.** This is a preliminary development text file, not new training speech.
    '''),
    code('''
DEV_SENTENCES = PROJECT/"artifacts/dev_sentences.csv"
if not DEV_SENTENCES.exists():
    subprocess.check_call([sys.executable, str(NB_DIR/"rime_training_cli.py"), "dev-text-template",
                           "--output", str(DEV_SENTENCES), "--count", "5"])
print("Fill the text cells in:", DEV_SENTENCES)
'''),
    code('''
DEV_TEXT_FILLED = False  # Set True after all texts are filled and native-checked.
if DEV_TEXT_FILLED:
    run_logged([sys.executable, str(NB_DIR/"rime_training_cli.py"), "generate-baseline", "--run-dir", str(RUN_DIR),
                "--sentences", str(DEV_SENTENCES)], RUN_DIR/"generation_driver.log", cwd=PROJECT)
else:
    print("Waiting for independent development text.")
'''),
    md('''
    ## Native listening score

    Give two independent listeners their own `tts_review/reviewer_A.csv` / `reviewer_B.csv` and `tts_review/audio/`. Keep `private_key.csv` and expected text hidden. They type what they heard in `heard_transcript` (or `[UNINTELLIGIBLE]`) and fill `intelligible` / `natural` with 1/0.

    The scorer reports raw character error rate against the private reference, exact-transcript rate and binary listening ratings. Spelling differences affect raw CER. These are internal diagnostics, not official CMOS, identity scores or PS voice points. The trained checkpoint alone cannot establish the complete voice-gain result.
    '''),
    code('''
NATIVE_REVIEWS_COMPLETE = False
if NATIVE_REVIEWS_COMPLETE:
    print(json.dumps(score_tts_review(RUN_DIR), indent=2))
else:
    print("Native scores pending. Preserve real listener sheets; do not substitute training loss.")
'''),
    md('''
    The recipe, data populations, source pins, package versions, hardware, logs, retry timings, weight hashes and gradient check are saved under `RUN_DIR`. Repeat this same training recipe for the improved-data comparison, changing only permitted Part 1 data. The model's pretraining allowance does not authorize adding external/synthetic Maithili speech during your own training.
    '''),
])
print("Regenerated both notebook frontends.")
