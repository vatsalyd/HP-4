"""Part 1 second baseline: train the TTS control on the complete prescribed data."""
from __future__ import annotations

import argparse

import getpass

import json

import math

import os

import re

import subprocess

import sys

from pathlib import Path

from rime_dev import (
    VAANI_REPO, VAANI_REVISION, VAANI_PREFIX, MODEL_REPO, MODEL_REVISION,
    PARLER_COMMIT, build_manifest, create_pair_review, create_tts_review,
    make_training_config, prepare_audiofolder, load_training_audiofolder, read_csv, run_logged,
    score_pair_review, score_tts_review, sha256_file, validate_complete_baseline,
    write_csv, write_json,
)
from vaani_source import retry_network_call

HERE = Path(__file__).resolve().parent

def authenticate():
    from huggingface_hub import HfApi
    if not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = getpass.getpass("Hugging Face read token (hidden): ").strip()
    if not os.environ["HF_TOKEN"]:
        raise ValueError("Accept repository access and supply a Hugging Face read token")
    api = HfApi(token=os.environ["HF_TOKEN"])
    retry_network_call(api.whoami, label="Hugging Face token check")
    return api

def require_gpu():
    import torch
    import transformers
    import datasets
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Run training on the remote Linux server")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU, e.g. CUDA_VISIBLE_DEVICES=0")
    if torch.__version__.split("+")[0] != "2.5.1" or transformers.__version__ != "4.46.1" or datasets.__version__ != "2.21.0":
        raise RuntimeError("Use setup_server.sh's pinned environment")
    return torch

def pin_training_source():
    source = HERE / "vendor" / "parler-tts"
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        subprocess.check_call(["git", "clone", "https://github.com/huggingface/parler-tts.git", str(source)])
        subprocess.check_call(["git", "-C", str(source), "checkout", "--detach", PARLER_COMMIT])
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip()
    if actual != PARLER_COMMIT or dirty:
        raise RuntimeError("Vendor checkout differs from the required clean pinned source")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps", "-e", str(source)])
    return source

def download_snapshot(repo, revision, token, patterns, *, snapshot=None):
    if snapshot is None:
        from huggingface_hub import snapshot_download
        snapshot = snapshot_download
    # The server previously reset parallel Hub requests. Keep model downloads sequential too.
    return Path(retry_network_call(
        lambda: snapshot(repo_id=repo, revision=revision, token=token,
                         allow_patterns=patterns, max_workers=1, etag_timeout=60),
        label=f"Checkpoint download: {repo}@{revision}",
    ))


def pinned_model(run, api):
    pins_path = run / "source_pins.json"
    existing = json.loads(pins_path.read_text(encoding="utf-8")) if pins_path.exists() else None
    model = download_snapshot(MODEL_REPO, MODEL_REVISION, os.environ["HF_TOKEN"],
                              ["*.json", "*.model", "*.safetensors", "*.txt"])
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    desc_repo = config["text_encoder"]["_name_or_path"]
    desc_revision = existing["description_tokenizer_revision"] if existing else retry_network_call(
        lambda: api.model_info(desc_repo), label="Description tokenizer revision").sha
    description = download_snapshot(desc_repo, desc_revision, os.environ["HF_TOKEN"],
                                    ["*.json", "*.model", "*.txt"])
    pins = dict(base_model=MODEL_REPO, base_model_revision=MODEL_REVISION,
                official_training_commit=PARLER_COMMIT,
                description_tokenizer=desc_repo, description_tokenizer_revision=desc_revision,
                low_vram_wrapper_sha256=sha256_file(HERE / "train_12gb.py"),
                data_and_config_helper_sha256=sha256_file(HERE / "rime_dev.py"),
                training_cli_sha256=sha256_file(HERE / "rime_training_cli.py"),
                synthesis_helper_sha256=sha256_file(HERE / "synthesize_dev.py"))
    if existing and existing != pins:
        raise ValueError("Source/checkpoint pins changed; start a new run")
    write_json(pins_path, pins)
    write_json(run / "local_paths.json", dict(model=str(model), description_tokenizer=str(description)))
    return model, description, config

def check_training_data(run_dir):
    """Check actual audio schema, population and decoding before a GPU run."""
    run = Path(run_dir).resolve()
    raw = load_training_audiofolder(run / "audiofolder", sampling_rate=44100)
    report = {}
    for split, file in (("train", "train_population.csv"), ("validation", "validation_population.csv")):
        population = read_csv(run / file)
        expected = {r["pair_id"]: r["transcript"] for r in population}
        if len(raw[split]) != len(population) or dict(zip(raw[split]["id"], raw[split]["text"])) != expected:
            raise ValueError("Audio dataset does not match the exact recorded population")
        audio = raw[split][0]["audio"]
        if audio["sampling_rate"] != 44100 or len(audio["array"]) == 0:
            raise ValueError(f"Audio decoding preflight failed for {split}")
        report[split] = dict(pairs=len(raw[split]), audio_column=True,
                             first_clip_decoded=True, sampling_rate=audio["sampling_rate"])
    print("Audio data preflight passed:", json.dumps(report), flush=True)
    return raw


def train(args):
    torch = require_gpu()
    diagnostic = bool(getattr(args, "diagnostic", False))
    manifest, run = Path(args.manifest).resolve(), Path(args.run_dir).resolve()
    # Fail on an absent/incomplete baseline before cloning source or downloading weights.
    validate_complete_baseline(manifest)
    run.mkdir(parents=True, exist_ok=True)
    dataset_dir = run / "audiofolder"
    if dataset_dir.exists():
        recipe = json.loads((run / "data_recipe.json").read_text(encoding="utf-8"))
        if (recipe["input_manifest_sha256"] != sha256_file(manifest)
                or recipe.get("full_baseline_data", False) != (not diagnostic)
                or recipe.get("diagnostic_only", False) != diagnostic
                or recipe["seed"] != args.seed):
            raise ValueError("Existing run has a different data recipe; use a new run directory")
        validate_complete_baseline(manifest)
    else:
        dataset_dir, recipe = prepare_audiofolder(manifest, run, seed=args.seed, diagnostic=diagnostic)
    from datasets import load_from_disk
    from transformers import AutoTokenizer
    raw = check_training_data(run)
    api = authenticate()
    source = pin_training_source()
    model, description, model_config = pinned_model(run, api)

    steps = args.max_steps or math.ceil(recipe["train_pairs"] / args.accumulation_steps) * args.epochs
    dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float32"
    config = make_training_config(run, dataset_dir, model, description, recipe,
                    max_steps=steps, learning_rate=args.learning_rate,
                    accumulation_steps=args.accumulation_steps, seed=args.seed, dtype=dtype)
    config.update(attn_implementation="sdpa", cross_attention_implementation_strategy="always_sdpa",
                  save_steps=min(100, steps), eval_steps=steps)
    policy = dict(last_decoder_layers=args.train_last_layers, full_baseline_data=not diagnostic,
                  diagnostic_only=diagnostic,
                  requested_epochs=args.epochs if args.max_steps is None else None,
                  max_steps_override=args.max_steps,
                  validation_meaning=recipe["evaluation_split"],
                  native_listening_required=True)
    for path, value in ((run / "train_config.json", config), (run / "training_policy.json", policy)):
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"Existing {path.name} differs; use a new run directory")
        write_json(path, value)
    write_json(run / "hardware.json", dict(gpu=torch.cuda.get_device_name(0),
               vram_bytes=torch.cuda.get_device_properties(0).total_memory,
               gpu_count=1, torch=torch.__version__, cuda=torch.version.cuda, dtype=dtype))
    (run / "installed_packages.txt").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    free_vram, total_vram = torch.cuda.mem_get_info()
    preparation = dict(stage="training inputs and configuration prepared",
                       training_pairs=recipe["train_pairs"],
                       training_speakers=recipe["train_speakers"],
                       full_baseline_data=not diagnostic, diagnostic_only=diagnostic,
                       manifest_sha256=sha256_file(manifest),
                       model=MODEL_REPO, model_revision=MODEL_REVISION,
                       optimizer_steps=steps, microbatch=1,
                       gradient_accumulation=args.accumulation_steps,
                       train_last_decoder_layers=args.train_last_layers,
                       dtype=dtype, free_vram_bytes=free_vram, total_vram_bytes=total_vram,
                       note="This preparation stage has not verified a model forward/backward or GPU fit. Training later records its gradient check and completion separately.")
    write_json(run / "preparation.json", preparation)
    print(json.dumps(preparation, indent=2), flush=True)
    if args.prepare_only:
        print("Preparation complete. Rerun the SAME command without --prepare-only to encode audio and train.")
        return
    base_command = [sys.executable, str(HERE / "train_12gb.py"), "--source-dir", str(source),
                    "--train-last-layers", str(args.train_last_layers), "--config"]
    cache = run / "encoded_dataset"
    if not (cache / "dataset_dict.json").exists():
        if cache.exists() and any(cache.iterdir()):
            raise RuntimeError("Incomplete codec dataset cache; inspect it before retrying")
        write_json(run / "preprocess_config.json", {**config, "preprocessing_only": True})
        run_logged(base_command + [str(run / "preprocess_config.json")], run / "preprocess.log", cwd=source)
    encoded = load_from_disk(str(cache))
    tokenizer = AutoTokenizer.from_pretrained(model)
    for encoded_split, raw_split in (("train", "train"), ("eval", "validation")):
        if len(encoded[encoded_split]) != len(raw[raw_split]):
            raise ValueError("Unexpected pair removal during codec preprocessing")
        for i, text in enumerate(raw[raw_split]["text"]):
            row = encoded[encoded_split][i]
            if row["prompt_input_ids"] != tokenizer(text.strip())["input_ids"]:
                raise ValueError("Encoded cache text order/membership changed")
            if len(row["labels"]) != model_config["decoder"]["num_codebooks"]:
                raise ValueError("Wrong number of audio codebooks")
            prompt_length = 0 if model_config.get("prompt_cross_attention", False) else 2 * math.ceil(len(row["prompt_input_ids"]) / 2)
            if len(row["labels"][0]) + prompt_length >= model_config["decoder"]["max_position_embeddings"]:
                raise ValueError(f"Eligible {raw_split} pair {i} exceeds the configured model context. Do not silently truncate/drop it; revise the training method.")
    completed_path = run / ("smoke_training_completed.json" if diagnostic else "training_completed.json")
    if completed_path.exists():
        completed = json.loads(completed_path.read_text(encoding="utf-8"))
        if completed["config_sha256"] != sha256_file(run / "train_config.json"):
            raise ValueError("Completed training configuration changed")
        for name, digest in completed["weights"].items():
            if sha256_file(run / "model" / name) != digest:
                raise ValueError("Completed model hash changed")
        print("Reusing verified completed model:", run / "model")
        return
    print(f"Train pairs={recipe['train_pairs']:,}; steps={steps:,}; last layers={args.train_last_layers}", flush=True)
    print("Evaluation:", recipe["evaluation_split"], flush=True)
    seconds = run_logged(base_command + [str(run / "train_config.json")], run / "train.log", cwd=source)
    weights = list((run / "model").glob("*.safetensors"))
    if not weights or not (run / "gradient_check.json").exists():
        raise RuntimeError("Missing final weights or verified training gradients")
    write_json(completed_path, dict(config_sha256=sha256_file(run / "train_config.json"),
               steps=steps, full_baseline_data=not diagnostic, diagnostic_only=diagnostic,
               wall_seconds_this_invocation=seconds,
               weights={p.name: sha256_file(p) for p in weights},
               note="Baseline-data TTS stage. Use the same full backend/enrollment for the formal voice comparison."))
    losses = re.findall(r"Eval results for step \((\d+) / (\d+) \| Eval Loss: ([0-9.eE+\-]+)",
                       (run / "train.log").read_text(encoding="utf-8"))
    if losses:
        write_json(run / "loss_diagnostic.json", dict(loss=float(losses[-1][2]),
                   step=int(losses[-1][0]), evaluation=recipe["evaluation_split"],
                   note="Codec-token cross-entropy diagnostic, NOT PS voice points"))
    print("Diagnostic-only checkpoint:" if diagnostic else "Trained baseline-data TTS checkpoint:", run / "model")


def smoke_test(args):
    """Real codec -> trainer -> save/reload -> generation, on a few edge cases."""
    run = Path(args.run_dir).resolve()
    completed = run / "smoke_completed.json"
    if completed.exists():
        raise ValueError("This smoke test already completed; preserve its receipt or choose a new directory")
    train(args)
    receipt = json.loads((run / "smoke_training_completed.json").read_text(encoding="utf-8"))
    if receipt.get("full_baseline_data") or not receipt.get("diagnostic_only"):
        raise ValueError("Smoke-test receipt must explicitly identify diagnostic-only data")
    rows = read_csv(run / "train_population.csv")
    sample = min(rows, key=lambda r: len(r["transcript"]))
    sentences = run / "smoke_sentences.csv"
    write_csv(sentences, [dict(sentence_id="smoke_reload", text=sample["transcript"])],
              ["sentence_id", "text"])
    paths = json.loads((run / "local_paths.json").read_text(encoding="utf-8"))
    seconds = run_logged([sys.executable, str(HERE / "synthesize_dev.py"),
                    "--model", str(run / "model"),
                    "--description-tokenizer", paths["description_tokenizer"],
                    "--sentences", str(sentences), "--run-dir", str(run),
                    "--system", "smoke_reloaded", "--max-new-tokens", "128", "--allow-length-cap"],
                    run / "smoke_generation.log")
    generated = read_csv(run / "samples" / "smoke_reloaded" / "samples.csv")
    if len(generated) != 1 or sha256_file(run / generated[0]["audio_path"]) != generated[0]["audio_sha256"]:
        raise ValueError("Smoke generation did not produce its verified audio artifact")
    write_json(completed, dict(diagnostic_only=True, not_a_baseline_score=True,
               source_manifest_sha256=sha256_file(args.manifest),
               cases=len(rows), optimizer_steps=receipt["steps"],
               codec_and_batching=True, finite_nonzero_gradients=True,
               checkpoint_saved_and_reloaded=True, finite_waveform_generated=True,
               generation_seconds=seconds,
               note="Technical smoke test only. Training text and capped output do not measure held-out quality or prove every clip fits."))
    print("END-TO-END SMOKE TEST PASSED:", completed, flush=True)

def dev_text_template(args):
    path = Path(args.output)
    if path.exists():
        raise FileExistsError(path)
    write_csv(path, [{"sentence_id": f"dev_{i+1:03d}", "text": ""} for i in range(args.count)],
              ["sentence_id", "text"])
    print("Fill every text cell with native-checked, unseen Maithili text:", path)
    print("Do NOT use your 100 official held-out sentence contributions.")

def evaluation_dir(run_dir, name=None):
    run = Path(run_dir).resolve()
    if name is None:
        return run
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Use letters, numbers, underscores or hyphens for evaluation-name")
    return run / "evaluations" / name


def generate(args):
    require_gpu()
    run, sentences = Path(args.run_dir).resolve(), Path(args.sentences).resolve()
    evaluation = evaluation_dir(run, getattr(args, "evaluation_name", None))
    completed = json.loads((run / "training_completed.json").read_text(encoding="utf-8"))
    for name, digest in completed["weights"].items():
        if sha256_file(run / "model" / name) != digest:
            raise ValueError("Trained model hash mismatch")
    rows = read_csv(sentences)
    if not rows or any(not r.get("text", "").strip() or not re.fullmatch(r"[A-Za-z0-9_.-]+", r.get("sentence_id", "")) for r in rows):
        raise ValueError("Provide non-empty texts and safe sentence IDs (letters/digits/._-)")
    if len({r["sentence_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate sentence IDs")
    training_texts = {" ".join(r["transcript"].split()) for r in read_csv(run / "train_population.csv")}
    if any(" ".join(r["text"].split()) in training_texts for r in rows):
        raise ValueError("A listening sentence matches training text; supply unseen development text")
    paths = json.loads((run / "local_paths.json").read_text(encoding="utf-8"))
    if not Path(paths["description_tokenizer"]).exists():
        raise ValueError("Description tokenizer cache moved; rerun train-baseline unchanged to restore paths")
    selection_path = evaluation / "listening_selection.json"
    selection = dict(sentences_sha256=sha256_file(sentences), seed=args.seed, system="baseline_tts",
                     generation_mode=getattr(args, "generation_mode", "checkpoint"),
                     max_new_tokens=getattr(args, "max_new_tokens", 2048))
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError("Listening set/settings changed; choose a new --evaluation-name to reuse this model")
    write_json(selection_path, selection)
    if not (evaluation / "samples" / "baseline_tts" / "samples.csv").exists():
        run_logged([sys.executable, str(HERE / "synthesize_dev.py"), "--model", str(run / "model"),
                    "--description-tokenizer", paths["description_tokenizer"], "--sentences", str(sentences),
                    "--run-dir", str(evaluation), "--system", "baseline_tts", "--seed", str(args.seed),
                    "--generation-mode", selection["generation_mode"],
                    "--max-new-tokens", str(selection["max_new_tokens"])],
                   evaluation / "generation.log", cwd=HERE)
    review = evaluation / "tts_review"
    if not review.exists():
        create_tts_review(evaluation, seed=args.seed, systems=("baseline_tts",))
    print("TTS audio and listener sheets:", review)
    print("This is TTS-only development listening, not the official enrolled-speaker CMOS evaluation.")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-training-data", help="CPU-only schema, population and first-clip decode check; no model download")
    check.add_argument("--run-dir", required=True)
    check.set_defaults(handler=lambda a: check_training_data(a.run_dir))
    t = commands.add_parser("train-baseline", help="Train the Part 1 TTS control on every prescribed baseline pair")
    t.add_argument("--manifest", required=True)
    t.add_argument("--run-dir", required=True)
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--max-steps", type=int)
    t.add_argument("--train-last-layers", type=int, default=1)
    t.add_argument("--learning-rate", type=float, default=1e-5)
    t.add_argument("--accumulation-steps", type=int, default=8)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--prepare-only", action="store_true",
                   help="Verify inputs, download pinned weights and write configuration; stop before codec/GPU training")
    t.set_defaults(handler=train)
    smoke = commands.add_parser("smoke-test", help="Diagnostic edge cases: real encoding, backward, save/reload and short synthesis")
    smoke.add_argument("--manifest", required=True)
    smoke.add_argument("--run-dir", required=True)
    smoke.add_argument("--train-last-layers", type=int, default=1)
    smoke.set_defaults(handler=smoke_test, diagnostic=True, epochs=1, max_steps=None,
                       accumulation_steps=1, learning_rate=1e-5, seed=42, prepare_only=False)
    d = commands.add_parser("dev-text-template")
    d.add_argument("--output", required=True)
    d.add_argument("--count", type=int, default=8)
    d.set_defaults(handler=dev_text_template)
    g = commands.add_parser("generate-baseline")
    g.add_argument("--run-dir", required=True)
    g.add_argument("--sentences", required=True)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--evaluation-name", help="New development round using the same trained model")
    g.add_argument("--generation-mode", choices=("checkpoint", "greedy"), default="checkpoint")
    g.add_argument("--max-new-tokens", type=int, default=2048)
    g.set_defaults(handler=generate)
    s = commands.add_parser("score-tts")
    s.add_argument("--run-dir", required=True)
    s.add_argument("--evaluation-name")
    s.set_defaults(handler=lambda a: print(json.dumps(score_tts_review(evaluation_dir(a.run_dir, a.evaluation_name)), indent=2)))
    return p


def main():
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    args = parser().parse_args()
    for name in ("epochs", "max_steps", "train_last_layers", "accumulation_steps", "count"):
        value = getattr(args, name, None)
        if value is not None and value <= 0:
            raise ValueError(f"{name} must be positive")
    args.handler(args)


if __name__ == "__main__":
    main()
