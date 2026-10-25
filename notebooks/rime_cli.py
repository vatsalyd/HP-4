"""SSH-friendly entry points. Heavy libraries are imported only by relevant commands."""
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
    make_training_config, prepare_audiofolder, read_csv, run_logged,
    score_pair_review, score_tts_review, sha256_file, validate_manifest,
    write_csv, write_json,
)

HERE = Path(__file__).resolve().parent


def authenticate():
    from huggingface_hub import HfApi
    if not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = getpass.getpass("Hugging Face read token (hidden): ").strip()
    if not os.environ["HF_TOKEN"]:
        raise ValueError("Accept repository access and supply a Hugging Face read token")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.whoami()
    return api


def build(args):
    output = Path(args.output).resolve()
    mode = "dev" if args.dev_pairs else "full"
    name = "dev_baseline_pipeline_manifest.csv" if mode == "dev" else "baseline_pipeline_manifest.csv"
    manifest = output / name
    if manifest.exists():
        summary = json.loads(manifest.with_suffix(".summary.json").read_text(encoding="utf-8"))
        if summary["source_revision"] != VAANI_REVISION or summary["mode"] != mode:
            raise ValueError("Existing manifest has another source/mode; use a new output folder")
        validate_manifest(manifest)
        if sha256_file(manifest) != summary["manifest_sha256"]:
            raise ValueError("Existing manifest hash mismatch")
        print("Reusing verified manifest:", manifest)
    else:
        from datasets import Audio, load_dataset
        api = authenticate()
        info = api.dataset_info(VAANI_REPO, revision=VAANI_REVISION)
        if info.sha != VAANI_REVISION:
            raise ValueError("Unexpected dataset revision")
        card = info.card_data.to_dict()
        metadata = next(c for c in card["dataset_info"] if c["config_name"] == "audio/Maithili")
        expected = next(s["num_examples"] for s in metadata["splits"] if s["name"] == "train")
        files = sorted(p for p in api.list_repo_files(VAANI_REPO, repo_type="dataset", revision=VAANI_REVISION)
                       if p.startswith(VAANI_PREFIX + "train-") and p.endswith(".parquet"))
        if not files:
            raise ValueError("No pinned Maithili shards found")
        write_json(output / "source.json", dict(repo=VAANI_REPO, revision=VAANI_REVISION,
                   expected_rows=expected, files=files, loader="explicit pinned Maithili Parquet shards"))
        print(f"Mode={mode}; pinned shards={len(files)}; source rows={expected:,}", flush=True)
        urls = [f"hf://datasets/{VAANI_REPO}@{VAANI_REVISION}/{p}" for p in files]
        source = load_dataset("parquet", data_files={"train": urls}, split="train",
                              streaming=True, token=os.environ["HF_TOKEN"])
        required = {"audio", "transcript", "speakerID", "UtteranceSequenceID", "language"}
        if source.features is None or not required <= set(source.features):
            raise ValueError(f"Unexpected source schema: {source.features}")
        source = source.cast_column("audio", Audio(decode=False))
        manifest, summary = build_manifest(source, output, mode=mode,
                                           max_pairs=args.dev_pairs or 300,
                                           expected_source_rows=expected, source_files=files)
        validate_manifest(manifest)
    print(json.dumps({k: v for k, v in summary.items() if k != "source_files"}, indent=2))
    if not (output / "pair_review").exists():
        create_pair_review(manifest, count=args.review_pairs, seed=args.review_seed)
    print("Manifest:", manifest)
    print("Native review sheets:", output / "pair_review")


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


def pinned_model(run, api):
    from huggingface_hub import snapshot_download
    pins_path = run / "source_pins.json"
    existing = json.loads(pins_path.read_text(encoding="utf-8")) if pins_path.exists() else None
    model = Path(snapshot_download(MODEL_REPO, revision=MODEL_REVISION,
                 token=os.environ["HF_TOKEN"], allow_patterns=["*.json", "*.model", "*.safetensors", "*.txt"]))
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    desc_repo = config["text_encoder"]["_name_or_path"]
    desc_revision = existing["description_tokenizer_revision"] if existing else api.model_info(desc_repo).sha
    description = Path(snapshot_download(desc_repo, revision=desc_revision,
                       token=os.environ["HF_TOKEN"], allow_patterns=["*.json", "*.model", "*.txt"]))
    pins = dict(base_model=MODEL_REPO, base_model_revision=MODEL_REVISION,
                official_training_commit=PARLER_COMMIT,
                description_tokenizer=desc_repo, description_tokenizer_revision=desc_revision,
                low_vram_wrapper_sha256=sha256_file(HERE / "train_12gb.py"),
                data_and_config_helper_sha256=sha256_file(HERE / "rime_dev.py"))
    if existing and existing != pins:
        raise ValueError("Source/checkpoint pins changed; start a new run")
    write_json(pins_path, pins)
    write_json(run / "local_paths.json", dict(model=str(model), description_tokenizer=str(description)))
    return model, description, config


def train(args):
    torch = require_gpu()
    manifest, run = Path(args.manifest).resolve(), Path(args.run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    full = args.command == "train-baseline"
    api = authenticate()
    source = pin_training_source()
    model, description, model_config = pinned_model(run, api)
    dataset_dir = run / "audiofolder"
    if dataset_dir.exists():
        recipe = json.loads((run / "data_recipe.json").read_text(encoding="utf-8"))
        if (recipe["input_manifest_sha256"] != sha256_file(manifest)
                or recipe.get("full_baseline_data", False) != full
                or recipe["seed"] != args.seed):
            raise ValueError("Existing run has a different data recipe; use a new run directory")
        if not full and recipe["dev_fraction_by_speaker"] != args.dev_fraction:
            raise ValueError("Development split changed")
        validate_manifest(manifest)
    else:
        dataset_dir, recipe = prepare_audiofolder(manifest, run, seed=args.seed,
                               dev_fraction=args.dev_fraction, full_baseline=full)
    from datasets import load_dataset, load_from_disk
    from transformers import AutoTokenizer
    raw = load_dataset(str(dataset_dir), "default")
    for split, file in (("train", "train_population.csv"), ("validation", "validation_population.csv")):
        population = read_csv(run / file)
        expected = {r["pair_id"]: r["transcript"] for r in population}
        if len(raw[split]) != len(population) or dict(zip(raw[split]["id"], raw[split]["text"])) != expected:
            raise ValueError("AudioFolder does not match the exact recorded population")
    steps = args.max_steps or math.ceil(recipe["train_pairs"] / args.accumulation_steps) * args.epochs
    dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float32"
    config = make_training_config(run, dataset_dir, model, description, recipe,
                    max_steps=steps, learning_rate=args.learning_rate,
                    accumulation_steps=args.accumulation_steps, seed=args.seed, dtype=dtype)
    config.update(attn_implementation="sdpa", cross_attention_implementation_strategy="always_sdpa",
                  save_steps=min(100, steps), eval_steps=steps)
    policy = dict(last_decoder_layers=args.train_last_layers, full_baseline_data=full,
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
            if len(row["labels"][0]) + len(row["prompt_input_ids"]) >= model_config["decoder"]["max_position_embeddings"]:
                raise ValueError("An eligible pair exceeds the model context. Do not silently truncate/drop it; revise the training method.")
    completed_path = run / "training_completed.json"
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
               steps=steps, full_baseline_data=full, wall_seconds_this_invocation=seconds,
               weights={p.name: sha256_file(p) for p in weights},
               note="Baseline-data TTS stage. Use the same full backend/enrollment for the formal voice comparison."))
    losses = re.findall(r"Eval results for step \((\d+) / (\d+) \| Eval Loss: ([0-9.eE+\-]+)",
                       (run / "train.log").read_text(encoding="utf-8"))
    if losses:
        write_json(run / "loss_diagnostic.json", dict(loss=float(losses[-1][2]),
                   step=int(losses[-1][0]), evaluation=recipe["evaluation_split"],
                   note="Codec-token cross-entropy diagnostic, NOT PS voice points"))
    print("Trained baseline-data TTS checkpoint:", run / "model")


def dev_text_template(args):
    path = Path(args.output)
    if path.exists():
        raise FileExistsError(path)
    write_csv(path, [{"sentence_id": f"dev_{i+1:03d}", "text": ""} for i in range(args.count)],
              ["sentence_id", "text"])
    print("Fill every text cell with native-checked, unseen Maithili text:", path)
    print("Do NOT use your 100 official held-out sentence contributions.")


def generate(args):
    require_gpu()
    run, sentences = Path(args.run_dir).resolve(), Path(args.sentences).resolve()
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
    selection_path = run / "listening_selection.json"
    selection = dict(sentences_sha256=sha256_file(sentences), seed=args.seed, system="baseline_tts")
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError("Listening set/settings changed; use a new run for another experiment")
    write_json(selection_path, selection)
    if not (run / "samples" / "baseline_tts" / "samples.csv").exists():
        run_logged([sys.executable, str(HERE / "synthesize_dev.py"), "--model", str(run / "model"),
                    "--description-tokenizer", paths["description_tokenizer"], "--sentences", str(sentences),
                    "--run-dir", str(run), "--system", "baseline_tts", "--seed", str(args.seed)],
                   run / "generation.log", cwd=HERE)
    review = run / "tts_review"
    if not review.exists():
        create_tts_review(run, seed=args.seed, systems=("baseline_tts",))
    print("TTS audio and listener sheets:", review)
    print("This is TTS-only development listening, not the official enrolled-speaker CMOS evaluation.")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    build_p = commands.add_parser("build-baseline", help="Complete prescribed manifest by default")
    build_p.add_argument("--output", required=True)
    build_p.add_argument("--dev-pairs", type=int, help="Explicit PREFIX PILOT only; not the complete baseline")
    build_p.add_argument("--review-pairs", type=int, default=200)
    build_p.add_argument("--review-seed", type=int, default=20261025)
    build_p.set_defaults(handler=build)
    for name in ("train-baseline", "train-dev"):
        t = commands.add_parser(name, help="Train on all prescribed pairs" if name == "train-baseline" else "Separate speaker-disjoint dev experiment")
        t.add_argument("--manifest", required=True)
        t.add_argument("--run-dir", required=True)
        t.add_argument("--epochs", type=int, default=1)
        t.add_argument("--max-steps", type=int, help="Explicit training-budget override, recorded in policy")
        t.add_argument("--train-last-layers", type=int, default=2)
        t.add_argument("--learning-rate", type=float, default=1e-5)
        t.add_argument("--accumulation-steps", type=int, default=8)
        t.add_argument("--dev-fraction", type=float, default=0.2)
        t.add_argument("--seed", type=int, default=42)
        t.set_defaults(handler=train)
    s = commands.add_parser("score-pairs")
    s.add_argument("--manifest", required=True)
    s.set_defaults(handler=lambda a: print(json.dumps(score_pair_review(a.manifest), indent=2)))
    d = commands.add_parser("dev-text-template")
    d.add_argument("--output", required=True)
    d.add_argument("--count", type=int, default=8)
    d.set_defaults(handler=dev_text_template)
    g = commands.add_parser("generate-baseline")
    g.add_argument("--run-dir", required=True)
    g.add_argument("--sentences", required=True)
    g.add_argument("--seed", type=int, default=42)
    g.set_defaults(handler=generate)
    s = commands.add_parser("score-tts")
    s.add_argument("--run-dir", required=True)
    s.set_defaults(handler=lambda a: print(json.dumps(score_tts_review(a.run_dir), indent=2)))
    return p


def main():
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["WANDB_DISABLED"] = "true"
    args = parser().parse_args()
    for name in ("dev_pairs", "review_pairs", "epochs", "max_steps", "train_last_layers", "accumulation_steps", "count"):
        value = getattr(args, name, None)
        if value is not None and value <= 0:
            raise ValueError(f"{name} must be positive")
    args.handler(args)


if __name__ == "__main__":
    main()
