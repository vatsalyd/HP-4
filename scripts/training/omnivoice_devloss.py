#!/usr/bin/env python3
"""Fixed-seed dev loss for OmniVoice fine-tune checkpoints; picks the checkpoint for the Part 1 voice.

Same method as the 16-17 Nov run (omnivoice_ft/eval_devloss_fixed.py), with paths and runs as arguments:
the trainer's own processor + collator build the dev batches once per seed (seeds 101-105, num_workers=0,
seeded python/numpy/torch RNG) and the SAME cached batches score every model, in fp32. Loss = the model's
training loss averaged over batches, as Trainer.evaluate. The raw base model is scored first and again last;
the two must be identical. The dev set is the 66 native-gold calibration clips (scripts/data/build_omnivoice_jsonl.py
dev), never the team's contributed sentences.

Selection rule (the same for the system and the voice-gain baseline): lowest mean dev loss over saved steps.

  python scripts/training/omnivoice_devloss.py --base <OmniVoice dir> --train-config <rendered lora json> \
      --data-config <rendered data_config.json> --out <dir> \
      --run lora_27k:lora:<exp dir>:250-3000/250 [--run full_27k:full:<exp dir>:500-3000/500 ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time

RUN_KINDS = ("lora", "full")
SEEDS = [101, 102, 103, 104, 105]


def parse_run(spec: str) -> tuple[str, str, str, list[int]]:
    """name:kind:exp_dir:first-last/step -> (name, kind, exp_dir, steps)."""
    try:
        name, kind, rest = spec.split(":", 2)
        exp_dir, rng = rest.rsplit(":", 1)
        span, every = rng.split("/")
        first, last = (int(x) for x in span.split("-"))
        every = int(every)
    except ValueError:
        raise ValueError(f"bad --run {spec!r}; expected name:kind:exp_dir:first-last/step")
    if kind not in RUN_KINDS:
        raise ValueError(f"run kind must be one of {RUN_KINDS}, got {kind!r}")
    if every <= 0 or first <= 0 or last < first:
        raise ValueError(f"bad step range in {spec!r}")
    return name, kind, exp_dir, list(range(first, last + 1, every))


def best_step(summary: list[dict], run: str) -> dict:
    rows = [r for r in summary if r["run"] == run]
    if not rows:
        raise ValueError(f"no rows for run {run}")
    return min(rows, key=lambda r: (r["mean_dev_loss"], r["step"]))  # ties -> earlier step


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="raw OmniVoice model folder (k2-fsa/OmniVoice @ c5fdb5cc)")
    ap.add_argument("--train-config", required=True, help="training config whose data-side settings build batches")
    ap.add_argument("--data-config", required=True)
    ap.add_argument("--run", action="append", required=True, help="name:kind:exp_dir:first-last/step")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    runs = [parse_run(s) for s in a.run]

    import numpy as np
    import torch
    from omnivoice.models.omnivoice import OmniVoice
    from omnivoice.training.config import TrainingConfig
    from omnivoice.data.processor import OmniVoiceSampleProcessor
    from omnivoice.data.dataset import WebDatasetReader, prepare_data_manifests_from_json
    from omnivoice.data.batching import StreamLengthGroupDataset
    from omnivoice.data.collator import PaddingDataCollator
    from transformers import AutoTokenizer

    dev = torch.device("cuda")
    cfg = TrainingConfig.from_json(a.train_config)
    _, dev_manifests = prepare_data_manifests_from_json(a.data_config)
    tok = AutoTokenizer.from_pretrained(a.base)
    processor = OmniVoiceSampleProcessor(
        text_tokenizer=tok, num_channels=cfg.num_audio_codebook, audio_mask_id=cfg.audio_mask_id,
        prompt_ratio_range=cfg.prompt_ratio_range, mask_ratio_range=cfg.mask_ratio_range,
        drop_cond_ratio=cfg.drop_cond_ratio, language_ratio=cfg.language_ratio, use_pinyin_ratio=cfg.use_pinyin_ratio,
        instruct_ratio=cfg.instruct_ratio, only_instruct_ratio=cfg.only_instruct_ratio)
    collate = PaddingDataCollator(processor, cfg.batch_tokens)

    def make_batches(seed):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        ds = StreamLengthGroupDataset(WebDatasetReader(manifests=dev_manifests, evaluation=True),
                                      batch_duration=cfg.batch_tokens, min_length=cfg.min_sample_tokens,
                                      max_length=cfg.max_sample_tokens, max_sample=cfg.max_batch_size,
                                      processor=processor, length_fn=lambda s: s["length"])
        loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=0, collate_fn=collate)
        return [b for b in loader]

    batches = {s: make_batches(s) for s in SEEDS}
    again = make_batches(SEEDS[0])
    same = all(all(torch.equal(x[k], y[k]) for k in x if torch.is_tensor(x[k])) for x, y in zip(batches[SEEDS[0]], again))
    print("cached dev batches per seed:", {s: len(b) for s, b in batches.items()}, "| deterministic:", same, flush=True)
    if not same:
        sys.exit("STOP: dev batch construction is not deterministic")

    @torch.no_grad()
    def score(model):
        model.eval()
        out = {}
        for s in SEEDS:
            losses = []
            for b in batches[s]:
                b = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
                losses.append(model(**b).loss.float().item())
            out[s] = float(np.mean(losses))
        return out

    def load_base():
        return OmniVoice.from_pretrained(a.base, train=True, attn_implementation="sdpa", dtype=torch.float32).to(dev)

    def load(kind, exp_dir, step):
        ckpt = os.path.join(exp_dir, f"checkpoint-{step}")
        if not os.path.isdir(ckpt):
            sys.exit(f"STOP: missing checkpoint {ckpt}")
        if kind == "lora":
            from peft import PeftModel
            m = OmniVoice.from_pretrained(a.base, train=True, attn_implementation="sdpa", dtype=torch.float32)
            return PeftModel.from_pretrained(m, ckpt).merge_and_unload().to(dev)
        return OmniVoice.from_pretrained(ckpt, train=True, attn_implementation="sdpa", dtype=torch.float32).to(dev)

    jobs = [("base", 0, load_base)]
    for name, kind, exp_dir, steps in runs:
        jobs += [(name, s, (lambda k=kind, e=exp_dir, s=s: load(k, e, s))) for s in steps]
    jobs.append(("base_repeat", 0, load_base))

    rows = []
    for run, step, loader in jobs:
        t = time.time()
        m = loader()
        r = score(m)
        del m
        torch.cuda.empty_cache()
        rows += [dict(run=run, step=step, seed=s, dev_loss=round(v, 6)) for s, v in r.items()]
        print(f"{run:12s} step {step:5d}  mean {np.mean(list(r.values())):.4f}  ({time.time() - t:.0f}s)", flush=True)

    base = {r["seed"]: r["dev_loss"] for r in rows if r["run"] == "base"}
    rep = {r["seed"]: r["dev_loss"] for r in rows if r["run"] == "base_repeat"}
    if base != rep:
        sys.exit("STOP: base model scored differently on its repeat; the evaluation is not deterministic")
    summary = []
    for name, _, _, steps in runs:
        for step in steps:
            v = {r["seed"]: r["dev_loss"] for r in rows if r["run"] == name and r["step"] == step}
            d = [v[s] - base[s] for s in SEEDS]
            summary.append(dict(run=name, step=step, mean_dev_loss=round(float(np.mean(list(v.values()))), 4),
                                sd_over_seeds=round(float(np.std(list(v.values()), ddof=1)), 4),
                                delta_vs_base=round(float(np.mean(d)), 4), delta_min=round(min(d), 4),
                                delta_max=round(max(d), 4)))
    os.makedirs(a.out, exist_ok=True)
    for fn, data in (("devloss_fixed_seed.csv", rows), ("devloss_fixed_seed_summary.csv", summary)):
        with open(os.path.join(a.out, fn), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(data[0]))
            w.writeheader()
            w.writerows(data)
    chosen = {name: best_step(summary, name) for name, _, _, _ in runs}
    json.dump(dict(seeds=SEEDS, precision="fp32", base_mean=round(float(np.mean(list(base.values()))), 4),
                   selection_rule="lowest mean dev loss over saved steps; ties -> earlier step", chosen=chosen),
              open(os.path.join(a.out, "devloss_selection.json"), "w"), indent=1)
    for name, best in chosen.items():
        print(f"BEST {name}: step {best['step']}  mean {best['mean_dev_loss']}  delta vs base {best['delta_vs_base']}")
    print("EVAL_DONE")


if __name__ == "__main__":
    main()
