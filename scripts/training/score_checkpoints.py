#!/usr/bin/env python3
"""Fixed-seed dev loss of an arm's init model and every LoRA checkpoint (omnivoice env, one GPU).

Same method as the team's 37 h run (eval_devloss_fixed.py): the trainer's built-in eval redraws masking/prompt/
condition-drop on every call, so its dev loss swings ~0.5. Here the trainer's own processor + collator build the dev
batches ONCE per seed (num_workers=0, seeded python/numpy/torch RNG) and the same cached batches go to every model.
Loss = the model's own training loss, mean over batches. fp32, no autocast. Writes
<arm_dir>/eval/devloss_fixed_seed.csv (checkpoint, seed, dev_loss); part2_arm.py pick chooses from it.

  python -B scripts/training/score_checkpoints.py --arm configs/part2_voice/arm_A.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

SEEDS = [101, 102, 103, 104, 105]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, type=Path)
    a = ap.parse_args(argv)
    arm = json.loads(a.arm.read_text(encoding="utf-8"))
    d = Path(os.path.expanduser(arm["arm_dir"]))
    init = Path(os.path.expanduser(arm["init_model"]))

    import numpy as np
    import torch
    from omnivoice.data.batching import StreamLengthGroupDataset
    from omnivoice.data.collator import PaddingDataCollator
    from omnivoice.data.dataset import WebDatasetReader, prepare_data_manifests_from_json
    from omnivoice.data.processor import OmniVoiceSampleProcessor
    from omnivoice.models.omnivoice import OmniVoice
    from omnivoice.training.config import TrainingConfig
    from peft import PeftModel
    from transformers import AutoTokenizer

    dev = torch.device("cuda")
    cfg = TrainingConfig.from_json(str(d / "train_config.json"))
    _, dev_manifests = prepare_data_manifests_from_json(str(d / "data_config.json"))
    tok = AutoTokenizer.from_pretrained(str(init))
    processor = OmniVoiceSampleProcessor(
        text_tokenizer=tok, num_channels=cfg.num_audio_codebook, audio_mask_id=cfg.audio_mask_id,
        prompt_ratio_range=cfg.prompt_ratio_range, mask_ratio_range=cfg.mask_ratio_range,
        drop_cond_ratio=cfg.drop_cond_ratio, language_ratio=cfg.language_ratio, use_pinyin_ratio=cfg.use_pinyin_ratio,
        instruct_ratio=cfg.instruct_ratio, only_instruct_ratio=cfg.only_instruct_ratio)
    collate = PaddingDataCollator(processor, cfg.batch_tokens)

    def make_batches(seed):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)  # noqa: E702
        ds = StreamLengthGroupDataset(WebDatasetReader(manifests=dev_manifests, evaluation=True),
                                      batch_duration=cfg.batch_tokens, min_length=cfg.min_sample_tokens,
                                      max_length=cfg.max_sample_tokens, max_sample=cfg.max_batch_size,
                                      processor=processor, length_fn=lambda s: s["length"])
        return list(torch.utils.data.DataLoader(ds, batch_size=None, num_workers=0, collate_fn=collate))

    batches = {s: make_batches(s) for s in SEEDS}
    again = make_batches(SEEDS[0])
    if not all(all(torch.equal(x[k], y[k]) for k in x if torch.is_tensor(x[k])) for x, y in zip(batches[SEEDS[0]], again)):
        raise SystemExit("STOP: dev batch construction is not deterministic")

    @torch.no_grad()
    def score(model):
        model.eval()
        out = {}
        for s in SEEDS:
            losses = [model(**{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}).loss.float().item()
                      for b in batches[s]]
            out[s] = float(np.mean(losses))
        return out

    def load(ckpt=None):
        m = OmniVoice.from_pretrained(str(init), train=True, attn_implementation="sdpa", dtype=torch.float32)
        if ckpt is not None:
            m = PeftModel.from_pretrained(m, str(ckpt)).merge_and_unload()
        return m.to(dev)

    ckpts = sorted((p for p in (d / "exp").glob("checkpoint-*") if (p / "adapter_config.json").exists()),
                   key=lambda p: int(p.name.split("-")[1]))
    if not ckpts:
        raise SystemExit(f"STOP: no LoRA checkpoints in {d / 'exp'}")
    out = d / "eval" / "devloss_fixed_seed.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, ckpt in [("init", None)] + [(p.name, p) for p in ckpts]:
        t = time.time()
        m = load(ckpt)
        r = score(m)
        del m
        torch.cuda.empty_cache()
        rows += [dict(checkpoint=name, seed=s, dev_loss=round(v, 6)) for s, v in r.items()]
        print(f"{name:18s} mean {np.mean(list(r.values())):.4f}  ({time.time() - t:.0f}s)", flush=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["checkpoint", "seed", "dev_loss"])
        w.writeheader()
        w.writerows(rows)
    print("SCORE_CHECKPOINTS_DONE", out)


if __name__ == "__main__":
    main()
