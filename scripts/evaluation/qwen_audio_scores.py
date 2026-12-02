#!/usr/bin/env python3
"""Qwen2-Audio quality signals for every generated clip of a probe (GPU; inputs to best_of_n.py).

Same prompts and arithmetic as the team's selection notebook: Qwen2-Audio-7B-Instruct in 4-bit (bitsandbytes NF4,
fp16 compute), greedy, no sampling.
  margins  for each question, logit("Yes") - logit("No") at the first answer token, times the question's sign, so
           higher = better for all five (robotic / noisy / pacing ask about a defect and are flipped).
  nll      mean negative log-likelihood of the clip's target text after "Transcribe the speech exactly." (lower =
           better). Recorded for analysis; the notebook's selectors do not use it.
Appends one row per clip to <probe>/qwen_scores.csv and skips clips already there (resumable). The model snapshot's
revision is written to <probe>/qwen_scores.json.

  python -B scripts/evaluation/qwen_audio_scores.py --config configs/part2_voice/best_of_5.json --probe-dir <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

QUESTIONS = {
    "natural": ("Does this speech sound natural and human-like?", +1),
    "clear": ("Is the pronunciation clear and easy to understand?", +1),
    "robotic": ("Does this speech sound robotic or synthetic?", -1),
    "noisy": ("Does this audio contain noise, glitches or distortion?", -1),
    "pacing": ("Does the speech have unnatural pauses or rushed pacing?", -1),
}
COLUMNS = ["arm", "item_id", *QUESTIONS, "nll"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--probe-dir", required=True, type=Path)
    ap.add_argument("--qwen", default="Qwen/Qwen2-Audio-7B-Instruct", help="hub id or local snapshot dir")
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))

    import librosa
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2AudioForConditionalGeneration

    snap = a.qwen if Path(a.qwen).is_dir() else snapshot_download(a.qwen)
    processor = AutoProcessor.from_pretrained(snap)
    qwen = Qwen2AudioForConditionalGeneration.from_pretrained(
        snap, device_map="auto",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)).eval()
    sr = processor.feature_extractor.sampling_rate
    (a.probe_dir / "qwen_scores.json").write_text(json.dumps(dict(
        model=a.qwen, snapshot=str(snap), revision=Path(snap).name, quantization="bnb 4-bit, fp16 compute",
        questions=QUESTIONS), indent=1), encoding="utf-8")

    def prep(text, wav):
        try:
            return processor(text=text, audio=[wav], return_tensors="pt", padding=True).to(qwen.device)
        except TypeError:  # older transformers name the argument 'audios'
            return processor(text=text, audios=[wav], return_tensors="pt", padding=True).to(qwen.device)

    def make_prompt(path, question):
        conv = [{"role": "user", "content": [{"type": "audio", "audio_url": str(path)},
                                             {"type": "text", "text": question}]}]
        return processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)

    yes_id = processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = processor.tokenizer.encode("No", add_special_tokens=False)[0]

    def margin(path, wav, question):
        inp = prep(make_prompt(path, question + " Answer Yes or No."), wav)
        with torch.no_grad():
            lg = qwen(**inp).logits[0, -1].float()
        return float(lg[yes_id] - lg[no_id])

    def nll(path, wav, text):
        prompt = make_prompt(path, "Transcribe the speech exactly.")
        n_p = prep(prompt, wav).input_ids.shape[1]
        inp = prep(prompt + text, wav)
        with torch.no_grad():
            logits = qwen(**inp).logits[0].float()
        ids = inp.input_ids[0]
        logp = torch.log_softmax(logits[n_p - 1:-1], dim=-1)
        return float(-logp.gather(1, ids[n_p:].unsqueeze(1)).squeeze(1).mean())

    out = a.probe_dir / "qwen_scores.csv"
    done = set()
    if out.exists():
        with open(out, encoding="utf-8", newline="") as f:
            done = {(r["arm"], r["item_id"]) for r in csv.DictReader(f)}
    new_file = not out.exists()
    n = 0
    with open(out, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        if new_file:
            w.writeheader()
        for arm in cfg["arms"]:
            for rec in sorted((a.probe_dir / "out" / arm["name"]).glob("*.json")):
                r = json.loads(rec.read_text(encoding="utf-8"))
                if r["status"] != "ok" or (arm["name"], r["item_id"]) in done:
                    continue
                path = rec.with_suffix(".wav")
                wav, _ = librosa.load(path, sr=sr)
                row = dict(arm=arm["name"], item_id=r["item_id"],
                           **{k: round(margin(path, wav, q) * s, 4) for k, (q, s) in QUESTIONS.items()},
                           nll=round(nll(path, wav, r["text"]), 4))
                w.writerow(row)
                f.flush()
                n += 1
                if n % 50 == 0:
                    print(f"{n} clips scored", flush=True)
    print(f"QWEN_DONE {n} new clips -> {out}")


if __name__ == "__main__":
    sys.exit(main())
