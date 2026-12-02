#!/usr/bin/env python3
"""Run 2, GPU pass: second-model transcripts (w2v-BERT, inference only) + audio-quality features.

For each clip of a Run 1 tag (pool: only clips with lid_score >= --min-lid; calibration: all), on the same
VAD-trimmed span Run 1 used:
  w2v_greedy   dhasmana/Maithili-w2v-bert-2.0 (pinned revision), CTC greedy
  w2v_lm       same logits, beam search with the RESPIN Maithili KenLM (alpha 0.3, beta 2.0, beam 64)
  audio stats  span seconds, peak, clipped-sample fraction, RMS dBFS, SNR estimate (p90/p10 frame RMS)
Resumable journal per shard: runs/part1_data/<out-tag>/w2v_shard<i>of<n>.csv (fsync every 200 rows).
Use: CUDA_VISIBLE_DEVICES=g  .cache/venvs/asrtest/bin/python -B scripts/data/part1_run2_w2v.py \
         --run1-tag run1_pool_v1 --out-tag run2_pool_v1 --shard i --of n
"""
import argparse, csv, datetime, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

REPO = Path(os.environ.get("REPO", Path.home() / "HP-4"))
MODEL = "dhasmana/Maithili-w2v-bert-2.0"
LM = REPO / ".cache/models/respin_kenlm/mai.bin"
ALPHA, BETA, BEAM = 0.3, 2.0, 64
COLUMNS = ["source_id", "segment_id", "span_seconds", "peak", "clip_frac", "rms_dbfs", "snr_db",
           "w2v_greedy", "w2v_lm", "status", "error", "seconds"]
csv.field_size_limit(2**31 - 1)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def shard_of(sid, n):
    return int(hashlib.sha256(sid.encode()).hexdigest(), 16) % n


def audio_stats(x, rate=16000):
    frame = int(0.025 * rate)
    n = len(x) // frame
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12) if n else np.array([1e-6])
    p10, p90 = np.percentile(rms, 10), np.percentile(rms, 90)
    return dict(span_seconds=round(len(x) / rate, 3), peak=round(float(np.max(np.abs(x))) if len(x) else 0.0, 4),
                clip_frac=round(float(np.mean(np.abs(x) >= 0.999)) if len(x) else 0.0, 6),
                rms_dbfs=round(float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)), 2),
                snr_db=round(float(20 * np.log10((p90 + 1e-9) / (p10 + 1e-9))), 2))


def jobs(run1_tag, min_lid):
    run = REPO / "runs/part1_data" / run1_tag / "merged/candidates_all.csv"
    plan = json.loads((REPO / "runs/part1_data" / run1_tag / "plan.json").read_text(encoding="utf-8"))
    calibration = plan["source"] == "calibration"
    den = json.loads((REPO / "configs/part1_data/denoising.json").read_text(encoding="utf-8-sig"))
    inventory = REPO / den["manifest_dir"] / "source_inventory.csv"
    with open(run, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("source_id")]
    keep = {r["source_id"]: r for r in rows if r.get("respin_status") == "scored"
            and (calibration or float(r["lid_score"]) >= min_lid)}
    paths = {}
    with open(inventory, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["source_id"] in keep:
                paths[r["source_id"]] = r["audio_path"]
    return [(sid, r["segment_id"], REPO / paths[sid], int(float(r["start_ms"] or 0)), int(float(r["end_ms"] or 0)))
            for sid, r in sorted(keep.items()) if sid in paths]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run1-tag", required=True)
    ap.add_argument("--out-tag", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--min-lid", type=float, default=0.4)
    args = ap.parse_args()
    import soundfile as sf, torch
    from huggingface_hub import model_info
    from transformers import AutoModelForCTC, AutoProcessor
    from pyctcdecode import build_ctcdecoder
    out = REPO / "runs/part1_data" / args.out_tag
    out.mkdir(parents=True, exist_ok=True)
    journal = out / f"w2v_shard{args.shard}of{args.of}.csv"
    done = set()
    if journal.exists():
        with open(journal, encoding="utf-8", newline="") as f:
            done = {r["source_id"] for r in csv.DictReader(f) if r.get("status") in ("complete", "audio_error")}
    todo = [j for j in jobs(args.run1_tag, args.min_lid) if shard_of(j[0], args.of) == args.shard and j[0] not in done]
    print(f"[{now()}] shard {args.shard}/{args.of}: {len(todo)} clips to do, {len(done)} already done", flush=True)
    info = model_info(MODEL)
    proc = AutoProcessor.from_pretrained(MODEL, revision=info.sha)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCTC.from_pretrained(MODEL, revision=info.sha).to(dev).eval()
    vocab = proc.tokenizer.get_vocab()
    labels = [""] * len(vocab)
    for tok, i in vocab.items():
        if i < len(labels):
            labels[i] = tok
    pad, delim = proc.tokenizer.pad_token, getattr(proc.tokenizer, "word_delimiter_token", "|") or "|"
    labels = ["" if t == pad else " " if t == delim else t for t in labels]
    decoder = build_ctcdecoder(labels, kenlm_model_path=str(LM), alpha=ALPHA, beta=BETA)
    meta = out / "w2v_run.json"
    record = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
    record.update(model=MODEL, revision=info.sha, created=str(info.created_at), lm=str(LM), alpha=ALPHA, beta=BETA,
                  beam=BEAM, min_lid=args.min_lid, run1_tag=args.run1_tag)
    record.setdefault("shards", {})[f"{args.shard}of{args.of}"] = dict(started_utc=now(), todo=len(todo), device=dev)
    meta.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    new = not journal.exists()
    t_start = time.time()
    with open(journal, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        for k, (sid, seg, path, s_ms, e_ms) in enumerate(todo, 1):
            t0 = time.time()
            row = dict.fromkeys(COLUMNS, "")
            row.update(source_id=sid, segment_id=seg, status="complete")
            try:
                data, rate = sf.read(str(path), dtype="float32", always_2d=True)
                x = data.mean(axis=1)
                if rate != 16000:
                    import torchaudio
                    x = torchaudio.functional.resample(torch.from_numpy(x)[None], rate, 16000)[0].numpy()
                if e_ms > s_ms:
                    x = x[int(s_ms * 16): int(e_ms * 16)]
                row.update(audio_stats(x))
                inputs = proc(x, sampling_rate=16000, return_tensors="pt").to(dev)
                with torch.inference_mode():
                    logits = model(**inputs).logits[0].float().cpu()
                row["w2v_greedy"] = proc.batch_decode(torch.argmax(logits, dim=-1)[None].numpy())[0]
                row["w2v_lm"] = decoder.decode(torch.log_softmax(logits, dim=-1).numpy(), beam_width=BEAM)
            except Exception as exc:  # recorded per clip; rerun retries only "error" rows
                row.update(status="error", error=f"{type(exc).__name__}: {exc}"[:200])
            row["seconds"] = round(time.time() - t0, 3)
            w.writerow(row)
            if k % 200 == 0:
                f.flush()
                os.fsync(f.fileno())
                rate_cps = k / (time.time() - t_start)
                print(f"[{now()}] shard {args.shard}: {k}/{len(todo)} ({rate_cps:.1f} clips/s, "
                      f"~{(len(todo) - k) / rate_cps / 3600:.2f} h left)", flush=True)
        f.flush()
        os.fsync(f.fileno())
    record = json.loads(meta.read_text(encoding="utf-8"))
    record["shards"][f"{args.shard}of{args.of}"].update(ended_utc=now(), seconds=round(time.time() - t_start, 1))
    meta.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"[{now()}] shard {args.shard}: done", flush=True)


if __name__ == "__main__":
    main()
