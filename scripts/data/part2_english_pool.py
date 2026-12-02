#!/usr/bin/env python3
"""Indian English training pool from Vaani audio/English, stage by stage (the Part 1 pipeline with English parts).

  lid      scripts/data/vaani_lid_check.py on the shards (MMS-LID per clip)             -> lid_clips.csv
  extract  clips with p(eng) >= min: 16 kHz mono WAV + one row each       (p1-asr venv)  -> items.csv, audio/
  vad      pyannote segmentation-3.0, trim first-to-last speech + pad, clipping share
                                                                     (p1-pyannote venv)  -> vad.csv, segments/
  asr      Whisper large-v3 (English forced) and SraVaani-1.0 on each segment  (omnivoice venv) -> asr.csv
  select   filters + tiers H+/H/A/B/C (rime.part1_data.english_pool)       (any python)  -> selection/
  gate     scripts/data/run_quality_gate_manifest.py on selection/manifest_final.csv (Part 1 audio gate)

Every stage appends to its CSV and skips what is already there, so rerunning the same command resumes. Each WAV
is hashed; a changed input stops the run. Paths in the CSVs are relative to --out (the gate's --audio-root).

  python -B scripts/data/part2_english_pool.py extract --config configs/part2_voice/english_pool_v1.json \
      --out <pool> --raw-dir <dir with audio/English/*.parquet> --lid-csv <lid_clips.csv> --shards 0 4 25
  python -B scripts/data/part2_english_pool.py vad    --config ... --out <pool> --vad-model-dir <segmentation-3.0>
  python -B scripts/data/part2_english_pool.py asr    --config ... --out <pool>
  python -B scripts/data/part2_english_pool.py select --config ... --out <pool>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.part1_data import english_pool as ep  # noqa: E402

ITEM_COLS = ["source_id", "shard", "row", "speaker_id", "gender", "state", "district", "duration", "p_eng",
             "human_transcript", "source_audio_sha256", "audio_path", "audio_sha256"]
VAD_COLS = ["source_id", "segment_id", "status", "failure_reason", "start_ms", "end_ms", "speech_seconds",
            "speech_regions", "clip_frac", "segment_path", "segment_sha256"]
ASR_COLS = ["source_id", "whisper_text", "sravaani_text", "status"]
MANIFEST_COLS = ["source_id", "segment_id", "audio_sha256", "audio_path", "start_ms", "end_ms", "speech_seconds",
                 "text", "text_source", "tier", "p_eng", "speaker_id", "state", "gender", "clip_frac"]


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def append_rows(path: Path, cols: list[str], rows: list[dict]) -> None:
    if not rows:
        return
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="raise")
        if new:
            w.writeheader()
        w.writerows(rows)
        f.flush()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256(path.read_bytes())


def join(out: Path) -> list[dict]:
    """items + vad + asr by source_id; a missing stage row stays empty (recorded as a reject reason later)."""
    vad = {r["source_id"]: r for r in read_csv(out / "vad.csv")}
    asr = {r["source_id"]: r for r in read_csv(out / "asr.csv")}
    rows = []
    for it in read_csv(out / "items.csv"):
        v, s = vad.get(it["source_id"], {}), asr.get(it["source_id"], {})
        rows.append(dict(it, segment_id=v.get("segment_id", ""), vad_status=v.get("status", ""),
                         start_ms=v.get("start_ms", ""), end_ms=v.get("end_ms", ""),
                         speech_seconds=v.get("speech_seconds", ""), clip_frac=v.get("clip_frac", ""),
                         whisper_text=s.get("whisper_text", ""), sravaani_text=s.get("sravaani_text", "")))
    return rows


def select(cfg: dict, out: Path) -> dict:
    """Filters and tiers for every item; writes selection/{clip_table,manifest_final}.csv and summary.json."""
    s = cfg["select"]
    table = []
    for x in join(out):
        x["human_text"] = ep.human_english(x["human_transcript"], s["min_latin_human"])
        table.append(dict(x, **ep.select_clip(x, s)))
    if not table:
        sys.exit("STOP: no items; run extract first")
    sel = out / "selection"
    sel.mkdir(parents=True, exist_ok=True)
    cols = list(table[0])
    with open(sel / "clip_table.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(table)
    keep = [x for x in table if x["tier"] in s["manifest_tiers"]]
    with open(sel / "manifest_final.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, MANIFEST_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(keep)
    hours = lambda xs: round(sum(float(x["speech_seconds"] or 0) for x in xs) / 3600, 3)  # noqa: E731
    by_state = Counter()
    for x in keep:
        by_state[x["state"]] += float(x["speech_seconds"] or 0)
    summary = dict(
        config_sha256=sha256(json.dumps(cfg, sort_keys=True).encode()), items=len(table),
        reasons=dict(Counter(x["reject_reason"] or "passed" for x in table)),
        tiers={t: dict(clips=sum(x["tier"] == t for x in table), hours=hours([x for x in table if x["tier"] == t]))
               for t in ("H+", "H", "A", "B", "C")},
        manifest=dict(clips=len(keep), hours=hours(keep), speakers=len({x["speaker_id"] for x in keep}),
                      sha256=sha256_file(sel / "manifest_final.csv")),
        hours_by_state={k: round(v / 3600, 3) for k, v in by_state.most_common()})
    (sel / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def stage_extract(a, cfg, out):
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    import torchaudio

    lid = {(r["shard"], int(r["row"])): r for r in read_csv(a.lid_csv)}
    done = {r["shard"] for r in read_csv(out / "items.csv")}
    rate, minp = cfg["audio"]["sample_rate"], cfg["lid"]["min_p_eng"]
    for i in a.shards:
        name = cfg["source"]["shard_pattern"].format(i=i)
        if name in done:
            continue
        path = a.raw_dir / cfg["source"]["prefix"] / name
        if not path.exists():
            sys.exit(f"STOP: shard missing: {path}")
        cols = ["audio", "duration", "speakerID", "gender", "state", "district", "transcript"]
        t = pq.read_table(path, columns=cols).to_pylist()
        rows = []
        for j, r in enumerate(t):
            ld = lid.get((name, j))
            if ld is None:
                sys.exit(f"STOP: no LID row for {name} row {j}; run vaani_lid_check.py on this shard first")
            if float(ld["p_lang"]) < minp:
                continue
            raw = r["audio"]["bytes"]
            x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
            y = torchaudio.functional.resample(torch.from_numpy(x.mean(1)), sr, rate).numpy() if sr != rate else x.mean(1)
            if not (y.size and np.isfinite(y).all()):
                sys.exit(f"STOP: empty or non-finite audio in {name} row {j}")
            sid = f"vaani_en_s{i:05d}_r{j:07d}"
            wav = out / "audio" / f"{sid}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(wav, y, rate, subtype="PCM_16")
            rows.append(dict(source_id=sid, shard=name, row=j, speaker_id=r["speakerID"], gender=r["gender"],
                             state=r["state"], district=r["district"], duration=r["duration"],
                             p_eng=ld["p_lang"], human_transcript=r["transcript"] or "",
                             source_audio_sha256=sha256(raw), audio_path=wav.relative_to(out).as_posix(),
                             audio_sha256=sha256_file(wav)))
        append_rows(out / "items.csv", ITEM_COLS, rows)
        print(f"extract {name}: {len(rows)} of {len(t)} clips kept (p_eng >= {minp})", flush=True)


def stage_vad(a, cfg, out):
    import soundfile as sf
    import torch
    from pyannote.audio import Model
    from pyannote.audio.pipelines import VoiceActivityDetection

    v = cfg["vad"]
    ckpt = a.vad_model_dir / "pytorch_model.bin"
    if not ckpt.exists():
        sys.exit(f"STOP: {ckpt} missing (pinned {v['model_repo']}@{v['revision']})")
    if not torch.cuda.is_available():
        sys.exit("STOP: CUDA not available; the VAD stage does not fall back to CPU")
    (out / "vad_model.json").write_text(json.dumps(dict(v, checkpoint_sha256=sha256_file(ckpt))), encoding="utf-8")
    pipe = VoiceActivityDetection(segmentation=Model.from_pretrained(str(ckpt)))
    pipe.instantiate(dict(min_duration_on=v["min_duration_on"], min_duration_off=v["min_duration_off"]))
    pipe.to(torch.device("cuda"))
    done = {r["source_id"] for r in read_csv(out / "vad.csv")}
    todo = [it for it in read_csv(out / "items.csv") if it["source_id"] not in done]
    batch = []
    for k, it in enumerate(todo, 1):
        sid, path = it["source_id"], out / it["audio_path"]
        row = dict.fromkeys(VAD_COLS, "")
        row.update(source_id=sid, segment_id=f"{sid}#seg_0", status="failed")
        if sha256_file(path) != it["audio_sha256"]:
            sys.exit(f"STOP: audio changed since extract: {path}")
        try:
            x, rate = sf.read(path, dtype="float32")
            ann = pipe({"waveform": torch.from_numpy(x)[None], "sample_rate": rate})
            regions = [(s.start, s.end) for s in ann.get_timeline().support()]
            span = ep.trim_span(regions, v["pad_seconds"], rate, len(x))
            if span is None:
                row.update(status="vad_empty", failure_reason="no_speech_detected", speech_seconds="0.000",
                           speech_regions=0)
            else:
                seg = out / "segments" / f"{sid}__seg_0.wav"
                seg.parent.mkdir(parents=True, exist_ok=True)
                sf.write(seg, x[span[0]:span[1]], rate, subtype="PCM_16")
                row.update(status="complete", start_ms=round(1000 * span[0] / rate), end_ms=round(1000 * span[1] / rate),
                           speech_seconds=f"{sum(b - a_ for a_, b in regions):.3f}", speech_regions=len(regions),
                           clip_frac=round(ep.clipped_run_fraction(x[span[0]:span[1]]), 6),
                           segment_path=seg.relative_to(out).as_posix(), segment_sha256=sha256_file(seg))
        except Exception as exc:  # recorded per clip, never replaced by the untrimmed audio
            row.update(status="failed", failure_reason=f"{type(exc).__name__}: {exc}"[:300])
        batch.append(row)
        if len(batch) >= 200 or k == len(todo):
            append_rows(out / "vad.csv", VAD_COLS, batch)
            batch = []
            print(f"vad {k}/{len(todo)}", flush=True)


def stage_asr(a, cfg, out):
    import soundfile as sf
    import torch
    from transformers import AutoModel, pipeline

    (wid, wrev), (sid_, srev) = cfg["asr"]["whisper"], cfg["asr"]["sravaani"]
    bs = cfg["asr"]["batch_size"]
    done = {r["source_id"] for r in read_csv(out / "asr.csv")}
    lo, hi = cfg["select"]["abs_min_sec"], cfg["select"]["max_sec"]   # outside this, select rejects "dur" (no rescue)
    todo = [r for r in read_csv(out / "vad.csv") if r["status"] == "complete" and r["source_id"] not in done
            and lo <= float(r["speech_seconds"]) <= hi]

    def segment(r):
        p = out / r["segment_path"]
        if sha256_file(p) != r["segment_sha256"]:
            sys.exit(f"STOP: segment changed since vad: {p}")
        return p

    def whisper_pass():
        m = pipeline("automatic-speech-recognition", model=wid, revision=wrev, torch_dtype=torch.float16,
                     device="cuda:0")
        gen = {"language": "en", "task": "transcribe", "max_new_tokens": cfg["asr"]["max_new_tokens"]}
        return lambda chunk: [x["text"] for x in m(
            [{"raw": sf.read(segment(r), dtype="float32")[0], "sampling_rate": cfg["audio"]["sample_rate"]}
             for r in chunk], batch_size=bs, generate_kwargs=gen)], m

    def sravaani_pass():
        m = AutoModel.from_pretrained(sid_, revision=srev, trust_remote_code=True).to("cuda").eval()
        return lambda chunk: [h.text for h in m.transcribe([str(segment(r)) for r in chunk], batch_size=bs,
                                                            return_hypotheses=True)], m

    # one recogniser on the GPU at a time (both together do not fit in 12 GB); each pass resumes from its own csv
    for name, load in (("whisper", whisper_pass), ("sravaani", sravaani_pass)):
        part = out / f"asr_{name}.csv"
        have = {r["source_id"] for r in read_csv(part)}
        left = [r for r in todo if r["source_id"] not in have]
        if not left:
            continue
        run, model = load()
        for k in range(0, len(left), 64):
            chunk = left[k:k + 64]
            append_rows(part, ["source_id", "text"],
                        [dict(source_id=r["source_id"], text=t.strip()) for r, t in zip(chunk, run(chunk), strict=True)])
            print(f"asr {name} {min(k + 64, len(left))}/{len(left)}", flush=True)
        del run, model
        torch.cuda.empty_cache()
    w = {r["source_id"]: r["text"] for r in read_csv(out / "asr_whisper.csv")}
    s = {r["source_id"]: r["text"] for r in read_csv(out / "asr_sravaani.csv")}
    append_rows(out / "asr.csv", ASR_COLS, [dict(source_id=r["source_id"], whisper_text=w[r["source_id"]],
                                                 sravaani_text=s[r["source_id"]], status="ok") for r in todo])
    print(f"asr {len(todo)} clips -> asr.csv", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("extract", "vad", "asr", "select"))
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--raw-dir", type=Path)
    ap.add_argument("--lid-csv", type=Path)
    ap.add_argument("--shards", type=int, nargs="+")
    ap.add_argument("--vad-model-dir", type=Path)
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "extract":
        if not (a.raw_dir and a.lid_csv and a.shards):
            sys.exit("STOP: extract needs --raw-dir, --lid-csv and --shards")
        stage_extract(a, cfg, a.out)
    elif a.stage == "vad":
        if not a.vad_model_dir:
            sys.exit("STOP: vad needs --vad-model-dir")
        stage_vad(a, cfg, a.out)
    elif a.stage == "asr":
        stage_asr(a, cfg, a.out)
    else:
        print(json.dumps(select(cfg, a.out), indent=1))
    print(f"STAGE_DONE {a.stage}")


if __name__ == "__main__":
    main()
