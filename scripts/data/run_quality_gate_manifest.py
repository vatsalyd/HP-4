"""P1 Stage 9: End-to-end Quality Gate on 27,571 survivors manifest.

Features:
- Shards manifest into 4 equal shards.
- Base acoustic features extracted in parallel across CPU workers.
- SQUIM STOI & PESQ scored across 2 GPUs (Tesla V100 GPU 0 & GPU 1, 2 shards each).
- Audio is sliced to exact segment boundaries (start_ms to end_ms).
- Tier 3 text disagreement extracted from clip_table.csv.
- Calibrated quality gate applied logging all fired rejection reasons.
- Kept manifest filtered enforcing >= 36.9 hours retention.
- Live progress written to live_progress.json for real-time monitoring.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rime.common.artifacts import sha256_file, write_csv, write_json
from rime.part1_data import audio_quality as aq
from rime.part1_data import quality_calibration as qc

PROGRESS_FILE = REPO / "runs/part1_data/quality_gated/live_progress.json"


def update_progress(data):
    PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROGRESS_FILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(PROGRESS_FILE)


def shard_manifest(manifest_path, out_dir, num_shards=4):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    total = len(rows)
    shard_size = math.ceil(total / num_shards)
    shards = []
    for i in range(num_shards):
        shard_rows = rows[i * shard_size : (i + 1) * shard_size]
        shard_path = out_dir / f"shard_{i}.csv"
        with open(shard_path, "w", encoding="utf-8", newline="") as sf:
            writer = csv.DictWriter(sf, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(shard_rows)
        shards.append((shard_path, len(shard_rows)))
    return shards, total


def extract_base_shard(shard_path, out_path, audio_root, shard_idx, total_shards):
    with open(shard_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    base = Path(audio_root)
    out_rows = []
    n = len(rows)
    for idx, r in enumerate(rows):
        path = base / r["audio_path"]
        if not path.exists():
            feats = dict({c: "" for c in aq.FEATURE_COLUMNS}, status="failed", failure_reason="missing_file")
        else:
            try:
                samples, rate, channels = aq.read_wav(path)
                start_s = max(0, int(round(float(r.get("start_ms", 0) or 0) * rate / 1000.0)))
                end_s = min(len(samples), int(round(float(r.get("end_ms", 0) or len(samples)) * rate / 1000.0))) if r.get("end_ms") else len(samples)
                samples = samples[start_s:end_s]
                feats = aq.compute_features(samples, rate, channels)
            except Exception as exc:
                feats = dict({c: "" for c in aq.FEATURE_COLUMNS}, status="failed", failure_reason=f"{type(exc).__name__}: {str(exc)[:160]}")
        feats.update({
            "pair_id": r["segment_id"],
            "audio_path": r["audio_path"],
            "audio_sha256": r.get("audio_sha256") or ""
        })
        out_rows.append(feats)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["pair_id", "audio_path", "audio_sha256"] + aq.FEATURE_COLUMNS
    write_csv(out_path, out_rows, columns)
    return shard_idx, len(out_rows)


def score_squim_shard(shard_path, out_path, audio_root, device_str, shard_idx):
    import torch
    import torchaudio

    device = torch.device(device_str)
    model = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().to(device).eval()

    with open(shard_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    base = Path(audio_root)
    out_rows = []
    for r in rows:
        pid = r["segment_id"]
        path = base / r["audio_path"]
        out = {
            "pair_id": pid, "audio_path": r["audio_path"], "audio_sha256": r.get("audio_sha256") or "",
            "status": "ok", "failure_reason": "", "squim_stoi": "", "squim_pesq": "", "squim_sisdr": ""
        }
        if not path.exists():
            out.update(status="failed", failure_reason="missing_file")
        else:
            try:
                samples, rate, _ = aq.read_wav(path)
                start_s = max(0, int(round(float(r.get("start_ms", 0) or 0) * rate / 1000.0)))
                end_s = min(len(samples), int(round(float(r.get("end_ms", 0) or len(samples)) * rate / 1000.0))) if r.get("end_ms") else len(samples)
                samples = samples[start_s:end_s]
                if samples.size == 0 or not aq.np.all(aq.np.isfinite(samples)):
                    raise ValueError("empty or nonfinite audio")

                wave = torch.tensor(aq.resample_poly(samples, 16000, rate) if rate != 16000 else samples,
                                    dtype=torch.float32)[None].to(device)
                with torch.inference_mode():
                    stoi, pesq, sisdr = model(wave)
                out.update({
                    "squim_stoi": round(float(stoi), 4),
                    "squim_pesq": round(float(pesq), 4),
                    "squim_sisdr": round(float(sisdr), 4)
                })
            except Exception as exc:
                out.update(status="failed", failure_reason=f"{type(exc).__name__}: {str(exc)[:160]}")
        out_rows.append(out)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["pair_id", "audio_path", "audio_sha256", "status", "failure_reason", "squim_stoi", "squim_pesq", "squim_sisdr"]
    write_csv(out_path, out_rows, columns)
    return shard_idx, len(out_rows)


def gpu_ids():
    """GPUs for SQUIM, from GATE_GPUS (default "0,1", the cluster's two V100s; "0" on a one-GPU server)."""
    ids = [int(g) for g in os.environ.get("GATE_GPUS", "0,1").split(",") if g.strip()]
    if not ids:
        raise ValueError("GATE_GPUS names no GPU")
    return ids


def gpu_plan(n_shards, gpus):
    """Shard indices per GPU, round robin: 4 shards on GPUs 0,1 -> {0: [0, 2], 1: [1, 3]}."""
    plan = {g: [] for g in gpus}
    for i in range(n_shards):
        plan[gpus[i % len(gpus)]].append(i)
    return {g: idxs for g, idxs in plan.items() if idxs}


def gpu_worker_task(gpu_id, shard_items, squim_out_dir, audio_root):
    results = []
    for s_idx, s_path in shard_items:
        o_path = Path(squim_out_dir) / f"squim_shard_{s_idx}.csv"
        res = score_squim_shard(s_path, o_path, audio_root, f"cuda:{gpu_id}", s_idx)
        results.append(res)
    return results


def run_pipeline(manifest_path, clip_table_path, policy_path, out_dir, audio_root):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print("=" * 70)
    print("STAGE 9: AUDIO QUALITY GATE ON BALANCED MANIFEST")
    print(f"Manifest: {manifest_path}")
    print(f"Policy:   {policy_path}")
    print(f"Output:   {out_dir}")
    print("=" * 70)

    # 1. Sharding
    shards_dir = out_dir / "shards"
    shards, total_rows = shard_manifest(manifest_path, shards_dir, num_shards=4)
    print(f"[1/6] Sharded {total_rows} rows into 4 shards: {[s[1] for s in shards]}")

    progress = {
        "status": "running", "stage": "base_features", "total_clips": total_rows,
        "processed_clips": 0, "pct_complete": 0.0, "elapsed_s": 0.0,
        "shards": {"0": 0, "1": 0, "2": 0, "3": 0}, "start_time": t_start
    }
    update_progress(progress)

    # 2. Base features extraction on CPU
    print(f"[2/6] Extracting base features on CPU across 4 shards...")
    base_out_dir = out_dir / "base_shards"
    base_out_dir.mkdir(parents=True, exist_ok=True)
    base_shards = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(extract_base_shard, s_path, base_out_dir / f"base_shard_{idx}.csv", audio_root, idx, 4): idx
            for idx, (s_path, _) in enumerate(shards)
        }
        for fut in as_completed(futures):
            idx, count = fut.result()
            base_shards.append(base_out_dir / f"base_shard_{idx}.csv")
            progress["shards"][str(idx)] = count
            progress["processed_clips"] += count
            progress["pct_complete"] = round(100.0 * progress["processed_clips"] / (2 * total_rows), 1)
            progress["elapsed_s"] = round(time.time() - t_start, 1)
            update_progress(progress)
            print(f"  Shard {idx} base features done ({count} rows)")

    # 3. SQUIM scoring across 2 GPUs (GPU 0: shard 0 & 1; GPU 1: shard 2 & 3)
    print(f"[3/6] Scoring SQUIM on GPUs {gpu_ids()}...")
    progress["stage"] = "squim_scoring"
    update_progress(progress)

    squim_out_dir = out_dir / "squim_shards"
    squim_out_dir.mkdir(parents=True, exist_ok=True)

    squim_shards = []
    plan = gpu_plan(len(shards), gpu_ids())
    with ProcessPoolExecutor(max_workers=len(plan)) as executor:
        futs = [executor.submit(gpu_worker_task, gpu, [(i, shards[i][0]) for i in idxs], squim_out_dir, audio_root)
                for gpu, idxs in plan.items()]
        for fut in as_completed(futs):
            for idx, count in fut.result():
                squim_shards.append(squim_out_dir / f"squim_shard_{idx}.csv")
                progress["processed_clips"] += count
                progress["pct_complete"] = round(100.0 * progress["processed_clips"] / (2 * total_rows), 1)
                progress["elapsed_s"] = round(time.time() - t_start, 1)
                update_progress(progress)
                print(f"  Shard {idx} SQUIM done ({count} rows)")

    # 4. Merge base and squim shards
    print(f"[4/6] Merging shards...")
    progress["stage"] = "merging"
    update_progress(progress)

    base_all = out_dir / "base_all.csv"
    squim_all = out_dir / "squim_all.csv"

    # Merge base
    base_rows = []
    for p in sorted(base_shards):
        with open(p, encoding="utf-8-sig", newline="") as f:
            base_rows.extend(list(csv.DictReader(f)))
    base_rows.sort(key=lambda r: r["pair_id"])
    write_csv(base_all, base_rows, ["pair_id", "audio_path", "audio_sha256"] + aq.FEATURE_COLUMNS)

    # Merge squim
    squim_rows = []
    for p in sorted(squim_shards):
        with open(p, encoding="utf-8-sig", newline="") as f:
            squim_rows.extend(list(csv.DictReader(f)))
    squim_rows.sort(key=lambda r: r["pair_id"])
    write_csv(squim_all, squim_rows, ["pair_id", "audio_path", "audio_sha256", "status", "failure_reason", "squim_stoi", "squim_pesq", "squim_sisdr"])

    # 5. Extract Tier 3 text disagreement
    print(f"[5/6] Extracting Tier 3 text disagreement from clip_table.csv...")
    progress["stage"] = "text_disagreement"
    update_progress(progress)

    with open(manifest_path, encoding="utf-8-sig", newline="") as f:
        mf_set = {r["segment_id"] for r in csv.DictReader(f)}

    text_disagree_path = out_dir / "text_disagreement.csv"
    disagree_rows = []
    with open(clip_table_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            sid = r["segment_id"]
            if sid in mf_set:
                tier = r.get("tier", "")
                if tier in ("H", "H+"):
                    cer = float(r["dist_asr_human"]) if r.get("dist_asr_human") else 0.0
                else:
                    cer = 0.0
                disagree_rows.append({"pair_id": sid, "asr_disagreement_cer": round(cer, 4)})

    disagree_rows.sort(key=lambda r: r["pair_id"])
    write_csv(text_disagree_path, disagree_rows, ["pair_id", "asr_disagreement_cer"])

    # 6. Apply Quality Gate
    print(f"[6/6] Applying calibrated quality gate and filtering manifest...")
    progress["stage"] = "gating_and_filtering"
    update_progress(progress)

    # Join feature tables
    t_base = {r["pair_id"]: r for r in base_rows}
    t_squim = {r["pair_id"]: r for r in squim_rows}
    t_disagree = {r["pair_id"]: r for r in disagree_rows}

    joined = qc.join_feature_tables([t_base, t_squim, t_disagree])

    with open(policy_path, encoding="utf-8") as f:
        policy = json.load(f)
    rules = policy["rules"]

    gate_rows = []
    totals = {"keep": [0, 0.0], "reject": [0, 0.0], "feature_failed": [0, 0.0]}
    reasons_counter = {}

    for pid in sorted(joined):
        row = joined[pid]
        decision, reasons = qc.apply_gate(row, rules)
        duration = float(row.get("duration_s") or 0.0)
        totals[decision][0] += 1
        totals[decision][1] += duration
        for rea in reasons:
            reasons_counter[rea] = reasons_counter.get(rea, 0) + 1
        gate_rows.append({
            "pair_id": pid, "decision": decision, "reasons": ";".join(reasons), "duration_s": duration
        })

    gate_csv = out_dir / "gate.csv"
    write_csv(gate_csv, gate_rows, ["pair_id", "decision", "reasons", "duration_s"])

    gate_summary = {
        "policy_sha256": sha256_file(policy_path),
        "policy_version": policy.get("version"),
        **{k: {"n": v[0], "hours": round(v[1] / 3600, 3)} for k, v in totals.items()},
        "reject_reasons_breakdown": reasons_counter
    }
    write_json(out_dir / "gate.summary.json", gate_summary)

    # Filter manifest
    with open(manifest_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        manifest_cols = reader.fieldnames
        orig_manifest = list(reader)

    decisions_map = {r["pair_id"]: r for r in gate_rows}
    kept_manifest = []
    quality_ledger = []
    filter_totals = {"keep": [0, 0.0], "reject": [0, 0.0], "feature_failed": [0, 0.0]}

    for r in orig_manifest:
        d = decisions_map[r["segment_id"]]
        dur_h = float(r.get("speech_seconds") or d["duration_s"]) / 3600.0
        filter_totals[d["decision"]][0] += 1
        filter_totals[d["decision"]][1] += dur_h
        if d["decision"] == "keep":
            kept_manifest.append(r)
        else:
            quality_ledger.append({"id": r["segment_id"], "decision": d["decision"], "reasons": d["reasons"]})

    kept_manifest.sort(key=lambda r: r["segment_id"])
    quality_ledger.sort(key=lambda r: r["id"])

    manifest_gated_path = out_dir / "manifest_quality_gated.csv"
    ledger_path = out_dir / "quality_ledger.csv"
    summary_path = out_dir / "quality_filter_summary.json"

    write_csv(manifest_gated_path, kept_manifest, manifest_cols)
    write_csv(ledger_path, quality_ledger, ["id", "decision", "reasons"])

    filter_summary = {
        "manifest_sha256": sha256_file(manifest_path),
        "gate_sha256": sha256_file(gate_csv),
        **{k: {"n": v[0], "hours": round(v[1], 3)} for k, v in filter_totals.items()},
        "output_sha256": sha256_file(manifest_gated_path),
        "min_hours_target": 36.9,
        "gate_passed": filter_totals["keep"][1] >= 36.9
    }
    write_json(summary_path, filter_summary)

    t_total = time.time() - t_start
    progress.update({
        "status": "complete", "stage": "complete", "pct_complete": 100.0,
        "elapsed_s": round(t_total, 1), "kept_clips": len(kept_manifest),
        "kept_hours": round(filter_totals["keep"][1], 3),
        "rejected_clips": len(quality_ledger),
        "gate_passed": filter_totals["keep"][1] >= 36.9
    })
    update_progress(progress)

    print("=" * 70)
    print("QUALITY GATE PIPELINE COMPLETE")
    print(f"Total time:       {t_total:.1f} s ({t_total/60:.1f} min)")
    print(f"Original pairs:   {len(orig_manifest)} ({round(filter_totals['keep'][1] + filter_totals['reject'][1] + filter_totals['feature_failed'][1], 2)} h)")
    print(f"Kept pairs:       {len(kept_manifest)} ({round(filter_totals['keep'][1], 2)} h)")
    print(f"Rejected pairs:   {len(quality_ledger)} ({round(filter_totals['reject'][1], 2)} h)")
    print(f"Min hours target: 36.9 h (Achieved: {round(filter_totals['keep'][1], 2)} h) -> {'PASS' if filter_totals['keep'][1] >= 36.9 else 'FAIL'}")
    print(f"Kept manifest:    {manifest_gated_path}")
    print(f"Quality ledger:   {ledger_path}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(REPO / "runs/part1_data/run2_final/selection/manifest_final.csv"))
    parser.add_argument("--clip-table", default=str(REPO / "runs/part1_data/run2_final/selection/clip_table.csv"))
    parser.add_argument("--policy", default=str(REPO / "configs/part1_data/quality_gate_policy.v1.json"))
    parser.add_argument("--out-dir", default=str(REPO / "runs/part1_data/quality_gated"))
    parser.add_argument("--audio-root", default=str(REPO))
    args = parser.parse_args()

    run_pipeline(
        manifest_path=Path(args.manifest),
        clip_table_path=Path(args.clip_table),
        policy_path=Path(args.policy),
        out_dir=Path(args.out_dir),
        audio_root=Path(args.audio_root)
    )

if __name__ == "__main__":
    main()
