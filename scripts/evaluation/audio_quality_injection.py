"""Sensitivity experiment: which P1-05 quality features respond to which degradation.

Takes clips a native rater marked audio-clean, applies known degradations with
a fixed seed, and reports per feature and condition the paired AUROC
(original vs degraded, prespecified direction) and the share of degraded clips
a 90%-clean-retention cut (fitted on the originals) would reject.
Offline; numpy/scipy only. Outputs go under evaluation/dev or runs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rime.common.artifacts import active_path, sha256_file, write_csv, write_json
from rime.part1_data import audio_quality as aq
from rime.part1_data import quality_calibration as qc
from rime.part1_data import quality_injection as qi
from rime.part1_data.dnsmos import DNSMOS
from rime.part1_data import quality_signal as qs


SNRS = (20, 10, 5, 0)


def conditions():
    out = []
    for kind in ("white", "babble", "hum"):
        out += [(f"{kind}_snr{s}", kind, s) for s in SNRS]
    out += [("clip_1pct", "clip", 0.01), ("clip_5pct", "clip", 0.05),
            ("lowpass_3400", "lowpass", 3400.0), ("lowpass_2000", "lowpass", 2000.0),
            ("reverb_rt0.5", "reverb", 0.5), ("reverb_rt1.0", "reverb", 1.0),
            ("truncate_70pct", "truncate", 0.7)]
    return out


def degrade(kind, value, x, rate, rng, others):
    if kind == "white":
        return qi.normalize_peak(qi.add_at_snr(x, qi.white(len(x), rng), value, rate))
    if kind == "babble":
        return qi.normalize_peak(qi.add_at_snr(x, qi.babble(others, len(x)), value, rate))
    if kind == "hum":
        return qi.normalize_peak(qi.add_at_snr(x, qi.hum(len(x), rate), value, rate))
    if kind == "clip":
        return qi.clip_fraction(x, value)
    if kind == "lowpass":
        return qi.lowpass(x, rate, value)
    if kind == "reverb":
        return qi.normalize_peak(qi.reverb(x, rate, value, rng))
    if kind == "truncate":
        return qi.truncate_end(x, value)
    raise ValueError(kind)


def seed_for(pid, condition):
    return int(hashlib.sha256(f"{pid}|{condition}".encode()).hexdigest()[:8], 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", required=True, help="Reviewer sheet with pair_id, audio_path, audio_clean")
    parser.add_argument("--audio-root", help="Default: the review sheet's folder")
    parser.add_argument("--output", required=True, help="Repository-relative directory under evaluation/dev")
    parser.add_argument("--keep-clean", type=float, default=0.9)
    parser.add_argument("--babble-talkers", type=int, default=4)
    parser.add_argument("--extended", action="store_true", help="Add family A extended signal measures")
    parser.add_argument("--dnsmos-model", help="Optional pinned DNSMOS P.835 ONNX; adds dnsmos_* features")
    args = parser.parse_args()

    out = active_path(REPO, args.output, "evaluation/dev")
    rows = [r for r in qc.read_rows(args.review) if r.get("audio_clean", "").strip() == "1"]
    root = Path(args.audio_root) if args.audio_root else Path(args.review).parent
    clips = {}
    for row in sorted(rows, key=lambda r: r["pair_id"]):
        samples, rate, _ = aq.read_wav(root / row["audio_path"])
        clips[row["pair_id"]] = (samples - samples.mean(), rate)
    ids = sorted(clips)
    scorer = DNSMOS(args.dnsmos_model) if args.dnsmos_model else None

    def measure(x, rate):
        row = aq.compute_features(x, rate)
        if scorer is not None and row["status"] == "ok":
            row.update(scorer.score(x, rate))
        if args.extended and row["status"] == "ok":
            row.update(qs.compute(x, rate))
        return row

    base = {pid: measure(*clips[pid]) for pid in ids}
    names = [n for n in qc.DIRECTIONS if n in base[ids[0]]]
    long_rows = []
    summary = {}
    for condition, kind, value in conditions():
        degraded = {}
        for i, pid in enumerate(ids):
            x, rate = clips[pid]
            rng = np.random.default_rng(seed_for(pid, condition))
            others = [clips[ids[(i + k) % len(ids)]][0] for k in range(1, args.babble_talkers + 1)]
            degraded[pid] = measure(degrade(kind, value, x, rate, rng, others), rate)
        summary[condition] = {}
        for name in names:
            direction = qc.DIRECTIONS[name]
            before = np.array([float(base[p][name]) for p in ids])
            after = np.array([float(degraded[p][name]) for p in ids])
            scores = qc.oriented(np.concatenate([before, after]), direction)
            labels = np.array([0] * len(ids) + [1] * len(ids))
            cut = qc.threshold_for_retention(scores[:len(ids)], labels[:len(ids)], args.keep_clean)
            rejected = float(np.mean(scores[len(ids):] > cut))
            auc = qc.auroc(scores, labels)
            shift = float(np.median(after - before))
            summary[condition][name] = {"auroc": round(auc, 3), "median_shift": round(shift, 3),
                                        "rejected_at_cut": round(rejected, 3)}
            long_rows.append({"condition": condition, "feature": name, "direction": direction,
                              "n": len(ids), "auroc": round(auc, 4), "median_before": round(float(np.median(before)), 3),
                              "median_after": round(float(np.median(after)), 3), "median_shift": round(shift, 3),
                              "rejected_at_cut": round(rejected, 4)})
    write_csv(out / "injection_long.csv", long_rows, list(long_rows[0].keys()))
    receipt = {"feature_version": aq.FEATURE_VERSION, "review_sha256": sha256_file(args.review),
               "n_clean_clips": len(ids), "keep_clean": args.keep_clean, "snrs_db": SNRS,
               "conditions": [c[0] for c in conditions()], "summary": summary,
               "note": "Sources are real Vaani clips labelled clean by one rater, not studio-clean; "
                       "injected SNR is relative to the louder-half frame power."}
    write_json(out / "injection_summary.json", receipt)
    sys.stdout.reconfigure(encoding="utf-8")
    best = {c: max(v.items(), key=lambda kv: kv[1]["auroc"])[0] for c, v in summary.items()}
    print(json.dumps({"n_clean_clips": len(ids), "best_feature_by_condition": best}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
