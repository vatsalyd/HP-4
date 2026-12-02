"""P1-05 audio-quality features and calibration; offline, numpy/scipy only.

features   measure every WAV listed in a review sheet or manifest (joined by ID)
score      run one registered model scorer (families A-D) into its own table
calibrate  score features against native reviewer labels (joined by pair_id)
gate       apply a frozen rule set to a feature table; report kept hours
merge      concatenate shard tables of one scorer (same columns, disjoint IDs)
filter     apply gate decisions to a manifest: kept manifest + rejection ledger
"""
import argparse
import csv
import json
from pathlib import Path
import sys


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rime.common.artifacts import active_path, json_hash, sha256_file, write_csv, write_json
from rime.part1_data import audio_quality as aq
from rime.part1_data import quality_calibration as qc
from rime.part1_data.dnsmos import COLUMNS as DNSMOS_COLUMNS, DNSMOS


ALLOWED_OUTPUT_PARENTS = ("evaluation/dev", "runs", "data/interim")


def _output(repo, relative):
    errors = []
    for parent in ALLOWED_OUTPUT_PARENTS:
        try:
            return active_path(repo, relative, parent)
        except ValueError as exc:
            errors.append(str(exc))
    raise ValueError("Output must be under one of " + ", ".join(ALLOWED_OUTPUT_PARENTS))


def cmd_features(args):
    rows = qc.read_rows(args.list)
    for column in (args.id_column, args.path_column):
        if rows and column not in rows[0]:
            raise ValueError(f"Column {column!r} missing from {args.list}")
    ids = [row[args.id_column] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate IDs in the audio list")
    base = Path(args.audio_root) if args.audio_root else Path(args.list).parent
    scorer = DNSMOS(args.dnsmos_model) if args.dnsmos_model else None
    start_col = args.start_ms_column if args.start_ms_column and rows and args.start_ms_column in rows[0] else None
    end_col = args.end_ms_column if args.end_ms_column and rows and args.end_ms_column in rows[0] else None
    out_rows = []
    for row in rows:
        path = base / row[args.path_column]
        if not path.exists():
            feats = dict({c: "" for c in aq.FEATURE_COLUMNS}, status="failed", failure_reason="missing_file")
        else:
            try:
                samples, rate, channels = aq.read_wav(path)
                if start_col and row.get(start_col) not in ("", None):
                    start_s = max(0, int(round(float(row[start_col]) * rate / 1000.0)))
                else:
                    start_s = 0
                if end_col and row.get(end_col) not in ("", None):
                    end_s = min(len(samples), int(round(float(row[end_col]) * rate / 1000.0)))
                else:
                    end_s = len(samples)
                samples = samples[start_s:end_s]
                feats = aq.compute_features(samples, rate, channels)
                if scorer is not None and feats["status"] == "ok":
                    feats.update(scorer.score(samples, rate))
            except Exception as exc:
                feats = dict({c: "" for c in aq.FEATURE_COLUMNS}, status="failed", failure_reason=f"{type(exc).__name__}: {str(exc)[:160]}")
        if scorer is not None:
            for c in DNSMOS_COLUMNS:
                feats.setdefault(c, "")
        feats.update({"pair_id": row[args.id_column], "audio_path": row[args.path_column],
                      "audio_sha256": row.get("audio_sha256") or (sha256_file(path) if path.exists() else "")})
        out_rows.append(feats)
    target = _output(args.repo, args.output)
    columns = ["pair_id", "audio_path", "audio_sha256"] + aq.FEATURE_COLUMNS
    if scorer is not None:
        columns += DNSMOS_COLUMNS
    write_csv(target, out_rows, columns)
    receipt = {"feature_version": aq.FEATURE_VERSION, "settings": aq.DEFAULTS,
               "dnsmos_model_sha256": sha256_file(args.dnsmos_model) if scorer else None,
               "settings_hash": json_hash(aq.DEFAULTS), "input_list": str(args.list),
               "input_list_sha256": sha256_file(args.list), "rows": len(out_rows),
               "failed": sum(r["status"] != "ok" for r in out_rows),
               "output_sha256": sha256_file(target)}
    write_json(target.with_suffix(".receipt.json"), receipt)
    return receipt


def _resolve_paths(repo, cfg):
    out = dict(cfg)
    for key in ("model_path", "weights_path", "source_dir", "checkpoint_path"):
        value = out.get(key)
        if value and not str(value).startswith("<") and not Path(value).is_absolute():
            out[key] = str(Path(repo) / value)
    return out


def cmd_score(args):
    from rime.part1_data.quality_models import REGISTRY
    if args.scorer not in REGISTRY:
        raise ValueError(f"Unknown scorer {args.scorer}; choose from {sorted(REGISTRY)}")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = _resolve_paths(args.repo, config["scorers"].get(args.scorer, {}))
    cfg["allow_unpinned"] = bool(args.allow_unpinned)
    cls = REGISTRY[args.scorer]
    rows = qc.read_rows(args.list)
    ids = [row[args.id_column] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate IDs in the audio list")
    references = {}
    if args.asr_table:
        for row in qc.read_rows(args.asr_table):
            if row[args.asr_id_column] in references:
                raise ValueError(f"Duplicate ID in ASR table: {row[args.asr_id_column]}")
            references[row[args.asr_id_column]] = row[args.asr_text_column]
    scorer = cls(cfg, device=args.device)  # a model that cannot load stops the run
    base = Path(args.audio_root) if args.audio_root else Path(args.list).parent
    start_col = args.start_ms_column if args.start_ms_column and rows and args.start_ms_column in rows[0] else None
    end_col = args.end_ms_column if args.end_ms_column and rows and args.end_ms_column in rows[0] else None
    out_rows = []
    for row in rows:
        pid, path = row[args.id_column], base / row[args.path_column]
        out = {"pair_id": pid, "audio_path": row[args.path_column], "status": "ok", "failure_reason": "",
               **{c: "" for c in cls.COLUMNS}}
        if not path.exists():
            out.update(status="failed", failure_reason="missing_file")
        else:
            out["audio_sha256"] = row.get("audio_sha256") or sha256_file(path)
            try:
                samples, rate, _ = aq.read_wav(path)
                if start_col and row.get(start_col) not in ("", None):
                    start_s = max(0, int(round(float(row[start_col]) * rate / 1000.0)))
                else:
                    start_s = 0
                if end_col and row.get(end_col) not in ("", None):
                    end_s = min(len(samples), int(round(float(row[end_col]) * rate / 1000.0)))
                else:
                    end_s = len(samples)
                samples = samples[start_s:end_s]
                if samples.size == 0 or not aq.np.all(aq.np.isfinite(samples)):
                    raise ValueError("empty or nonfinite audio")
                if args.asr_table and pid not in references:
                    raise ValueError("no ASR reference text for this ID")
                out.update(scorer.score(samples, rate, {"reference_text": references.get(pid, "")}))
            except Exception as exc:  # per-item failure is recorded, never a silent default
                out.update(status="failed", failure_reason=f"{type(exc).__name__}: {str(exc)[:160]}")
        out_rows.append(out)
    target = _output(args.repo, args.output)
    write_csv(target, out_rows, ["pair_id", "audio_path", "audio_sha256", "status", "failure_reason"] + cls.COLUMNS)
    receipt = {"scorer": args.scorer, "identity": scorer.identity(), "device": args.device,
               "config_sha256": sha256_file(args.config), "input_list_sha256": sha256_file(args.list),
               "asr_table_sha256": sha256_file(args.asr_table) if args.asr_table else None,
               "rows": len(out_rows), "failed": sum(r["status"] != "ok" for r in out_rows),
               "output_sha256": sha256_file(target)}
    write_json(target.with_suffix(".receipt.json"), receipt)
    return receipt


def _load_features(path):
    rows = qc.read_rows(path)
    table = {row["pair_id"]: row for row in rows}
    if len(table) != len(rows):
        raise ValueError("Duplicate pair_id in feature table")
    return table


def cmd_calibrate(args):
    features = qc.join_feature_tables([_load_features(p) for p in args.features])
    sheets = [qc.read_rows(p) for p in args.review]
    if args.sheet_format == "calibration":
        sheets = [qc.from_calibration_sheet(rows, uncertain=args.uncertain) for rows in sheets]
    labels = qc.merge_reviews(sheets, combine=args.combine)
    missing = sorted(set(labels) - set(features))
    if missing:
        raise ValueError(f"{len(missing)} labelled pairs have no feature row, e.g. {missing[0]}")
    for pid, label in labels.items():
        if label["audio_path"] and features[pid]["audio_path"] and label["audio_path"] != features[pid]["audio_path"]:
            raise ValueError(f"Feature/review audio mismatch for {pid}")
    ids, report = qc.feature_report(features, labels, keep_clean=args.keep_clean, boot=args.bootstrap,
                                    target=args.target)
    out = _output(args.repo, args.output)
    columns = max((list(r.keys()) for r in report), key=len)
    write_csv(out / "feature_report.csv", report, columns)
    baseline = qc.gate_outcome(features, labels, [])
    candidates = {}
    for row in report:
        if row["prespecified"] and row["rule"] != "insufficient finite values":
            op = "<" if row["direction"] == "low" else ">"
            rules = [{"feature": row["feature"], "op": op, "value": row["threshold"]}]
            candidates[row["feature"]] = dict(qc.gate_outcome(features, labels, rules),
                                              pitch_audit=qc.pitch_audit(features, sorted(features), rules))
    summary = {"feature_version": aq.FEATURE_VERSION, "combine": args.combine, "target": args.target,
               "keep_clean_target": args.keep_clean, "scored_pairs": len(ids),
               "labelled_pairs": len(labels),
               "review_sha256": [sha256_file(p) for p in args.review],
               "features_sha256": [sha256_file(p) for p in args.features],
               "sheet_format": args.sheet_format, "uncertain": args.uncertain,
               "rater_agreement": ({c: qc.cohen_kappa(sheets[0], sheets[1], c)
                                    for c in ("audio_clean", "no_overlap", "language_maithili")}
                                   if len(sheets) == 2 else "needs exactly two sheets"),
               "no_gate": baseline, "single_feature_gates_in_sample": candidates,
               "note": "In-sample gate effects are optimistic; use loo_* columns for out-of-sample estimates."}
    write_json(out / "calibration_summary.json", summary)
    return {"output": str(out), "scored_pairs": len(ids),
            "top": sorted(({"feature": r["feature"], "auroc": r["auroc"],
                            "ci": [r["auroc_ci_low"], r["auroc_ci_high"]]} for r in report),
                          key=lambda r: -(r["auroc"] if r["auroc"] == r["auroc"] else -1))[:6]}


def cmd_gate(args):
    features = qc.join_feature_tables([_load_features(p) for p in args.features])
    policy = json.loads(Path(args.policy).read_text(encoding="utf-8"))
    rules = policy["rules"]
    out_rows, totals = [], {"keep": [0, 0.0], "reject": [0, 0.0], "feature_failed": [0, 0.0]}
    for pid in sorted(features):
        row = features[pid]
        decision, reasons = qc.apply_gate(row, rules)
        duration = float(row["duration_s"]) if row.get("duration_s") not in ("", None) else 0.0
        totals[decision][0] += 1
        totals[decision][1] += duration
        out_rows.append({"pair_id": pid, "decision": decision, "reasons": ";".join(reasons),
                         "duration_s": duration})
    out = _output(args.repo, args.output)
    write_csv(out, out_rows, ["pair_id", "decision", "reasons", "duration_s"])
    report = {"policy_sha256": sha256_file(args.policy), "policy_version": policy.get("version"),
              **{k: {"n": v[0], "hours": round(v[1] / 3600, 3)} for k, v in totals.items()}}
    write_json(out.with_suffix(".summary.json"), report)
    return report


def cmd_merge(args):
    header, rows, seen = None, [], set()
    for shard in args.shard:
        with Path(shard).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if header is None:
                header = reader.fieldnames
            elif reader.fieldnames != header:
                raise ValueError(f"Shard columns differ: {shard}")
            for row in reader:
                if row["pair_id"] in seen:
                    raise ValueError(f"Duplicate pair_id across shards: {row['pair_id']}")
                seen.add(row["pair_id"])
                rows.append(row)
    if header is None:
        raise ValueError("No shards given")
    target = _output(args.repo, args.output)
    write_csv(target, sorted(rows, key=lambda r: r["pair_id"]), header)
    report = {"shards": len(args.shard), "rows": len(rows),
              "failed": sum(r.get("status", "ok") != "ok" for r in rows),
              "shard_sha256": [sha256_file(p) for p in args.shard], "output_sha256": sha256_file(target)}
    write_json(target.with_suffix(".receipt.json"), report)
    return report


def cmd_filter(args):
    """Apply gate decisions to a manifest. Every manifest row must have a decision:
    keep -> gated manifest; reject -> quality rejection; feature_failed -> processing
    failure (held out of training, reported, never silently kept)."""
    with Path(args.manifest).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns, manifest = reader.fieldnames, list(reader)
    if not columns or args.id_column not in columns:
        raise ValueError(f"Manifest lacks the {args.id_column!r} column")
    ids = [r[args.id_column] for r in manifest]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate IDs in manifest")
    decisions = {r["pair_id"]: r for r in qc.read_rows(args.gate)}
    missing = sorted(set(ids) - set(decisions))
    extra = sorted(set(decisions) - set(ids))
    if missing:
        raise ValueError(f"{len(missing)} manifest rows have no gate decision, e.g. {missing[0]}")
    if extra:
        raise ValueError(f"{len(extra)} gate decisions match no manifest row, e.g. {extra[0]}")
    kept, ledger, totals = [], [], {"keep": [0, 0.0], "reject": [0, 0.0], "feature_failed": [0, 0.0]}
    for row in manifest:
        d = decisions[row[args.id_column]]
        hours = (qc.to_float(row.get(args.duration_column)) if args.duration_column else qc.to_float(d.get("duration_s"))) / 3600
        totals[d["decision"]][0] += 1
        totals[d["decision"]][1] += 0.0 if hours != hours else hours
        if d["decision"] == "keep":
            kept.append(row)
        else:
            ledger.append({"id": row[args.id_column], "decision": d["decision"], "reasons": d["reasons"]})
    out = _output(args.repo, args.output_dir)
    write_csv(out / "manifest_quality_gated.csv", sorted(kept, key=lambda r: r[args.id_column]), columns)
    write_csv(out / "quality_ledger.csv", sorted(ledger, key=lambda r: r["id"]), ["id", "decision", "reasons"])
    report = {"manifest_sha256": sha256_file(args.manifest), "gate_sha256": sha256_file(args.gate),
              **{k: {"n": v[0], "hours": round(v[1], 3)} for k, v in totals.items()},
              "output_sha256": sha256_file(out / "manifest_quality_gated.csv")}
    if args.min_hours is not None and report["keep"]["hours"] < args.min_hours:
        report["warning"] = f"kept hours {report['keep']['hours']} below the required {args.min_hours}"
    write_json(out / "quality_filter_summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=REPO)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("features")
    f.add_argument("--list", required=True, help="CSV with an ID column and a relative audio path column")
    f.add_argument("--audio-root", help="Directory the audio paths are relative to (default: the CSV's folder)")
    f.add_argument("--id-column", default="pair_id")
    f.add_argument("--path-column", default="audio_path")
    f.add_argument("--output", required=True, help="Repository-relative CSV under evaluation/dev, runs or data/interim")
    f.add_argument("--dnsmos-model", help="Optional pinned DNSMOS P.835 sig_bak_ovr.onnx (adds dnsmos_* columns)")
    f.add_argument("--start-ms-column", default="start_ms", help="Optional start offset in milliseconds (default: start_ms)")
    f.add_argument("--end-ms-column", default="end_ms", help="Optional end offset in milliseconds (default: end_ms)")
    sc = sub.add_parser("score")
    sc.add_argument("--scorer", required=True)
    sc.add_argument("--list", required=True)
    sc.add_argument("--audio-root")
    sc.add_argument("--id-column", default="pair_id")
    sc.add_argument("--path-column", default="audio_path")
    sc.add_argument("--start-ms-column", default="start_ms", help="Optional start offset in milliseconds (default: start_ms)")
    sc.add_argument("--end-ms-column", default="end_ms", help="Optional end offset in milliseconds (default: end_ms)")
    sc.add_argument("--config", default=str(REPO / "configs/part1_data/quality_scorers.json"))
    sc.add_argument("--device", default="cpu")
    sc.add_argument("--allow-unpinned", action="store_true", help="Pilot only: accept null model revisions")
    sc.add_argument("--asr-table", help="ctc_reliability: CSV with the pipeline's RNN-T text per ID")
    sc.add_argument("--asr-id-column", default="source_id")
    sc.add_argument("--asr-text-column", default="rnnt_text")
    sc.add_argument("--output", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--features", required=True, action="append",
                   help="Feature table; repeat to join extra scorer tables by pair_id (first is the base)")
    c.add_argument("--sheet-format", choices=("pair", "calibration"), default="pair",
                   help="pair: pair_id/audio_clean sheets; calibration: P1-02 source_id/audio_usable sheets")
    c.add_argument("--uncertain", choices=("exclude", "bad"), default="exclude",
                   help="Calibration sheets: how to treat audio_usable=uncertain")
    c.add_argument("--review", required=True, action="append", help="Reviewer sheet; repeat per rater")
    c.add_argument("--combine", choices=("any_fail", "majority"), default="any_fail")
    c.add_argument("--keep-clean", type=float, default=0.9)
    c.add_argument("--target", choices=qc.TARGETS, default="audio_clean",
                   help="Listener check whose failure is the positive class")
    c.add_argument("--bootstrap", type=int, default=2000)
    c.add_argument("--output", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--features", required=True, action="append", help="Repeat to join scorer tables")
    g.add_argument("--policy", required=True)
    g.add_argument("--output", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--shard", required=True, action="append")
    m.add_argument("--output", required=True)
    fl = sub.add_parser("filter")
    fl.add_argument("--manifest", required=True)
    fl.add_argument("--id-column", default="pair_id")
    fl.add_argument("--gate", required=True, help="gate.csv from the gate command")
    fl.add_argument("--duration-column", help="Manifest duration column in seconds (default: gate durations)")
    fl.add_argument("--min-hours", type=float, help="Warn when kept hours fall below this (e.g. 36.9)")
    fl.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    try:
        result = {"features": cmd_features, "score": cmd_score, "calibrate": cmd_calibrate,
                  "gate": cmd_gate, "merge": cmd_merge, "filter": cmd_filter}[args.command](args)
        sys.stdout.reconfigure(encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        print(f"Audio quality step stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
