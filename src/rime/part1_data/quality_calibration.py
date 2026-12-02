"""P1-05/P1-06: calibrate an audio-quality gate against native listener labels.

Inputs are a feature table (``audio_quality``) and reviewer sheets joined by
``pair_id`` (never by row position). Feature directions are fixed *before*
looking at labels (``DIRECTIONS``) so a reported AUROC is not orientation-picked.
Thresholds are chosen by a declared rule and their out-of-sample behaviour is
estimated by leave-one-out re-selection of the threshold.
"""
import csv
import math
from pathlib import Path

import numpy as np


# "low": a low value indicates bad audio; "high": a high value does.
DIRECTIONS = {
    "wada_snr_db": "low",
    "percentile_snr_db": "low",
    "noise_floor_db": "high",
    "rms_dbfs": "low",
    "clip_fraction": "high",
    "clipped_run_fraction": "high",
    "bandwidth_hz": "low",
    "hf_ratio_db": "low",
    "nonspeech_fluctuation_db": "high",
    "mains_hum_db": "high",
    "periodicity": "low",
    "end_edge_db": "high",
    "start_edge_db": "high",
    # Optional DNSMOS P.835 columns (present only when the pinned model is supplied).
    "dnsmos_bak": "low",
    "dnsmos_sig": "low",
    "dnsmos_ovr": "low",
}
# Reported two-sided only (no prior direction): exploratory.
# low_band_ratio_db and f0_median_hz track the speaker's pitch (Week-1 pilot:
# Spearman -0.77); they are kept for bias audits and must not become gates.
EXPLORATORY = ["low_band_ratio_db", "f0_median_hz", "speech_ratio", "noise_flatness", "leading_silence_s",
               "trailing_silence_s", "peak_dbfs", "dc_offset", "duration_s"]

def _register_scorer_columns():
    """Prespecified directions of every registered scorer (families A-D)."""
    from rime.part1_data.quality_models import REGISTRY
    for scorer in REGISTRY.values():
        for column, direction in scorer.DIRECTIONS.items():
            if DIRECTIONS.setdefault(column, direction) != direction:
                raise ValueError(f"Conflicting direction for {column}")
        EXPLORATORY.extend(c for c in scorer.EXPLORATORY if c not in EXPLORATORY)


_register_scorer_columns()

LABEL_COLUMNS = ("audio_clean", "words_match", "language_maithili", "no_overlap")

_LANGUAGE = {"maithili": "1", "hindi": "0", "other": "0", "uncertain": "", "": ""}


def from_calibration_sheet(rows, uncertain="exclude"):
    """Adapt a P1-02 review sheet (keyed by source_id) to the pair_id label schema.

    audio_usable yes/no/uncertain -> audio_clean; overlapping_speakers -> no_overlap;
    language maithili | hindi/other | uncertain -> language_maithili.
    ``uncertain="bad"`` counts an uncertain audio judgment as a failure (sensitivity run).
    words_match is not part of this sheet and stays absent.
    """
    if uncertain not in {"exclude", "bad"}:
        raise ValueError("uncertain must be exclude or bad")
    out = []
    for row in rows:
        if not row.get("source_id"):
            raise ValueError("Calibration sheet row without source_id")
        usable = (row.get("audio_usable") or "").strip().casefold()
        if usable not in {"yes", "no", "uncertain", ""}:
            raise ValueError(f"Unrecognised audio_usable value: {usable!r}")
        overlap = (row.get("overlapping_speakers") or "").strip().casefold()
        if overlap not in {"yes", "no", ""}:
            raise ValueError(f"Unrecognised overlapping_speakers value: {overlap!r}")
        language = (row.get("language") or "").strip().casefold()
        if language not in _LANGUAGE:
            raise ValueError(f"Unrecognised language value: {language!r}")
        clean = {"yes": "1", "no": "0", "": "", "uncertain": "0" if uncertain == "bad" else ""}[usable]
        out.append({"pair_id": row["source_id"], "audio_path": row.get("audio_path", ""),
                    "audio_clean": clean, "no_overlap": {"yes": "0", "no": "1", "": ""}[overlap],
                    "language_maithili": _LANGUAGE[language]})
    return out


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Missing/duplicate CSV columns: {path}")
        return list(reader)


def _flag(value):
    text = (value or "").strip().casefold()
    if text in {"1", "yes", "y", "true", "pass"}:
        return 1
    if text in {"0", "no", "n", "false", "fail"}:
        return 0
    if text in {"", "uncertain", "na", "n/a", "?"}:
        return None
    raise ValueError(f"Unrecognised label value: {value!r}")


def merge_reviews(sheets, combine="any_fail"):
    """Combine reviewer sheets keyed by pair_id.

    ``any_fail``: a check fails if any rater failed it (conservative).
    ``majority``: fails if more than half of the raters who answered failed it.
    Pairs missing a label for a check keep ``None`` for that check.
    """
    if combine not in {"any_fail", "majority"}:
        raise ValueError("combine must be any_fail or majority")
    votes = {}
    present = set()
    for sheet in sheets:
        seen = set()
        for row in sheet:
            present.update(c for c in LABEL_COLUMNS if c in row)
            pid = row["pair_id"]
            if pid in seen:
                raise ValueError(f"Duplicate pair_id within one sheet: {pid}")
            seen.add(pid)
            entry = votes.setdefault(pid, {"audio_path": row.get("audio_path", ""),
                                           **{c: [] for c in LABEL_COLUMNS}})
            if row.get("audio_path") and entry["audio_path"] and row["audio_path"] != entry["audio_path"]:
                raise ValueError(f"Reviewer sheets disagree on audio for {pid}")
            for column in LABEL_COLUMNS:
                if column in row:
                    flag = _flag(row[column])
                    if flag is not None:
                        entry[column].append(flag)
    merged = {}
    for pid, entry in votes.items():
        out = {"audio_path": entry["audio_path"]}
        for column in LABEL_COLUMNS:
            got = entry[column]
            if not got:
                out[column] = None
            elif combine == "any_fail":
                out[column] = int(all(got))
            else:
                out[column] = int(sum(1 - g for g in got) * 2 <= len(got))
        values = [out[c] for c in LABEL_COLUMNS if c in present]
        out["pass_all"] = None if (not values or None in values) else int(all(values))
        merged[pid] = out
    return merged


def to_float(value):
    """Feature cell to float; blank or unparsable cells (scorer failures) become NaN."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def join_feature_tables(tables):
    """Join feature tables by pair_id. The first table is the base (status column);
    later tables may only add new columns. Every base pair must appear in each table."""
    base = {pid: dict(row) for pid, row in tables[0].items()}
    shared = {"pair_id", "audio_path", "audio_sha256"}
    for extra in tables[1:]:
        missing = set(base) - set(extra)
        if missing:
            raise ValueError(f"{len(missing)} pairs missing from an added feature table, e.g. {sorted(missing)[0]}")
        for pid, row in base.items():
            other = extra[pid]
            if other.get("audio_sha256") and row.get("audio_sha256") and other["audio_sha256"] != row["audio_sha256"]:
                raise ValueError(f"Audio hash differs between feature tables for {pid}")
            for column, value in other.items():
                if column in shared:
                    continue
                if column in row and column != "status" and not column.endswith("_status") and column != "failure_reason":
                    raise ValueError(f"Column {column} appears in two feature tables")
                if column in {"status", "failure_reason"}:
                    row.setdefault("scorer_status", "")
                    if value and value != "ok":
                        row["scorer_status"] += f"{value};"
                    continue
                row[column] = value
    return base


def auroc(bad_scores, labels_bad):
    """AUROC that a bad clip scores higher than a clean one (ties count 0.5)."""
    s = np.asarray(bad_scores, dtype=float)
    y = np.asarray(labels_bad, dtype=int)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def bootstrap_auroc(bad_scores, labels_bad, n=2000, seed=20261121):
    """Stratified percentile bootstrap 95% interval."""
    s = np.asarray(bad_scores, dtype=float)
    y = np.asarray(labels_bad, dtype=int)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if not len(pos) or not len(neg):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        values.append(auroc(s[idx], y[idx]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def oriented(values, direction):
    """Map feature values so that higher always means worse."""
    v = np.asarray(values, dtype=float)
    return -v if direction == "low" else v


def threshold_for_retention(bad_scores, labels_bad, keep_clean):
    """Smallest 'bad score' cut that still keeps >= keep_clean of clean clips.

    A clip is rejected when its oriented score is strictly greater than the cut.
    """
    s = np.asarray(bad_scores, dtype=float)
    clean = np.sort(s[np.asarray(labels_bad) == 0])
    if not len(clean):
        raise ValueError("No clean-labelled clips to calibrate retention")
    k = max(0, math.ceil(keep_clean * len(clean)) - 1)
    return float(clean[k])


def confusion(bad_scores, labels_bad, cut):
    s = np.asarray(bad_scores, dtype=float)
    y = np.asarray(labels_bad, dtype=int)
    reject = s > cut
    return {"bad_rejected": int((reject & (y == 1)).sum()), "bad_kept": int((~reject & (y == 1)).sum()),
            "clean_rejected": int((reject & (y == 0)).sum()), "clean_kept": int((~reject & (y == 0)).sum())}


def leave_one_out(bad_scores, labels_bad, keep_clean):
    """Re-pick the cut without each clip, then classify that clip."""
    s = np.asarray(bad_scores, dtype=float)
    y = np.asarray(labels_bad, dtype=int)
    reject = np.zeros(len(s), dtype=bool)
    for i in range(len(s)):
        mask = np.arange(len(s)) != i
        cut = threshold_for_retention(s[mask], y[mask], keep_clean)
        reject[i] = s[i] > cut
    return {"bad_rejected": int((reject & (y == 1)).sum()), "bad_kept": int((~reject & (y == 1)).sum()),
            "clean_rejected": int((reject & (y == 0)).sum()), "clean_kept": int((~reject & (y == 0)).sum()),
            "reject_mask": reject}


TARGETS = LABEL_COLUMNS + ("pass_all",)


def feature_report(features, labels, keep_clean=0.9, boot=2000, target="audio_clean"):
    """Per-feature AUROC, bootstrap CI, retention cut and LOO estimate.

    ``features``: {pair_id: feature row}; ``labels``: {pair_id: merged label}.
    ``target``: the listener check whose *failure* is the positive class.
    Only pairs with status ok and a known target label are scored.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    ids = sorted(pid for pid in labels
                 if labels[pid][target] is not None
                 and features.get(pid, {}).get("status") == "ok")
    y = np.array([1 - labels[pid][target] for pid in ids])
    report = []
    present = set(features[ids[0]]) if ids else set()
    for name in list(DIRECTIONS) + EXPLORATORY:
        if name not in present:
            continue
        raw = np.array([to_float(features[pid].get(name)) for pid in ids])
        finite = np.isfinite(raw)
        direction = DIRECTIONS.get(name)
        if direction is None:
            auc_high = auroc(raw[finite], y[finite])
            direction = "high" if auc_high >= 0.5 else "low"
        scores = oriented(raw[finite], direction)
        yy = y[finite]
        if yy.sum() < 1 or (yy == 0).sum() < 2:
            # Too few finite values in one class (e.g. a measure undefined for short
            # clips): report the coverage, do not invent a threshold.
            report.append({"feature": name, "direction": direction, "prespecified": name in DIRECTIONS,
                           "n": int(len(yy)), "n_bad": int(yy.sum()), "auroc": float("nan"),
                           "auroc_ci_low": float("nan"), "auroc_ci_high": float("nan"), "threshold": float("nan"),
                           "rule": "insufficient finite values"})
            continue
        auc = auroc(scores, yy)
        lo, hi = bootstrap_auroc(scores, yy, n=boot)
        cut = threshold_for_retention(scores, yy, keep_clean)
        row = {"feature": name, "direction": direction,
               "prespecified": name in DIRECTIONS, "n": int(len(yy)), "n_bad": int(yy.sum()),
               "auroc": round(auc, 4), "auroc_ci_low": round(lo, 4), "auroc_ci_high": round(hi, 4),
               "threshold": round(-cut if direction == "low" else cut, 4),
               "rule": f"reject if {name} {'<' if direction == 'low' else '>'} {round(-cut if direction == 'low' else cut, 4)}"}
        row.update({f"fit_{k}": v for k, v in confusion(scores, yy, cut).items()})
        loo = leave_one_out(scores, yy, keep_clean)
        row.update({f"loo_{k}": v for k, v in loo.items() if k != "reject_mask"})
        report.append(row)
    return ids, report


def apply_gate(feature_row, rules):
    """Return (decision, reasons). decision in keep | reject | feature_failed.

    ``rules``: list of {"feature", "op" ("<" or ">"), "value"}. A failed feature
    row is not a quality rejection; it is a processing state to resolve.
    """
    if feature_row.get("status") != "ok":
        return "feature_failed", [feature_row.get("failure_reason") or "unknown"]
    reasons = []
    for rule in rules:
        value = to_float(feature_row.get(rule["feature"]))
        if not math.isfinite(value):
            return "feature_failed", [f"nonfinite:{rule['feature']}"]
        if (rule["op"] == "<" and value < rule["value"]) or (rule["op"] == ">" and value > rule["value"]):
            reasons.append(f"{rule['feature']}{rule['op']}{rule['value']}")
        elif rule["op"] not in {"<", ">"}:
            raise ValueError(f"Unsupported rule operator: {rule['op']}")
    return ("reject" if reasons else "keep"), reasons


def gate_outcome(features, labels, rules):
    """Effect of a gate on a labelled sample: precision and audio failures kept."""
    kept, rejected, failed = [], [], []
    for pid, label in labels.items():
        decision, _ = apply_gate(features.get(pid, {"status": "failed", "failure_reason": "missing_features"}), rules)
        (kept if decision == "keep" else rejected if decision == "reject" else failed).append(pid)

    def summary(ids):
        known = [labels[p] for p in ids if labels[p]["pass_all"] is not None]
        audio = [labels[p] for p in ids if labels[p]["audio_clean"] is not None]
        return {"n": len(ids), "pass_all": sum(l["pass_all"] for l in known),
                "precision": round(sum(l["pass_all"] for l in known) / len(known), 4) if known else None,
                "audio_fail": sum(1 - l["audio_clean"] for l in audio)}
    return {"kept": summary(kept), "rejected": summary(rejected),
            "feature_failed": len(failed), "rules": rules}


def pitch_audit(features, ids, rules, split_hz=165.0):
    """Rejection rate for lower- vs higher-pitched voices (bias check, not a gate)."""
    groups = {"low_pitch": [0, 0], "high_pitch": [0, 0], "pitch_unknown": [0, 0]}
    for pid in ids:
        row = features.get(pid, {})
        decision, _ = apply_gate(row, rules) if row else ("feature_failed", [])
        try:
            f0 = float(row.get("f0_median_hz", "nan"))
        except ValueError:
            f0 = float("nan")
        key = "pitch_unknown" if not math.isfinite(f0) else "low_pitch" if f0 < split_hz else "high_pitch"
        groups[key][0] += 1
        groups[key][1] += decision == "reject"
    return {k: {"n": n, "rejected": r, "rate": round(r / n, 4) if n else None} for k, (n, r) in groups.items()}


def cohen_kappa(sheet_a, sheet_b, column="audio_clean"):
    """Agreement between two raters on one binary check (pairs both answered)."""
    a = {r["pair_id"]: _flag(r.get(column)) for r in sheet_a}
    b = {r["pair_id"]: _flag(r.get(column)) for r in sheet_b}
    both = [(a[k], b[k]) for k in a if k in b and a[k] is not None and b[k] is not None]
    if not both:
        return {"n": 0, "kappa": None}
    x = np.array(both)
    observed = float(np.mean(x[:, 0] == x[:, 1]))
    pa, pb = x[:, 0].mean(), x[:, 1].mean()
    expected = float(pa * pb + (1 - pa) * (1 - pb))
    kappa = None if expected == 1 else round((observed - expected) / (1 - expected), 4)
    return {"n": len(both), "observed_agreement": round(observed, 4), "kappa": kappa}


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(centre - half, 4), round(centre + half, 4)
