#!/usr/bin/env python3
"""Run 2, CPU: filters, transcript choice, tiers and the two manifests (recommended settings).

Filters (reason recorded for every rejected clip):
  run1   Run 1 transcript present (asr_complete + RESPIN scored)
  lang   lid_score >= 0.4                      (calibration: 0/16 Hindi kept, 55/78 Maithili kept)
  dur    2.5 s <= VAD speech <= 15 s
  speed  6 <= characters per second <= 20
  audio  clipped-sample fraction <= 0.001; SNR estimate >= --snr-min (off unless given)
Tiers (text actually used in the manifest):
  H+  human Vaani transcript, and Run 1 ASR is within 5% of it      -> human text
  H   human Vaani transcript (non-empty, no restricted markers)      -> human text
  A   two of the models give identical words                         -> the agreed text
  B   two of the models within 5% (character distance)               -> text of the closest pair
      models: R = Run 1 RNN-T, W = w2v-BERT (LM or greedy), M = AI4Bharat Maithili RNN-T (option 2, if run);
      pairs containing R are preferred
Option 1 (default on): an A/B clip rejected only for being short (>= --abs-min-sec) or for speed is kept.
  C   everything else that passed the filters                        (not in a manifest)
Manifests: precision = H+ H A ; balanced = H+ H A B.
With --gold (calibration only): exactness per tier and manifest against the native gold.

Run with the p1-asr python (team text parsing):
  .cache/venvs/p1-asr/bin/python -B scripts/data/part1_run2_select.py --run1-tag run1_pool_v1 --w2v-tag run2_pool_v1
"""
import argparse, csv, datetime, glob, hashlib, json, os, re, statistics as st, sys, unicodedata
from pathlib import Path

REPO = Path(os.environ.get("REPO", Path.home() / "HP-4"))
sys.path.insert(0, str(REPO / "src"))
csv.field_size_limit(2**31 - 1)
ALLOWED_PAIRS = {"RW", "WM"}
TIERS = ("H+", "H", "A", "B", "C")
MANIFESTS = {"final": ("H+", "H", "A", "B"),  # team decision 2026-11-10: grades H+, H, A and B
             "precision": ("H+", "H", "A"), "balanced": ("H+", "H", "A", "B")}
MANIFEST_COLUMNS = ["source_id", "segment_id", "audio_sha256", "audio_path", "start_ms", "end_ms", "speech_seconds",
                    "text", "text_source", "tier", "lid_score", "mai_lp", "snr_db", "clip_frac"]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rd(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("source_id")]


def words(t):
    t = unicodedata.normalize("NFC", t or "")
    t = re.sub(r"\[[^\]]*\]|<[^>]*>|\([^)]*\)|\{[^}]*\}", " ", t)
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in t).split()


def ed(a, b):
    if len(a) < len(b):
        a, b = b, a
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]


def dist(a, b):
    a, b = " ".join(words(a)), " ".join(words(b))
    return ed(a, b) / max(1, len(a), len(b))


def agreement(r_text, w_texts, m_text, near):
    """Pairwise agreement between Run 1 RNN-T (R), w2v-BERT (W: LM or greedy, closest used) and the AI4Bharat
    Maithili model (M). A = some pair has identical words; B = some pair within `near`; else C.
    The text comes from the agreeing pair, preferring a pair that contains R."""
    systems = {"R": [r_text] if words(r_text) else [], "W": [t for t in w_texts if words(t)],
               "M": [m_text] if words(m_text) else []}
    pairs = []
    for p, q in (("R", "W"), ("R", "M"), ("W", "M")):
        best = None
        for ta in systems[p]:
            for tb in systems[q]:
                d = 0.0 if words(ta) == words(tb) else dist(ta, tb)
                if best is None or d < best[0]:
                    best = (d, ta, tb)
        if best:
            pairs.append((p + q, *best))
    names = {"RW": "dist_asr_w2v", "RM": "dist_asr_ai4b", "WM": "dist_w2v_ai4b"}
    dists = {v: "" for v in names.values()}
    for k, d, _, _ in pairs:
        dists[names[k]] = round(d, 4)
    pairs = [p for p in pairs if p[0] in ALLOWED_PAIRS]  # distances are still recorded for every pair
    if not pairs:
        return "C", "", "", 0, dists
    pairs.sort(key=lambda t: (t[1], 0 if "R" in t[0] else 1))
    key, d, text, _ = pairs[0]
    level = "A" if d == 0 else "B" if d <= near else "C"
    votes = sum(any(words(t) == words(text) for t in ts) for ts in systems.values())
    return level, text, key, votes, dists


def parser():
    try:
        from rime.part1_data.batch import parse_text
        return lambda t: parse_text(t, "ascii"), "rime.part1_data.batch.parse_text(digits=ascii)"
    except Exception:
        return lambda t: " ".join(words(t)), "fallback word normalisation"


def main():
    started, t_start = now(), datetime.datetime.now(datetime.timezone.utc)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run1-tag", required=True)
    ap.add_argument("--w2v-tag", required=True)
    ap.add_argument("--min-lid", type=float, default=0.4)
    ap.add_argument("--min-sec", type=float, default=2.5)
    ap.add_argument("--max-sec", type=float, default=15.0)
    ap.add_argument("--min-cps", type=float, default=6.0)
    ap.add_argument("--max-cps", type=float, default=20.0)
    ap.add_argument("--max-clip-frac", type=float, default=0.001)
    ap.add_argument("--snr-min", type=float, default=None)
    ap.add_argument("--near", type=float, default=0.05, help="max character distance for H+ and B")
    ap.add_argument("--pairs", default="RW,WM",
                    help="model pairs allowed to form A/B. Default excludes RM: on 5,864 human-transcribed clips, "
                         "RM agreement (both AI4Bharat IndicConformers) was no better than no agreement")
    ap.add_argument("--gold", help="calibration gold CSV (source_id,gold_text,usable,language)")
    ap.add_argument("--no-override", dest="override", action="store_false",
                    help="option 1 off: do not let model agreement override the short-duration and speed rules")
    ap.add_argument("--abs-min-sec", type=float, default=1.5, help="hard minimum even with agreement")
    ap.add_argument("--third-tag", help="run tag holding ai4b_shard*.csv (option 2); default: --w2v-tag")
    ap.add_argument("--out-name", default="selection", help="output folder under runs/part1_data/<w2v-tag>/")
    a = ap.parse_args()
    global ALLOWED_PAIRS
    ALLOWED_PAIRS = {p.strip() for p in a.pairs.split(",") if p.strip()}
    parse, parse_name = parser()
    run_dir = REPO / "runs/part1_data" / a.run1_tag
    out = REPO / "runs/part1_data" / a.w2v_tag / a.out_name
    out.mkdir(parents=True, exist_ok=True)
    cand_path = run_dir / "merged/candidates_all.csv"
    rows = rd(cand_path)

    def load(pattern):
        found, table = sorted(glob.glob(pattern)), {}
        for j in found:
            for r in rd(j):
                if r.get("status") == "complete" or r["source_id"] not in table:
                    table[r["source_id"]] = r
        return found, table
    journals, w2v = load(str(REPO / "runs/part1_data" / a.w2v_tag / "w2v_shard*.csv"))
    third_journals, third = load(str(REPO / "runs/part1_data" / (a.third_tag or a.w2v_tag) / "ai4b_shard*.csv"))
    journals = journals + third_journals
    den = json.loads((REPO / "configs/part1_data/denoising.json").read_text(encoding="utf-8-sig"))
    inv_path = REPO / den["manifest_dir"] / "source_inventory.csv"
    ids = {r["source_id"] for r in rows}
    inv = {r["source_id"]: r for r in rd(inv_path) if r["source_id"] in ids}
    table, reasons = [], {}
    for r in rows:
        sid = r["source_id"]
        x = dict(source_id=sid, segment_id=r["segment_id"], audio_sha256=r["audio_sha256"],
                 audio_path=inv.get(sid, {}).get("audio_path", ""), start_ms=r["start_ms"], end_ms=r["end_ms"],
                 speech_seconds=r["speech_seconds"], lid_score=r.get("lid_score", ""), mai_lp=r.get("mai_lp", ""),
                 asr_text=r.get("parsed_text", ""))
        w = w2v.get(sid, {})
        m = third.get(sid, {})
        x.update(w2v_greedy=w.get("w2v_greedy", ""), w2v_lm=w.get("w2v_lm", ""), ai4b_rnnt=m.get("ai4b_rnnt", ""),
                 snr_db=w.get("snr_db", ""), clip_frac=w.get("clip_frac", ""))
        i = inv.get(sid, {})
        human = parse(i.get("original_transcript", "")) if i.get("transcript_group") == "nonempty_original" else ""
        x["human_text"] = human
        sec = float(r["speech_seconds"] or 0)
        cps = len("".join(words(x["asr_text"]))) / max(sec, 0.1)
        x["cps"] = round(cps, 2)
        level, text, pair, votes, dists = agreement(x["asr_text"], [t for t in (x["w2v_lm"], x["w2v_greedy"]) if t],
                                                    x["ai4b_rnnt"], a.near)
        x.update(agree_level=level, agree_pair=pair, votes=votes, **dists)
        reason = ""
        if r.get("run1_status") != "asr_complete" or r.get("respin_status") != "scored":
            reason = "run1:" + (r.get("run1_status") or "missing")
        elif float(r["lid_score"]) < a.min_lid:
            reason = "lang"
        elif not a.min_sec <= sec <= a.max_sec:
            reason = "dur"
        elif not a.min_cps <= cps <= a.max_cps:
            reason = "speed"
        elif w.get("clip_frac") and float(w["clip_frac"]) > a.max_clip_frac:
            reason = "audio:clipping"
        elif a.snr_min is not None and w.get("snr_db") and float(w["snr_db"]) < a.snr_min:
            reason = "audio:snr"
        # Option 1: two models agreeing is strong evidence of real speech, so agreement overrides the duration
        # (short side only, never below --abs-min-sec) and speed rules.
        x["override"] = ""
        if a.override and level in ("A", "B") and (
                (reason == "dur" and a.abs_min_sec <= sec < a.min_sec) or reason == "speed"):
            x["override"], reason = reason, ""
            # the exception lifts only the length/speaking-rate rules: the audio checks still apply
            if w.get("clip_frac") and float(w["clip_frac"]) > a.max_clip_frac:
                x["override"], reason = "", "audio:clipping"
            elif a.snr_min is not None and w.get("snr_db") and float(w["snr_db"]) < a.snr_min:
                x["override"], reason = "", "audio:snr"
        x["reject_reason"] = reason
        if not reason:
            d_h = dist(human, x["asr_text"]) if human else None
            x["dist_asr_human"] = "" if d_h is None else round(d_h, 4)
            if human:
                x["tier"], x["text"], x["text_source"] = ("H+" if d_h <= a.near else "H"), human, "human_vaani"
            elif level == "A":
                x["tier"], x["text"], x["text_source"] = "A", parse(text), f"asr_agreed_{pair}"
            elif level == "B":
                x["tier"], x["text"], x["text_source"] = "B", parse(text), f"asr_near_{pair}"
            else:
                x["tier"], x["text"], x["text_source"] = "C", x["asr_text"], "asr_rnnt"
        else:
            x.update(tier="", text="", text_source="", dist_asr_human="")
        reasons[reason or "passed"] = reasons.get(reason or "passed", 0) + 1
        table.append(x)
    cols = list(table[0].keys())
    with open(out / "clip_table.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(table)
    hours = lambda xs: round(sum(float(t["speech_seconds"] or 0) for t in xs) / 3600, 2)
    tiers = {t: [x for x in table if x["tier"] == t] for t in TIERS}
    summary = dict(created_utc=now(), run1_tag=a.run1_tag, w2v_tag=a.w2v_tag, clips=len(table),
                   w2v_rows=len(w2v), ai4b_rows=len(third), filter_counts=reasons,
                   overrides={k: sum(1 for x in table if x["override"] == k) for k in ("dur", "speed")},
                   agreement_pairs={k: sum(1 for x in table if x["tier"] in ("A", "B") and x["agree_pair"] == k)
                                    for k in ("RW", "RM", "WM")},
                   tiers={t: dict(pairs=len(v), hours=hours(v)) for t, v in tiers.items()},
                   settings={k: v for k, v in vars(a).items() if k != "gold"}, text_parser=parse_name,
                   inputs=dict(run1_candidates_sha256=sha256_file(cand_path), inventory_sha256=sha256_file(inv_path),
                               w2v_journals={Path(j).name: sha256_file(j) for j in journals}),
                   code_sha256=sha256_file(Path(__file__)), manifests={})
    for name, keep in MANIFESTS.items():
        m = [x for x in table if x["tier"] in keep]
        path = out / f"manifest_{name}.csv"
        with open(path, "w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(m)
        summary["manifests"][name] = dict(tiers=list(keep), pairs=len(m), hours=hours(m), sha256=sha256_file(path))
    if a.gold:
        gold = {g["source_id"]: g for g in rd(a.gold)}
        def score(xs, field):
            xs = [x for x in xs if x["source_id"] in gold and words(gold[x["source_id"]]["gold_text"])]
            if not xs:
                return dict(n=0)
            c = [dist(gold[x["source_id"]]["gold_text"], x[field]) for x in xs]
            return dict(n=len(xs), exact=sum(words(gold[x["source_id"]]["gold_text"]) == words(x[field]) for x in xs),
                        cer_le_2=sum(v <= .02 for v in c), cer_le_5=sum(v <= .05 for v in c),
                        median_cer=round(st.median(c), 3),
                        hindi=sum(gold[x["source_id"]]["language"] == "hindi" for x in xs),
                        unusable=sum(gold[x["source_id"]]["usable"].lower().startswith("n") for x in xs))
        summary["calibration"] = dict(
            tiers={t: score(v, "text") for t, v in tiers.items()},
            manifests={n: score([x for x in table if x["tier"] in k], "text") for n, k in MANIFESTS.items()},
            all_passed_filters_asr_text=score([x for x in table if not x["reject_reason"]], "asr_text"),
            note="dist = character edit distance / length (CER-like); exact = identical words to gold")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary.update(started_utc=started, ended_utc=now(), command=" ".join(sys.argv),
                   elapsed_seconds=round((datetime.datetime.now(datetime.timezone.utc) - t_start).total_seconds(), 1),
                   host=os.uname().nodename if hasattr(os, "uname") else "", python=sys.version.split()[0])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("clips", "filter_counts", "overrides", "tiers", "manifests",
                                             "elapsed_seconds")}, indent=2))
    if "calibration" in summary:
        print(json.dumps(summary["calibration"], indent=2))


if __name__ == "__main__":
    main()
