"""
compare_models.py
=================
Compares IndicXlit vs MixLID gold-label outputs against devset reference.

Usage:
    # Two-model comparison (IndicXlit vs MixLID)
    python compare_models.py --lang hi
    python compare_models.py --lang ta
    python compare_models.py --lang all

    # Single-model evaluation
    python compare_models.py --model data/paired_hi_v13.jsonl --lang hi
    python compare_models.py --model data/paired_ta_v13.jsonl --ref data/devset_ta.jsonl

Metrics:
  - Exact Match (EM)
  - Character Error Rate (CER)
  - Word Error Rate (WER)
  - Category-level accuracy  (AMOUNT / DATE / TIME / ID)
  - Facts & Names Score      (/3.0)   = 3 × share of facts/names heard correctly
  - Mixed-Language Score     (/2.0)   = 2 × share of sentences with WER ≤ 0.20
  - Total Score              (/5.0)
  - Side-by-side diff for mismatches
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from difflib import SequenceMatcher
from typing import Optional

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA = Path("data")

PATHS = {
    "hi": {
        "ref":    DATA / "devset_hi.jsonl",
        "xlit":   DATA / "paired_hi_v10.jsonl",
        "mix":    DATA / "paired_hi_v10_mix.jsonl",
    },
    "ta": {
        "ref":    DATA / "devset_ta.jsonl",
        "xlit":   DATA / "paired_ta_v10.jsonl",
        "mix":    DATA / "paired_ta_v10_mix.jsonl",
    },
}

# ---------------------------------------------------------------------------
# Category detectors (regex on the MESSY side to tag each sentence)
# ---------------------------------------------------------------------------
_RE_AMOUNT  = re.compile(r"₹\s*[\d,]+(?:\.\d+)?(?:\s*(?:lakh|lac|crore|cr|k\b))?", re.I)
_RE_DATE    = re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b")
_RE_TIME    = re.compile(r"\b\d{1,2}:\d{2}\s*(?:AM|PM)\b", re.I)
_RE_ID      = re.compile(r"\b(?:APP|SRN|ACK|CERT|TOKEN|DL|REF|TXN|UPI|IMPS|NEFT|RTGS|PNR|DP)[A-Z0-9]{4,}\b", re.I)

def detect_cats(text: str) -> set:
    cats = set()
    if _RE_AMOUNT.search(text):  cats.add("AMOUNT")
    if _RE_DATE.search(text):    cats.add("DATE")
    if _RE_TIME.search(text):    cats.add("TIME")
    if _RE_ID.search(text):      cats.add("ID")
    return cats

# ---------------------------------------------------------------------------
# Import expand helpers (for Facts & Names metric)
# ---------------------------------------------------------------------------
try:
    from utils import (
        expand_amount_hi, expand_amount_ta,
        expand_date_hi,   expand_date_ta,
        expand_id,
    )
    _UTILS_OK = True
except ImportError:
    _UTILS_OK = False

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def cer(pred: str, ref: str) -> float:
    """Character Error Rate = edit_distance / len(ref)."""
    if not ref:
        return 0.0
    # Levenshtein via SequenceMatcher opcodes
    sm = SequenceMatcher(None, pred, ref)
    edits = sum(
        max(i2 - i1, j2 - j1)
        for tag, i1, i2, j1, j2 in sm.get_opcodes()
        if tag != "equal"
    )
    return edits / len(ref)

def wer(pred: str, ref: str) -> float:
    """Word Error Rate = edit_distance(words) / len(ref_words)."""
    p, r = pred.split(), ref.split()
    if not r:
        return 0.0
    sm = SequenceMatcher(None, p, r)
    edits = sum(
        max(i2 - i1, j2 - j1)
        for tag, i1, i2, j1, j2 in sm.get_opcodes()
        if tag != "equal"
    )
    return edits / len(r)


# ---------------------------------------------------------------------------
# Facts & Names metric  (3 pts)
# ---------------------------------------------------------------------------
_RE_ID_STRICT = re.compile(
    r"\b(?:APP|SRN|ACK|CERT|TOKEN|DL|REF|TXN|PNR|DP)[A-Z0-9]{4,}\b", re.I
)
_RE_NAME = re.compile(r"\b[A-Z][a-z]{2,}\b")   # TitleCase words ≥ 3 chars


def _fact_hit_rate(messy: str, pred: str, ref: str, lang: str) -> Optional[float]:
    """
    Extract entity mentions from messy text, expand to spoken form,
    check if each spoken form appears in pred.

    Returns hit_rate ∈ [0, 1], or None if no facts found in this sentence.
    """
    facts: list[str] = []   # expected spoken forms

    if _UTILS_OK:
        # Amounts
        for m in _RE_AMOUNT.finditer(messy):
            raw = m.group(0)
            spoken = expand_amount_hi(raw) if lang == "hi" else expand_amount_ta(raw)
            if spoken and spoken != raw:
                facts.append(spoken)

        # Dates
        for m in _RE_DATE.finditer(messy):
            raw = m.group(0)
            spoken = expand_date_hi(raw) if lang == "hi" else expand_date_ta(raw)
            if spoken and spoken != raw:
                facts.append(spoken)

        # Alphanumeric IDs (spelled out)
        for m in _RE_ID_STRICT.finditer(messy):
            raw = m.group(0)
            spoken = expand_id(raw, lang)
            if spoken:
                facts.append(spoken)

    # Names — TitleCase words in messy that also appear in reference clean text
    for m in _RE_NAME.finditer(messy):
        name = m.group(0)
        if name in ref:          # name preserved in Devanagari output
            facts.append(name)

    if not facts:
        return None              # no facts to evaluate → exclude from average

    hits = sum(1 for f in facts if f in pred)
    return hits / len(facts)


def facts_score(records: list[dict], lang: str) -> tuple[float, float]:
    """
    Compute Facts & Names score over a list of result dicts.
    Each dict has keys: messy, pred, ref.

    Returns: (score_out_of_3, avg_hit_rate)
    """
    rates = []
    for r in records:
        hr = _fact_hit_rate(r["messy"], r["pred"], r["ref"], lang)
        if hr is not None:
            rates.append(hr)
    avg = sum(rates) / len(rates) if rates else 1.0
    return round(3 * avg, 3), round(avg, 4)


# ---------------------------------------------------------------------------
# Mixed-Language Reading metric  (2 pts)
# ---------------------------------------------------------------------------
ML_PASS_WER_THRESHOLD = 0.20   # WER ≤ 20% → listener "passes"


def ml_score(records: list[dict]) -> tuple[float, float]:
    """
    Compute Mixed-Language Reading score.
    A sentence "passes" if WER ≤ ML_PASS_WER_THRESHOLD.

    Returns: (score_out_of_2, pass_rate)
    """
    if not records:
        return 0.0, 0.0
    passes = sum(1 for r in records if wer(r["pred"], r["ref"]) <= ML_PASS_WER_THRESHOLD)
    rate = passes / len(records)
    return round(2 * rate, 3), round(rate, 4)

# ---------------------------------------------------------------------------
# Load helpers
# ---------------------------------------------------------------------------
def load_jsonl(path: Path) -> dict:
    """Returns {id: row} dict."""
    if not path.exists():
        print(f"  [MISSING] {path}")
        return {}
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows[row["id"]] = row
    return rows

# ---------------------------------------------------------------------------
# Single-model evaluation
# ---------------------------------------------------------------------------
def eval_single(model_path: Path, ref_path: Path, lang: str,
                model_name: str = None, show_diffs: bool = True, top_n_diffs: int = 5):
    """
    Evaluate one model output against a reference devset.
    Prints all metrics including Facts & Names and Mixed-Language scores.
    """
    ref_rows   = load_jsonl(ref_path)
    model_rows = load_jsonl(model_path)

    if not ref_rows:
        print(f"  [ERROR] Reference file not found: {ref_path}")
        return
    if not model_rows:
        print(f"  [ERROR] Model file not found: {model_path}")
        return

    label = model_name or model_path.name
    lang_label = "Hindi (Hinglish)" if lang == "hi" else "Tamil (Tanglish)"

    ids = sorted(ref_rows.keys())
    n   = len(ids)
    missing = 0
    records = []

    for id_ in ids:
        ref_clean = ref_rows[id_].get("clean", "").strip()
        messy     = ref_rows[id_].get("messy", ref_rows[id_].get("text", ""))
        cats      = detect_cats(messy)

        if id_ not in model_rows:
            missing += 1
            continue

        pred = model_rows[id_].get("clean", "").strip()
        records.append({
            "id": id_, "messy": messy, "pred": pred, "ref": ref_clean,
            "em": int(pred == ref_clean),
            "cer": cer(pred, ref_clean),
            "wer": wer(pred, ref_clean),
            "cats": cats,
        })

    def avg(key):
        return sum(r[key] for r in records) / len(records) if records else float("nan")

    f_score, f_rate = facts_score(records, lang)
    m_score, m_rate = ml_score(records)
    total = round(f_score + m_score, 3)

    W = 34
    print(f"\n{'='*60}")
    print(f"  Single-Model Evaluation")
    print(f"{'='*60}")
    print(f"  Model    : {label}")
    print(f"  Language : {lang_label}")
    print(f"  Ref      : {ref_path}")
    print(f"  Sentences: {n}  |  Evaluated: {len(records)}  |  Missing: {missing}")
    print(f"{'='*60}")
    print(f"  {'Metric':<{W}} {'Value':>10}")
    print(f"  {'-'*(W+12)}")
    print(f"  {'Exact Match (%)':<{W}} {avg('em')*100:>10.2f}")
    print(f"  {'CER (%)':<{W}} {avg('cer')*100:>10.2f}")
    print(f"  {'WER (%)':<{W}} {avg('wer')*100:>10.2f}")
    print(f"  {'-'*(W+12)}")
    print(f"  {'Facts & Names  score  (/ 3.0)':<{W}} {f_score:>10.3f}  [{f_rate*100:.1f}% facts correct]")
    print(f"  {'Mixed-Language score  (/ 2.0)':<{W}} {m_score:>10.3f}  [{m_rate*100:.1f}% sentences pass]")
    print(f"  {'TOTAL SCORE           (/ 5.0)':<{W}} {total:>10.3f}")
    print(f"{'='*60}")

    # Category breakdown
    all_cats = ["AMOUNT", "DATE", "TIME", "ID"]
    print(f"\n  Category breakdown:")
    print(f"  {'Category':<12} {'N':>4}  {'EM%':>8}  {'CER%':>8}  {'WER%':>8}")
    print(f"  {'-'*48}")
    for cat in all_cats:
        sub = [r for r in records if cat in r["cats"]]
        if not sub:
            continue
        print(f"  {cat:<12} {len(sub):>4}  "
              f"{sum(r['em'] for r in sub)/len(sub)*100:>8.1f}  "
              f"{sum(r['cer'] for r in sub)/len(sub)*100:>8.1f}  "
              f"{sum(r['wer'] for r in sub)/len(sub)*100:>8.1f}")

    if show_diffs and records:
        worst = sorted(records, key=lambda r: r["cer"], reverse=True)[:top_n_diffs]
        print(f"\n  Top {top_n_diffs} hardest sentences (worst CER):")
        for r in worst:
            print(f"\n  [{r['id']}]  CER={r['cer']*100:.1f}%  WER={r['wer']*100:.1f}%")
            print(f"    MESSY : {r['messy'][:90]}")
            print(f"    REF   : {r['ref'][:90]}")
            print(f"    PRED  : {r['pred'][:90]}")


# ---------------------------------------------------------------------------
# Compare one language
# ---------------------------------------------------------------------------
def compare_lang(lang: str, show_diffs: bool = True, top_n_diffs: int = 5):
    p = PATHS[lang]
    ref_rows  = load_jsonl(p["ref"])
    xlit_rows = load_jsonl(p["xlit"])
    mix_rows  = load_jsonl(p["mix"])

    if not ref_rows:
        print(f"  Reference file missing for {lang}, skipping.")
        return

    ids = sorted(ref_rows.keys())
    n   = len(ids)

    results = {"xlit": [], "mix": []}   # list of (id, em, cer, wer, cats)
    missing = {"xlit": 0, "mix": 0}

    for id_ in ids:
        ref_clean   = ref_rows[id_].get("clean", "").strip()
        messy       = ref_rows[id_].get("messy", ref_rows[id_].get("text", ""))
        cats        = detect_cats(messy)

        for model, store in [("xlit", xlit_rows), ("mix", mix_rows)]:
            if id_ not in store:
                missing[model] += 1
                continue
            pred = store[id_].get("clean", "").strip()
            em   = int(pred == ref_clean)
            c    = cer(pred, ref_clean)
            w    = wer(pred, ref_clean)
            results[model].append({
                "id": id_, "em": em, "cer": c, "wer": w,
                "cats": cats, "pred": pred, "ref": ref_clean, "messy": messy,
            })

    # ---------------------------------------------------------------------------
    # Print summary
    # ---------------------------------------------------------------------------
    lang_label = "Hindi (Hinglish)" if lang == "hi" else "Tamil (Tanglish)"
    print(f"\n{'='*70}")
    print(f"  Language : {lang_label}   |   Reference sentences : {n}")
    print(f"{'='*70}")

    all_cats = ["AMOUNT", "DATE", "TIME", "ID"]

    header = f"  {'Metric':<30} {'IndicXlit':>12} {'MixLID':>12}"
    print(header)
    print(f"  {'-'*54}")

    def avg(lst, key):
        return sum(r[key] for r in lst) / len(lst) if lst else float("nan")

    for model_a, model_b in [("xlit", "mix")]:
        ra, rb = results[model_a], results[model_b]

        fa_score, fa_rate = facts_score(ra, lang)
        fb_score, fb_rate = facts_score(rb, lang)
        ma_score, ma_rate = ml_score(ra)
        mb_score, mb_rate = ml_score(rb)
        total_a = round(fa_score + ma_score, 3)
        total_b = round(fb_score + mb_score, 3)

        metrics = [
            ("Exact Match (%)",     avg(ra, "em") * 100,  avg(rb, "em") * 100),
            ("CER (%)",             avg(ra, "cer") * 100, avg(rb, "cer") * 100),
            ("WER (%)",             avg(ra, "wer") * 100, avg(rb, "wer") * 100),
            ("Missing sentences",   missing["xlit"],       missing["mix"]),
        ]
        for label, va, vb in metrics:
            winner = ""
            if label != "Missing sentences":
                if label == "Exact Match (%)":
                    winner = " ◀ xlit" if va > vb else (" ◀ mix" if vb > va else "")
                else:
                    winner = " ◀ xlit" if va < vb else (" ◀ mix" if vb < va else "")
            print(f"  {label:<30} {va:>11.2f}  {vb:>11.2f}  {winner}")

        print(f"  {'-'*54}")
        print(f"  {'Facts & Names  (/3.0)':<30} {fa_score:>11.3f}  {fb_score:>11.3f}"
              f"  {'◀ xlit' if fa_score > fb_score else ('◀ mix' if fb_score > fa_score else '')}")
        print(f"  {'  hit rate':<30} {fa_rate*100:>10.1f}%  {fb_rate*100:>10.1f}%")
        print(f"  {'Mixed-Language (/2.0)':<30} {ma_score:>11.3f}  {mb_score:>11.3f}"
              f"  {'◀ xlit' if ma_score > mb_score else ('◀ mix' if mb_score > ma_score else '')}")
        print(f"  {'  pass rate':<30} {ma_rate*100:>10.1f}%  {mb_rate*100:>10.1f}%")
        print(f"  {'-'*54}")
        print(f"  {'TOTAL SCORE   (/5.0)':<30} {total_a:>11.3f}  {total_b:>11.3f}"
              f"  {'◀ xlit' if total_a > total_b else ('◀ mix' if total_b > total_a else '')}")

    # Per-category breakdown
    print(f"\n  {'Category breakdown':}")
    print(f"  {'Category':<12} {'N':>4}  {'Xlit EM%':>10}  {'Mix EM%':>10}  {'Xlit CER%':>10}  {'Mix CER%':>10}")
    print(f"  {'-'*62}")

    for cat in all_cats:
        xa = [r for r in results["xlit"] if cat in r["cats"]]
        xb = [r for r in results["mix"]  if cat in r["cats"]]
        n_cat = len(xa)
        if n_cat == 0:
            continue
        xlit_em  = avg(xa, "em") * 100
        mix_em   = avg(xb, "em") * 100 if xb else float("nan")
        xlit_cer = avg(xa, "cer") * 100
        mix_cer  = avg(xb, "cer") * 100 if xb else float("nan")
        winner_em  = "◀ xlit" if xlit_em  > mix_em  else ("◀ mix" if mix_em  > xlit_em  else "tie")
        winner_cer = "◀ xlit" if xlit_cer < mix_cer else ("◀ mix" if mix_cer < xlit_cer else "tie")
        print(f"  {cat:<12} {n_cat:>4}  {xlit_em:>10.1f}  {mix_em:>10.1f}  {xlit_cer:>10.1f}  {mix_cer:>10.1f}  EM:{winner_em}  CER:{winner_cer}")

    # ---------------------------------------------------------------------------
    # Side-by-side diffs (worst CER cases where models disagree)
    # ---------------------------------------------------------------------------
    if show_diffs and results["xlit"] and results["mix"]:
        # Find cases where models differ most from ref
        xlit_map = {r["id"]: r for r in results["xlit"]}
        mix_map  = {r["id"]: r for r in results["mix"]}

        common = [id_ for id_ in xlit_map if id_ in mix_map]
        # Sort by max(xlit_cer, mix_cer) descending
        common.sort(key=lambda i: max(xlit_map[i]["cer"], mix_map[i]["cer"]), reverse=True)

        print(f"\n  Top {top_n_diffs} hardest sentences (worst CER across both models):")
        for id_ in common[:top_n_diffs]:
            xr = xlit_map[id_]
            mr = mix_map[id_]
            print(f"\n  [{id_}]")
            print(f"    MESSY : {xr['messy'][:90]}")
            print(f"    REF   : {xr['ref'][:90]}")
            print(f"    XLIT  : {xr['pred'][:90]}  (CER={xr['cer']*100:.1f}%)")
            print(f"    MIX   : {mr['pred'][:90]}  (CER={mr['cer']*100:.1f}%)")

        # Also show cases where one model clearly beats the other
        better_xlit = [(i, xlit_map[i]["cer"] - mix_map[i]["cer"])
                       for i in common if mix_map[i]["cer"] - xlit_map[i]["cer"] > 0.1]
        better_mix  = [(i, mix_map[i]["cer"] - xlit_map[i]["cer"])
                       for i in common if xlit_map[i]["cer"] - mix_map[i]["cer"] > 0.1]

        if better_xlit:
            print(f"\n  Sentences where IndicXlit clearly beats MixLID (ΔCER > 10%):")
            for id_, delta in sorted(better_xlit, key=lambda x: -x[1])[:3]:
                xr, mr = xlit_map[id_], mix_map[id_]
                print(f"    [{id_}] xlit={xr['cer']*100:.1f}%  mix={mr['cer']*100:.1f}%")
                print(f"      MESSY: {xr['messy'][:80]}")

        if better_mix:
            print(f"\n  Sentences where MixLID clearly beats IndicXlit (ΔCER > 10%):")
            for id_, delta in sorted(better_mix, key=lambda x: -x[1])[:3]:
                xr, mr = xlit_map[id_], mix_map[id_]
                print(f"    [{id_}] mix={mr['cer']*100:.1f}%  xlit={xr['cer']*100:.1f}%")
                print(f"      MESSY: {xr['messy'][:80]}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate model output(s) on devset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Two-model comparison (IndicXlit vs MixLID)
  python compare_models.py --lang hi
  python compare_models.py --lang all

  # Single-model evaluation
  python compare_models.py --model data/paired_hi_v13.jsonl --lang hi
  python compare_models.py --model data/sarvam_hi.jsonl --ref data/devset_hi.jsonl --lang hi
        """,
    )
    parser.add_argument("--lang",    choices=["hi", "ta", "all"], default="all",
                        help="Language to evaluate (default: all)")
    parser.add_argument("--no-diff", action="store_true",
                        help="Skip side-by-side diff examples")
    parser.add_argument("--top",     type=int, default=5,
                        help="Number of diff examples to show (default: 5)")
    # Single-model mode
    parser.add_argument("--model",   type=Path, default=None,
                        help="JSONL file of model outputs for single-model evaluation")
    parser.add_argument("--ref",     type=Path, default=None,
                        help="JSONL devset reference (auto-detected from --lang if omitted)")
    args = parser.parse_args()

    if args.model:
        # Single-model mode
        lang = args.lang if args.lang != "all" else "hi"   # default hi when not specified
        if args.lang == "all":
            print("  [INFO] --model requires a specific --lang; defaulting to 'hi'.")
        ref_path = args.ref or PATHS[lang]["ref"]
        eval_single(
            model_path=args.model,
            ref_path=ref_path,
            lang=lang,
            show_diffs=not args.no_diff,
            top_n_diffs=args.top,
        )
    else:
        # Two-model comparison mode
        langs = ["hi", "ta"] if args.lang == "all" else [args.lang]
        for lang in langs:
            compare_lang(lang, show_diffs=not args.no_diff, top_n_diffs=args.top)
    print()

if __name__ == "__main__":
    main()
