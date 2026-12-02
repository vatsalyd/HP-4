"""
review_labels.py - find (and optionally fix) wrong labels in a mappings jsonl before training.

Checks, per token:
  ENT   the token has an entity shape (₹ amount, dd/mm/yyyy date, hh:mm time, email, OTP/reference ID, small number)
        but a different label                                   -> fix: the shape's label
  H>E   labelled H, but it is an English dictionary word and not a known romanised-Hindi word
        (Qwen tagged 'months' as Hindi)                        -> fix: E
  E>H   labelled E, but it is a known romanised-Hindi word and not a common English word -> fix: H
  NAME  labelled Name but written in lowercase                 -> report only
The ambiguous words (me to do hi par mat tab jab din lag ban) are never touched here: build_labeller_data_1_relabel.py
decides them from context.

    python review_labels.py mappings_v5_hi.jsonl                       # report: counts + examples
    python review_labels.py mappings_v5_hi.jsonl --fix fixed.jsonl     # write a corrected copy
    python review_labels.py mappings_v5_hi.jsonl --only H>E --show 50  # look at one error type
"""
import argparse, collections, json, os, re, sys

from rime.part3_reader.labeller import work_dir
H = work_dir()
sys.argv_backup = sys.argv; sys.argv = sys.argv[:1]
from rime.part3_reader.labeller import gold_rules as g
from rime.part3_reader.labeller.generate_mappings_v5 import _HINDI_ROMAN, _COMMON_EN, _RE_AMOUNT, _RE_DATE, _RE_TIME, _RE_EMAIL
sys.argv = sys.argv_backup

P = ",.;:!?\"'()"
ENG = set()
p = os.path.join(H, "lookup_tables", "english_words.txt")
if os.path.exists(p):
    ENG = {w.strip() for w in open(p, encoding="utf-8") if w.strip()}


def shape(core):
    if _RE_AMOUNT.match(core): return "Amount"
    if _RE_DATE.match(core): return "Date"
    if _RE_TIME.match(core): return "Time"
    if _RE_EMAIL.match(core): return "Email"
    d = re.sub(r"[\s,\-+()]", "", core)
    if d.isdigit():
        return "Num" if (int(d) < 1000 or re.fullmatch(r"\d{1,3}-\d{1,3}", core)) else "ID"
    if re.fullmatch(r"[A-Z]{2,6}\d{4,}", core): return "ID"
    return None


def check(tok, lab, lang):
    core = tok.strip(P); low = core.lower()
    if not core or low in g.AMBIG:
        return None
    s = shape(core)
    if s and lab != s and not (s == "Num" and lab in ("Num", "ID", "Time")):
        return "ENT", s
    if lang == "hi" and core.isalpha() and core.isascii():
        is_en = low in ENG or (low.endswith("s") and low[:-1] in ENG) or (low.endswith("es") and low[:-2] in ENG)
        if lab == "H" and is_en and low not in _HINDI_ROMAN and len(low) > 2:
            return "H>E", "E"
        if lab == "E" and low in _HINDI_ROMAN and low not in _COMMON_EN:
            return "E>H", "H"
    if lab == "Name" and core[:1].islower():
        return "NAME", None
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("--fix", default=None, help="write a corrected copy here")
    ap.add_argument("--only", default=None, help="ENT | H>E | E>H | NAME"); ap.add_argument("--show", type=int, default=15)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    cnt, words, ex, out = collections.Counter(), collections.defaultdict(collections.Counter), collections.defaultdict(list), []
    for r in rows:
        m = dict(r["mapping"]); lang = r.get("lang", "hi")
        for tok in r["text"].split():
            lab = m.get(tok, m.get(tok.strip(P)))
            res = check(tok, lab, lang) if lab else None
            if not res: continue
            kind, new = res
            cnt[kind] += 1; words[kind][f"{tok.strip(P)} {lab}->{new or '?'}"] += 1
            if len(ex[kind]) < a.show: ex[kind].append(f"{r['id']}: ...{tok}/{lab}... | {r['text'][:120]}")
            if new and a.fix and (a.only is None or a.only == kind):
                m[tok if tok in m else tok.strip(P)] = new
        out.append(dict(r, mapping=m))
    print(f"rows {len(rows)}  suspicious tokens {dict(cnt)}")
    for kind in ([a.only] if a.only else ["ENT", "H>E", "E>H", "NAME"]):
        if not cnt[kind]: continue
        print(f"\n== {kind}: {cnt[kind]}   most frequent: {words[kind].most_common(20)}")
        for e in ex[kind]: print("  ", e)
    if a.fix:
        with open(a.fix, "w", encoding="utf-8") as f:
            for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("\nwrote", a.fix, "(NAME issues are report-only; fix them by hand)")
