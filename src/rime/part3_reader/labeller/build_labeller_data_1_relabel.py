"""
build_labeller_data_1_relabel.py  (step 1 of the Labeller data build; programmatic, no model)
Relabels the first-pass labelled Hindi rows (rules + Qwen3 tags, generate_mappings_v5.py) with gold_rules.apply_ambig_rules:
  * me/to/do/tab/jab/mat/par flipped E->H where the context says Hindi (the label prior in mappings_v5 was the main
    error of the first Labeller: 'me' was E in 2827 rows, H in 0);
  * lag H->E flips are BLOCKED (gold_rules._LAG_H misses skta/sake/sakte/jaye);
  * 'email' removed from _ME_E for this build only ('email me bhej diya' = email-mein = H);
  * degenerate rows ('jab jab jab ...') dropped; anything equal to a dev_ambig sentence dropped;
  * extra ambiguous-word rows added (ambig_sentences / ambig_final / ambig_patch, Qwen3 or hand-written).
Output: train_fixed.jsonl
    python build_labeller_data_1_relabel.py
"""
import json, os, sys, collections
sys.dont_write_bytecode = True
from rime.part3_reader.labeller import work_dir
H = work_dir() + "/"
from rime.part3_reader.labeller import gold_rules as g
g._ME_E.discard('email')   # 'email me bhej diya' = email-mein (H); the list wrongly treats it as English 'email me'
rd = lambda p: [json.loads(l) for l in open(H + p, encoding="utf-8") if l.strip()] if os.path.exists(H + p) else []
v5 = rd("mappings_v5_hi.jsonl")
v5_text = {r["text"] for r in v5}
dev_text = {r["text"].lower() for r in rd("dev_ambig.jsonl")}
extra = [r for r in rd("ambig_sentences.jsonl") if r["text"] not in v5_text] + rd("ambig_final.jsonl") + rd("ambig_patch.jsonl")
print("v5", len(v5), "extra", len(extra))

def lab(m, raw):
    c = raw.strip(",.;:!?\"'")
    return m.get(raw, m.get(c))

change = collections.Counter(); conflicts = 0; out = []
def relabel(r):
    global conflicts
    toks = r["text"].split(); m = dict(r["mapping"])
    labs = [lab(m, t) for t in toks]
    if any(l is None for l in labs): return r, False
    new, _ = g.apply_ambig_rules(toks, labs)
    new = [o if (g._w(t)=='lag' and o=='H') else n for t,o,n in zip(toks,labs,new)]  # rule's lag list misses skta/sake/jaye
    upd = {}
    for t, o, n in zip(toks, labs, new):
        if o != n:
            k = t if t in m else t.strip(",.;:!?\"'")
            if upd.get(k, n) != n: return None, True   # same key, two different new labels
            upd[k] = n; change[(g._w(t), o, n)] += 1
    m.update(upd)
    return dict(r, mapping=m), False

res = []; dropped_junk = []; dropped_dev = 0
for src, rows in (("v5", v5), ("extra", extra)):
    for r in rows:
        if r["text"].lower() in dev_text: dropped_dev += 1; continue
        tk = r["text"].split()
        if len(set(t.lower() for t in tk)) < 0.5 * len(tk): dropped_junk.append(r["id"]); continue   # degenerate 'jab jab jab ...'
        nr, conf = relabel(r)
        if conf: conflicts += 1; continue
        res.append(nr)
print("kept", len(res), "| dropped dev", dropped_dev, "junk", len(dropped_junk), "conflicts", conflicts)
for (w, o, n), c in change.most_common(30):
    print(f"  {w:5s} {o}->{n}: {c}")
with open(H + "train_fixed.jsonl", "w", encoding="utf-8") as f:
    for r in res: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote", H + "train_fixed.jsonl")
