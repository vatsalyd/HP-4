"""
build_labeller_data_2_short.py  (step 2; programmatic)
Adds ~2 short 4-8 token crops per row of train_fixed.jsonl (mixed E/H crops favoured, the dev_ambig style).
Crops containing an ambiguous word are skipped (cut context -> unreliable label).
Output: mappings_v6_hi.jsonl (= train_fixed rows + crops; ~24.1k rows originally)
    python build_labeller_data_2_short.py [train_fixed.jsonl] [mappings_v6_hi.jsonl]
"""
import json, os, random, sys
sys.dont_write_bytecode = True
from rime.part3_reader.labeller import work_dir
H = work_dir()
from rime.part3_reader.labeller import gold_rules as g
random.seed(7)
P = ",.;:!?\"'"
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "train_fixed.jsonl")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(H, "mappings_v6_hi.jsonl")
rows = [json.loads(l) for l in open(SRC, encoding="utf-8") if l.strip()]
out, n = list(rows), 0
for r in rows:
    toks = r["text"].split(); m = r["mapping"]
    if len(toks) < 8: continue
    for _ in range(2):                       # two crops per row
        L = random.randint(4, 8); s = random.randint(0, len(toks) - L)
        w = toks[s:s + L]
        if any(g._w(t) in g.AMBIG for t in w): continue          # context cut -> ambiguous label unreliable
        labs = [m.get(t, m.get(t.strip(P))) for t in w]
        if None in labs: continue
        hasE = sum(l == "E" for l in labs); hasH = sum(l == "H" for l in labs)
        if not (hasH and hasE) and random.random() < 0.7: continue  # favour mixed E/H crops (dev style)
        w = list(w)
        if not w[0][:1].isupper() and random.random() < 0.5: w[0] = w[0].capitalize()
        w[-1] = w[-1].rstrip(P) + "."
        mm = {}
        for t, l in zip(w, labs): mm[t] = l
        out.append({"id": r["id"] + f"_crop{n}", "lang": "hi", "text": " ".join(w), "mapping": mm}); n += 1
print("crops", n, "total", len(out))
with open(OUT, "w", encoding="utf-8") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote", OUT)
