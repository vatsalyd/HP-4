"""Evaluate saved Labeller on dev jsonl.
   python eval_labeller.py --model Labeller_v4 --data dev_ambig.jsonl
dev jsonl rows: {"id": "hi_ambig_<word>_NNN", "text": "...", "mapping": {token: label}}"""
import argparse, json, os, torch
from rime.part3_reader.labeller.labeller_model import *
from rime.part3_reader.labeller import work_dir

HERE = work_dir()
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(HERE, "Labeller_v4"))
ap.add_argument("--data", default=os.path.join(HERE, "dev_ambig.jsonl"))
ap.add_argument("--top", type=int, default=3)
a = ap.parse_args()
AMBIG = {"mat", "me", "do", "par", "lag", "tab", "jab", "din", "ban"}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, tok, cfg = load_labeller(a.model, dev)
id2label = {i: l for l, i in cfg["label2id"].items()}
print(f"Labels ({len(id2label)}): {list(id2label.values())}\n")
stats = {}  # ambiguous word -> [correct, total]; "ALL" overall
tot = [0, 0]

for rec in map(json.loads, (l for l in open(a.data, encoding="utf-8") if l.strip())):
    words, gold = prepare(rec)
    b, kept = encode_batch(tok, [words], cfg["char2id"])
    b = {k: v.to(dev) for k, v in b.items()}
    path, em = model.decode(b)
    with torch.enable_grad():  # CRF marginals = d logZ / d emissions
        e = em.detach().clone().requires_grad_(True)
        model.crf._compute_normalizer(e, b["word_mask"]).sum().backward()
        marg = e.grad[0]
    res = {}
    for pos, w in enumerate(kept[0]):
        k = min(a.top, len(id2label))
        v, ix = torch.topk(marg[pos], k)
        res[w] = (id2label[path[0][pos]], [(id2label[i.item()], p.item()) for i, p in zip(ix, v)])
    amb = next((w for w in AMBIG if f"_ambig_{w}_" in rec["id"]), None)
    print("=" * 80); print(f"ID   : {rec['id']}"); print(f"TEXT : {rec['text']}\n")
    TW, LW, PW, MW = 18, 7, 7, 6
    hdr = "  ".join(f"#{i+1} label (conf%)" for i in range(a.top))
    print(f"  {'TOKEN':<{TW}} {'GOLD':<{LW}} {'PRED':<{PW}} {'MATCH':<{MW}}  {hdr}")
    print(f"  {'-'*TW} {'-'*LW} {'-'*PW} {'-'*MW}  {'-'*40}")
    for i, w in enumerate(words):
        pred, top = res.get(i, ("E", [("E", 0.0)]))
        g = gold[i] or "?"
        ok = pred == g
        flag = " ◄ AMBIG" if w.lower() == amb else ""
        cols = "  ".join(f"{l:<6} {p*100:5.1f}%" for l, p in top)
        print(f"  {w:<{TW}} {g:<{LW}} {pred:<{PW}} {'✓' if ok else '✗':<{MW}}  {cols}{flag}")
        if g != "?":
            tot[0] += ok; tot[1] += 1
            if flag:
                s = stats.setdefault(amb, [0, 0]); s[0] += ok; s[1] += 1
    print()
print("=" * 80)
print(f"OVERALL token acc: {tot[0]}/{tot[1]} = {100*tot[0]/max(tot[1],1):.2f}%")
for w, (c, n) in sorted(stats.items()):
    print(f"  ambiguous '{w}': {c}/{n} = {100*c/n:.1f}%")
