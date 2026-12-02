"""
label_esense.py  esense_raw.jsonl  esense_rows.jsonl  <Labeller dir (Labeller_v2)>
Labels all tokens of the English-sense sentences with an existing Labeller (self-labelling), then
  * forces the ambiguous word to E;
  * drops me/to/do rows whose NEXT token is predicted H (kills pseudo-English like "call me karke");
  * requires >= 2 Hindi tokens (the sentence must really be Hinglish);
  * drops rows where one token string would get two different labels (mapping clash).
Output rows are in the mappings format {id, lang, text, mapping}. Originally: 364 of 440 kept (me only 4).
"""
import collections, json, os, sys, torch
sys.dont_write_bytecode = True
from rime.part3_reader.labeller.labeller_model import load_labeller, encode_batch, strip_tok

src, out, mdl = sys.argv[1], sys.argv[2], sys.argv[3]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, tok, cfg = load_labeller(mdl, dev)
id2 = {i: l for l, i in cfg["label2id"].items()}
kept, drop = collections.Counter(), collections.Counter()
rows = []
for n, line in enumerate(open(src, encoding="utf-8")):
    r = json.loads(line); words = r["text"].split(); w = r["word"]
    idx = [i for i, t in enumerate(words) if strip_tok(t)]
    b, k = encode_batch(tok, [[strip_tok(words[i]) for i in idx]], cfg["char2id"])
    path, _ = model.decode({kk: v.to(dev) for kk, v in b.items()})
    labs = ["E"] * len(words)
    for pos, wi in enumerate(k[0]):
        labs[idx[wi]] = id2[path[0][pos]]
    hits = [i for i, t in enumerate(words) if strip_tok(t).lower() == w]
    if len(hits) != 1: drop["no single hit"] += 1; continue
    i = hits[0]; labs[i] = "E"
    if w in ("me", "to", "do") and i + 1 < len(words) and labs[i + 1] == "H" and words[i][-1:] not in ",.!?;:":
        drop["next token H"] += 1; continue
    if sum(l == "H" for l in labs) < 2: drop["<2 Hindi"] += 1; continue
    m = {}
    if any(m.setdefault(t, l) != l for t, l in zip(words, labs)): drop["clash"] += 1; continue
    rows.append({"id": f"hi_esense_{w}_{n:04d}", "lang": "hi", "text": r["text"], "mapping": m}); kept[w] += 1
with open(out, "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("kept", sum(kept.values()), dict(kept)); print("dropped", dict(drop))
