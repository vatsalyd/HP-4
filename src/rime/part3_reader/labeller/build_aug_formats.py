"""
build_aug_formats.py  (programmatic augmentation - labels are exact by construction, no model involved)
Reads mappings_v6_hi.jsonl and rewrites tokens in a fraction of rows into formats the labeller never saw:
  Amount  ₹450 -> Rs.450                    (label Amount; the '$' form is HELD OUT for testing)
  Date    15/03/2026 -> 15-03-2026 / 15.03.2026   (label Date; ISO 2026-03-15 is HELD OUT)
  Abbrev  OTP -> PAN/GST/OPD/IFSC/...      (label Abbrev)
  Num     5 -> 2.5 (decimal), 3rd (ordinal), 500mg (glued)  (label Num)
  units   inserted after a number: '5 cm'  (label Abbrev per user's rule: units are Abbrev/ID, never E; GB/MB HELD OUT)
  Email   inserted token name12@mail.in    (new label Email; ~2.5k rows)
Output: mappings_v7_fmt.jsonl
    python build_aug_formats.py mappings_v6_hi.jsonl mappings_v7_fmt.jsonl
"""
import json, random, re, sys
random.seed(11)
SRC = sys.argv[1]; OUT = sys.argv[2]
ABBR2 = ["PAN", "GST", "OPD", "IFSC", "PIN", "SIM", "ATM", "CIBIL", "UTR", "CVV", "TDS", "NOC", "RTO", "IPD", "ICU", "ECG", "MRI", "UID", "DOB", "FIR"]
UNITS = ["cm", "mm", "kg", "mg", "km", "ml", "gm", "kb"]
GLUE = ["mg", "cm", "kg", "ml", "km", "mm"]
USER = ["rahul", "priya", "arjun", "meera", "karthik", "divya", "suresh", "anita", "vikram", "lakshmi", "support", "care", "info"]
DOM = ["mail.in", "gmail.com", "bank.in", "example.org", "care.co.in", "yahoo.in"]
EMAIL_P = 0.105          # share of rows that get an email token (~2.5k of 24.1k)
P = ",.;:!?\"'()"
rows = [json.loads(l) for l in open(SRC, encoding="utf-8") if l.strip()]
cnt = {k: 0 for k in ["amount", "date", "abbrev", "decimal", "ordinal", "glued", "unit", "email"]}
out = []
for r in rows:
    toks = r["text"].split(); m = dict(r["mapping"]); new = []
    def lab(t): return m.get(t, m.get(t.strip(P)))
    def sp(t):  # split edge punctuation
        c = t.strip(P); i = t.find(c) if c else 0
        return t[:i], c, t[i + len(c):]
    for t in toks:
        l = lab(t); pre, c, post = sp(t)
        nt, extra = t, None
        if l == "Amount" and c.startswith("₹") and random.random() < 0.35:
            nt = pre + "Rs." + c[1:] + post; cnt["amount"] += 1
        elif l == "Date" and re.fullmatch(r"\d\d/\d\d/\d{4}", c) and random.random() < 0.35:
            sep = random.choice(["-", "."]); nt = pre + c.replace("/", sep) + post; cnt["date"] += 1
        elif l == "Abbrev" and c.isupper() and c.isalpha() and c not in ("AM", "PM") and random.random() < 0.3:
            nt = pre + random.choice(ABBR2) + post; cnt["abbrev"] += 1
        elif l == "Num" and re.fullmatch(r"\d{1,3}", c):
            x = random.random()
            if x < 0.15: nt = pre + f"{random.randint(0, 99)}.{random.choice([5, 25, 75, 2, 8])}" + post; cnt["decimal"] += 1
            elif x < 0.20: nt = pre + c + {"1": "st", "2": "nd", "3": "rd"}.get(c[-1], "th") + post; cnt["ordinal"] += 1
            elif x < 0.28: nt = pre + c + random.choice(GLUE) + post; cnt["glued"] += 1
            elif x < 0.38: extra = random.choice(UNITS); cnt["unit"] += 1
        if extra:                                     # '5 cm,' : the number keeps no punctuation, the unit takes it
            new.append((pre + c, l)); new.append((extra + post, "Abbrev"))
        else:
            new.append((nt, l))
    if random.random() < EMAIL_P and len(new) > 3:
        e = random.choice(USER) + random.choice(["", str(random.randint(1, 99)), "." + random.choice("kmsrp")]) + "@" + random.choice(DOM)
        pos = random.randint(1, len(new) - 1)
        new.insert(pos, (e, "Email")); cnt["email"] += 1
    mm = {}
    clash = False
    for t, l in new:
        if l is None: clash = True; break
        if t in mm and mm[t] != l: clash = True; break
        mm[t] = l
    if clash:                                          # keep the original row unchanged
        out.append(r); continue
    out.append(dict(r, text=" ".join(t for t, _ in new), mapping=mm))
print(cnt, "rows", len(out))
with open(OUT, "w", encoding="utf-8") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote", OUT)
