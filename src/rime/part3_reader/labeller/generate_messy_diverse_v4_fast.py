#!/usr/bin/env python3
"""
generate_messy_diverse_v4_fast.py   (RECREATED 2026-12-02 from the original's header; the body was lost)

Scenario-first generator for diverse Hinglish and Tanglish customer-service
messages using Ollama + Qwen3 (open weights; the Part 3 rule: all model-generated
training data must come from open models).

Features
--------
- Four balanced sectors: Banking, Healthcare, Travel, Government.
- 625 target records per sector by default (2,500 per language); --records N overrides.
- Scenario-first prompting: situation, agent intent and the required facts (name, ID,
  amount, date, time, count) are chosen BEFORE the model writes the customer-facing message,
  and the facts are given as exact strings the message must contain.
- Script policy:
    * Hinglish: Hindi in Roman script + English in Latin script.
    * Tanglish: Tamil in Tamil script + English in Latin script (English words may carry a
      Tamil suffix, e.g. process-ல).
- Exact and near-duplicate detection (hash-set exact check + SequenceMatcher).
- Resume support: existing records count toward their sector target.
- Hinglish: Qwen tags every word itself (word|H / word|E); the tags are stripped from "text" and kept in
  "qwen_tags" (one per whitespace token). generate_mappings_v5.py uses them as the first H/E labels.
- JSONL output: {id, lang, sector, category, scenario, text, qwen_tags (hi only)}

Run
---
python generate_messy_diverse_v4_fast.py --lang hi --all
python generate_messy_diverse_v4_fast.py --lang ta --all
python generate_messy_diverse_v4_fast.py --lang both --all --records 10000     # = the v5 size (10k per language)

Default outputs: data/messy_hi_v5.jsonl, data/messy_ta_v5.jsonl
Needs: ollama serve, ollama pull qwen3:14b. Record the model digest (ollama show qwen3:14b) in data_manifest.csv.
"""

import argparse, hashlib, json, os, random, re, sys, time, urllib.request
from collections import Counter
from difflib import SequenceMatcher

from rime.part3_reader.labeller import work_dir
HERE = work_dir()
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/chat"
MODEL = "qwen3:14b"
SECTORS = ["Banking", "Healthcare", "Travel", "Government"]
PER_SECTOR = 625

SITUATIONS = {
    "Banking": [
        "UPI transfer is debited but the recipient has not received it", "card blocked after suspicious transaction",
        "KYC documents need to be refreshed", "EMI auto-debit failed because of low balance",
        "fixed deposit or recurring deposit premature closure", "new payee added, transfer limit restricted for 24 hours",
        "loan application status update", "NEFT/IMPS refund being processed", "cheque book or debit card delivery",
        "wrong charge on the account statement", "net banking login locked after wrong attempts",
    ],
    "Healthcare": [
        "OPD appointment confirmed or rescheduled", "lab report delayed", "discharge summary not available",
        "insurance pre-authorisation pending", "medicine home delivery", "vaccination slot booking",
        "doctor consultation fee payment", "health card / UHID registration", "bill reimbursement claim",
    ],
    "Travel": [
        "flight delayed or rescheduled", "train ticket waitlisted, chart not prepared", "refund for a cancelled ticket",
        "extra baggage charge", "hotel booking confirmation", "cab booking issue", "passenger name correction",
        "lost baggage claim", "boarding gate or platform change",
    ],
    "Government": [
        "income / caste / domicile certificate application status", "passport appointment", "PAN-Aadhaar linking",
        "pension credit delayed", "electricity bill complaint", "ration card update", "driving licence renewal",
        "property tax payment", "scholarship application verification",
    ],
}
INTENTS = ["explain the status and the next step", "ask the customer to share or upload something",
           "apologise for a delay and give a new date", "confirm that the request is done",
           "warn about a charge or a deadline", "tell the customer what to check and when to call back"]
CATEGORIES = ["MIXED", "NAME", "ID", "AMOUNT", "DATE", "TIME"]

NAMES_HI = ["Rahul", "Priya", "Arjun", "Meera", "Karthik", "Divya", "Suresh", "Anita", "Vikram", "Lakshmi", "Ishita",
            "Mohan", "Ananya", "Gokul", "Swathi", "Naveen", "Pooja", "Harish", "Shreya", "Aditya", "Sneha", "Ramesh",
            "Gayathri", "Pranav", "Revathi", "Tanvi", "Deepak", "Manoj", "Keerthi", "Shalini", "Sanjay", "Janani"]
NAMES_TA = ["ராகுல்", "பிரியா", "அர்ஜுன்", "மீரா", "கார்த்திக்", "திவ்யா", "சுரேஷ்", "அனிதா", "விக்ரம்", "லட்சுமி",
            "இஷிதா", "மோகன்", "ஜனனி", "சஞ்சய்", "பூஜா", "ஐஸ்வர்யா", "கோகுல்", "பிரணவ்", "ரேவதி", "தீபக்"]
ID_PREFIX = {"Banking": ["TXN", "REF", "UPI", "NEFT", "IMPS", "AC", "CHQ"],
             "Healthcare": ["UHID", "OPD", "LAB", "MRN", "RX", "APT"],
             "Travel": ["PNR", "TKT", "FLT", "TRIP", "BKG"],
             "Government": ["APP", "CERT", "ACK", "TOKEN", "SRN", "DL"]}
CITIES = ["Chennai", "Pune", "Lucknow", "Madurai", "Coimbatore", "Bengaluru", "Jaipur", "Salem", "Durg", "Delhi"]


def indian(n: int) -> str:
    """1250000 -> '12,50,000' (Indian digit grouping)."""
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:]); head = head[:-2]
    return ",".join([head] + parts + [tail])


def facts(sector, rng, lang):
    d = lambda n: "".join(rng.choice("0123456789") for _ in range(n))
    amt = rng.choice([450, 500, 1250, 2499, 5800, 12000, 25500, 75000, 125000, 250000, 1250000])
    amount = "₹" + indian(amt)                                     # Indian grouping: ₹1,25,000
    if amt >= 100000 and rng.random() < 0.4:
        amount = f"₹{amt/100000:g} lakh"
    return {
        "name": rng.choice(NAMES_TA if lang == "ta" else NAMES_HI),
        "id": rng.choice(ID_PREFIX[sector]) + d(6),
        "amount": amount,
        "date": f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.choice([2026, 2027])}",
        "time": f"{rng.randint(1, 12)}:{rng.choice(['00', '15', '30', '45'])} {rng.choice(['AM', 'PM'])}",
        "count": rng.choice(["2", "3", "5", "7", "10", "24", "48", "2-3", "3-4", "5-7", "10-15"]),
        "city": rng.choice(CITIES),
    }


def build_prompt(lang, sector, situation, intent, f, category, rng):
    need = {"MIXED": ["name", "id", rng.choice(["amount", "date", "time"])],
            "NAME": ["name", "id"], "ID": ["name", "id"], "AMOUNT": ["name", "amount", "id"],
            "DATE": ["name", "date", "id"], "TIME": ["name", "time", rng.choice(["date", "id"])]}[category]
    if rng.random() < 0.35:
        need.append("count")
    fact_lines = "\n".join(f"  - {k}: {f[k]}" for k in need)
    if lang == "hi":
        script = ("Write in Hinglish: Hindi words in Roman (English) letters, mixed naturally with English words "
                  "(account, payment, update, check ...). Never use Devanagari.\n"
                  "Tag EVERY word with its language right after the word: word|H for a Hindi word, word|E for an "
                  "English word (names, IDs, amounts, dates and times also get |E). Punctuation goes after the tag, "
                  "e.g. hai|H, or karo|H.\nExample: Rahul|E ji|H, aapka|H refund|E TXN482913|E process|E ho|H gaya|H hai|H.")
    else:
        script = ("Write in Tanglish: Tamil words in Tamil script, mixed naturally with English words written in "
                  "Latin letters (account, payment, check ...). An English word may take a Tamil suffix like "
                  "process-ல or app-ல. Never write English words in Tamil script.")
    system = "You write short, realistic customer-service replies sent by an Indian support agent."
    user = f"""Sector: {sector}
Situation: {situation}
Agent intent: {intent}
{script}
The message MUST contain these exact strings, written exactly as given:
{fact_lines}
Use the facts naturally inside the sentences (never as a list like "name: ..., amount: ...").
Length: 18 to 40 words, one or two sentences. Address the customer by name{' with ji' if lang == 'hi' else ''}.
Output ONLY the {'tagged ' if lang == 'hi' else ''}message on one line. No quotes, no explanation."""
    return system, user, need


_TAG = re.compile(r"^(.*?)\|([EH])([^|]*)$")


def untag(line):
    """'aapka|H refund|E hai|H,' -> ('aapka refund hai,', ['H', 'E', 'H']) ; None if any word is untagged / malformed."""
    words, tags = [], []
    for raw in line.split():
        m = _TAG.match(raw)
        if not m or not (m.group(1) + m.group(3)).strip() or "|" in m.group(1):
            return None
        words.append(m.group(1) + m.group(3)); tags.append(m.group(2))
    return " ".join(words), tags


def call_model(model, system_prompt, user_prompt, temperature=0.78, num_predict=110, seed=None):
    body = {"model": model, "stream": False, "think": False,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            "options": {"temperature": temperature, "num_predict": num_predict, "top_p": 0.95}}
    if seed is not None:
        body["options"]["seed"] = seed
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        txt = json.loads(r.read())["message"]["content"]
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip().strip('"').strip()
    return txt


_DEVA, _TAM = re.compile(r"[ऀ-ॿ]"), re.compile(r"[஀-௿]")


def valid(text, lang, f, need):
    if not text or "\n\n" in text or len(text) > 400:
        return False, "empty/too long"
    n = len(text.split())
    if not 12 <= n <= 48:
        return False, f"{n} words"
    for k in need:
        if f[k] not in text:
            return False, f"missing {k}"
    if lang == "hi":
        if _DEVA.search(text) or _TAM.search(text):
            return False, "non-Latin script"
    else:
        if not _TAM.search(text):
            return False, "no Tamil script"
        if not re.search(r"[A-Za-z]{3,}", text.replace(f["id"], "")):
            return False, "no English words"
        if _DEVA.search(text):
            return False, "Devanagari"
    return True, ""


def norm(t):
    return re.sub(r"\W+", " ", t.lower()).strip()


def run(lang, sectors, per_sector, out, model, seed_base, near_dup=0.92):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    rows = [json.loads(l) for l in open(out, encoding="utf-8")] if os.path.exists(out) else []
    have = Counter(r.get("sector") for r in rows)
    seen = {hashlib.md5(norm(r["text"]).encode()).hexdigest() for r in rows}
    recent = [norm(r["text"]) for r in rows[-300:]]
    rng = random.Random(seed_base)
    with open(out, "a", encoding="utf-8") as fo:
        for sector in sectors:
            k = have[sector]
            while k < per_sector:
                situation = rng.choice(SITUATIONS[sector]); intent = rng.choice(INTENTS)
                category = rng.choice(CATEGORIES); f = facts(sector, rng, lang)
                system, user, need = build_prompt(lang, sector, situation, intent, f, category, rng)
                ok, why = False, "error"
                for retry_no in range(4):
                    temp = random.uniform(0.70, 0.82) if retry_no == 0 else max(0.55, 0.72 - 0.08 * retry_no)
                    try:
                        text = call_model(model, system, user, temperature=temp, seed=rng.randint(0, 10**9),
                                          num_predict=260 if lang == "hi" else 110)
                    except Exception as e:
                        print("ollama error:", e, file=sys.stderr); time.sleep(3); continue
                    tags = None
                    if lang == "hi":
                        lines = [l for l in text.split("\n") if "|" in l]
                        u = untag(lines[-1].strip()) if lines else None
                        if u is None:
                            why = "bad tags"; continue
                        text, tags = u
                    else:
                        text = " ".join(text.split("\n")[:2]).strip()
                    good, why = valid(text, lang, f, need)
                    if not good:
                        continue
                    h = hashlib.md5(norm(text).encode()).hexdigest()
                    if h in seen or any(SequenceMatcher(None, norm(text), r).ratio() > near_dup for r in recent[-150:]):
                        continue
                    seen.add(h); recent.append(norm(text))
                    rec = {"id": f"{lang}_{sector.lower()}_{k:06d}", "lang": lang, "sector": sector, "category": category,
                           "scenario": {"situation": situation, "agent_intent": intent}, "text": text}
                    if tags:
                        rec["qwen_tags"] = tags
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush()
                    k += 1; ok = True
                    print(f"[{lang} {sector} {k}/{per_sector}] {text[:110]}", flush=True)
                    break
                if not ok:
                    print(f"[{lang} {sector}] rejected scenario ({why})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["hi", "ta", "both"], default="hi")
    ap.add_argument("--all", action="store_true", help="all four sectors")
    ap.add_argument("--sector", choices=SECTORS)
    ap.add_argument("--records", type=int, default=None, help="total records (split evenly over the chosen sectors)")
    ap.add_argument("--model", type=str, default=MODEL)
    ap.add_argument("--seed", type=int, default=None, help="Optional random seed for reproducible scenario sampling.")
    ap.add_argument("--out-hi", default=os.path.join(HERE, "data", "messy_hi_v5.jsonl"))
    ap.add_argument("--out-ta", default=os.path.join(HERE, "data", "messy_ta_v5.jsonl"))
    a = ap.parse_args()
    if a.seed is not None:
        random.seed(a.seed)
    secs = SECTORS if (a.all or not a.sector) else [a.sector]
    per = (a.records // len(secs)) if a.records else PER_SECTOR
    for lg in (["hi", "ta"] if a.lang == "both" else [a.lang]):
        run(lg, secs, per, a.out_hi if lg == "hi" else a.out_ta, a.model, (a.seed or 0) + (0 if lg == "hi" else 1))
