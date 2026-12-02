"""
generate_mappings_v5.py   (NO model is loaded here)
-----------------------
Token-level mappings for the generated messy sentences = the first training labels for the MuRIL Labeller.

  label source, in order:
    1. format rules (regex): Amount, Time, Date, Email, Num (<1000) / ID (>=1000 digits), ID patterns, E list,
       Abbrev list, Tamil script -> T, Devanagari -> H, honorifics, romanised-Hindi word list -> H, Name;
    2. for the remaining Latin words of a Hinglish sentence: Qwen3's own word tag (word|H / word|E, written by
       generate_messy_diverse_v4_fast.py into the row's "qwen_tags");
    3. fallback: Latin -> E (Tamil sentences), H (Hinglish lowercase word without a tag).
  After this, gold_rules relabelling (build_labeller_data_1_relabel.py) and, later, the Labeller itself.

Digit-only tokens: Num - value < 1000 (3, 10, 48, 500); ID - value >= 1000 (OTPs, reference numbers).

Output (2 files):
  mappings_v5_hi.jsonl  — Hindi rows
  mappings_v5_ta.jsonl  — Tamil rows

Usage:
  python generate_mappings_v5.py
  python generate_mappings_v5.py --seed 99 --n 5000
"""

import re, json, random, argparse, os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
from rime.part3_reader.labeller import work_dir
HERE         = work_dir()
MESSY_HI     = os.path.join(HERE, "data", "messy_hi_v5.jsonl")
MESSY_TA     = os.path.join(HERE, "data", "messy_ta_v5.jsonl")
OUT_DIR      = HERE
SAMPLE_SIZE  = 10000   # per language

# ── Regex / constants ──────────────────────────────────────────────────────────
_RE_AMOUNT = re.compile(
    r'^[₹$€£¥][\d,]+(\.\d+)?([a-zA-Z]+)?$'
    r'|^[\d,]+(\.\d+)?\s*[₹$€£¥]$'
    r'|^[\d.]+\s*(lakh|crore|k|L|Cr)$', re.IGNORECASE)
_RE_DATE = re.compile(
    r'^\d{1,2}/\d{1,2}/\d{4}$'
    r'|\d{4}-\d{2}-\d{2}'
    r'|\d{1,2}-\d{1,2}-\d{4}')
_RE_TIME = re.compile(r'^\d{1,2}:\d{2}(:\d{2})?(\s*(AM|PM))?$', re.IGNORECASE)

_RE_ID = re.compile(
    r'^[A-Z]{1,4}-\d[\d-]+$'
    r'|^[A-Z]{2,6}\d{4,}$'
    r'|^[A-Z0-9]{2,}-[A-Z0-9-]{3,}$')
_RE_EMAIL  = re.compile(r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$')
_RE_TAMIL  = re.compile(r'[஀-௿]')
_RE_DEVA   = re.compile(r'[ऀ-ॿ]')
_RE_LATIN  = re.compile(r'^[a-zA-Z]')

# v4: strip Tamil suffix with OR without hyphen, but only when token starts with ASCII
_RE_TAMIL_SUFFIX_HYPHEN   = re.compile(r'-[^\x00-\x7F].*$')       # requires hyphen
_RE_TAMIL_SUFFIX_OPTIONAL = re.compile(r'-?[^\x00-\x7F].*$')      # hyphen optional

# ── Abbreviation whitelist ─────────────────────────────────────────────────────
_ABBREVS = {
    # Banking / finance
    "upi","neft","rtgs","imps","ecs","emi","atm","kyc","otp","aml","gst","tds",
    # Messaging / general shorthand
    "msg","msgs","sms","ref","approx","pls","plz","fyi","asap","eta","eod",
    # Org / document codes
    "dept","govt","grp","org","hq","ceo","cfo","cto","md","vp","poc",
    # Technical
    "api","url","sql","db","ui","ux","qa","erp","crm","ai","ml","dl","nlp","it",
    "pdf","csv","json","xml","app",
    # Time (lowercase forms — uppercase AM/PM matched by _RE_TIME first)
    "am","pm","hr","min","km","kg","ltc",
    # Document / transaction
    "id","cert","txn","inv","rec","ack","dob","doj","fy","tat","sla","rca",
    # Approval statuses
    "auth","verif",
}

# ── Hindi Romanized word list ──────────────────────────────────────────────────
_HINDI_ROMAN = {
    "aap","aapka","aapke","aapko","aapki","aapne","apna","apni","apne","apko",
    "hai","hain","tha","thi","the","ho","hoga","hogi","hoge","hua","hui","hue",
    "ka","ki","ke","ko","se","par","mein","me","ne","tak","toh","ya","aur",
    "nahi","na","mat","koi","kuch","ab","abhi","phir","sirf","bhi","hi",
    "jo","jab","jaise","jahan","kaise","kab","kahan","kyun","kyonki","kyoki",
    "gaya","gayi","gaye","raha","rahi","rahe","liya","liye","diya","diye",
    "karo","kar","karna","karke","karein","kare","karta","karti",
    "dijiye","dena","denge","de","dete","deti",
    "milega","milegi","milenge","mile","mila","milta","milti",
    "chahiye","chahte","chahti",
    "ji","bhai","saab","beta","madam",
    "wala","wali","wale","waha","yaha","yahi","wahi",
    "taki","taaki","isliye","lekin","par","magar","kintu",
    "bahut","thoda","zyada","kam","sahi","galat","zaruri",
    "baad","pehle","pahle","phele","abhi","jaldi","der",
    "hum","ham","main","mujhe","mujhko","humko","humse","humne",
    "aaye","aao","aajao","aajaye","jaiye","jaao","jaye","jayega",
    "lo","le","leke","lekar","lena","lelo","lijiye",
    "bata","bataiye","batao","batayein",
    "nahi","nhi","ni","na",
    "agar","toh","phir","matlab",
    "din","ghante","minute","hr",
    "rupaye","rupees","paise","paisa","lakh","crore",
    "naam",
    "aajkal","kal","parso","aaj","abhi",
    "usme","usse","usne","inhe","unhe","unka","unki","unke","isme","iski","iske","iska",
    "ga","gi","ge","gaya","gayi","gaye",
    "lag","laga","lagi","lage","lagta","lagti","lagega","lagegi","lagenge",
    "bad","baad",
    "do","dono",
    "pr","par",
    "krna","krte","krke","kro","kr",
    "sath","saath","liye","ke","ki","ka",
    "dhyan","zaroor","zaruri",
    "ruko","ruke","rukiye",
    "koi","kuch","sab","sabhi","har","puri","poori",
    "naya","purana","sahi","galat","thik","theek",
}

_HONORIFICS = {"sir","ma'am","madam","mr","mrs","ms","dr","prof","akka","anna"}

_COMMON_EN = {
    "the","a","an","is","are","was","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might",
    "shall","can","need","dare","ought","used","it","its","this","that",
    "these","those","i","we","you","he","she","they","me","him","her","us",
    "them","my","your","his","our","their","mine","yours","ours","theirs",
    "and","or","but","nor","so","yet","for","at","by","in","of","on","to",
    "up","as","if","no","not","any","all","both","each","few","more","most",
    "other","some","such","than","too","very","just","only","also","now",
    "then","here","there","when","where","why","how","what","which","who",
    "whom","whose","after","before","while","since","until","unless","although",
    "though","because","however","therefore","thus","hence","about","above",
    "across","against","along","among","around","behind","below","beneath",
    "beside","between","beyond","during","except","inside","into","like",
    "near","off","outside","over","past","through","throughout","under",
    "until","upon","within","without","per","via",
    "account","balance","card","transaction","bank","loan","payment","fee",
    "portal","invoice","patient","category","update","online","status","branch",
    "hospital","consultation","reference","renewal","process","track",
    "final","document","documents","certificate","hotel","reception",
    "verification","counter","display","chart","board","ticket","flight",
    "booking","station","airport","driver","staff","team","service",
    "request","query","claim","proof","form","report","slot","app",
    "bus","train","cab","auto","metro","ferry",
    "ref","via","per","re",
    "next","duplicate","spelling","docs","shopkeeper","way",
    "ride","stage","care","charge","desk","payee","days",
    "check","track","submit","upload","download","confirm","verify",
    "wait","ready","important","number","date","time","hours",
    "system","website","step","banking","lab","call",
    # note: "pls" moved to _ABBREVS in v4
    "please","pan","aadhaar","aadhar",
}

def _classify_token(token: str, qwen_tag, lang: str) -> str:
    t = token.strip('.,!?;:\'"')

    # Tamil suffix stripping — handle with or without hyphen
    # Only strip if token starts with an ASCII character (date, Latin word, etc.)
    if lang == "ta":
        if t and ord(t[0]) < 128:
            base = _RE_TAMIL_SUFFIX_OPTIONAL.sub('', t)
        else:
            base = _RE_TAMIL_SUFFIX_HYPHEN.sub('', t)
        if base and base != t:
            t = base

    # Strip phone/format chars before digit check
    digits_stripped = re.sub(r'[\s,\-+()\.]', '', t)

    # Amount / Time / Date / Email checked BEFORE digit rule
    if _RE_AMOUNT.match(t):   return "Amount"
    if _RE_TIME.match(t):     return "Time"
    if _RE_DATE.match(t):     return "Date"
    if _RE_EMAIL.match(t):    return "Email"

    # v5: digit-only tokens → Num (count) or ID (reference/OTP)
    # Threshold: < 1000 → Num, >= 1000 → ID
    # Rationale: standalone counts in banking messages are always < 1000;
    # OTPs and reference numbers are always 4+ digits (>= 1000).
    if digits_stripped.isdigit() and len(digits_stripped) >= 1:
        if int(digits_stripped) < 1000:
            return "Num"
        return "ID"

    if _RE_ID.match(t):                              return "ID"
    if _RE_LATIN.match(t) and t.lower() in _COMMON_EN: return "E"

    if t.lower() in _ABBREVS:                        return "Abbrev"

    if _RE_TAMIL.search(t):                          return "T"
    if _RE_DEVA.search(t):                           return "H"
    if t.lower() in _HONORIFICS:                     return "E"

    if lang == "hi" and t.lower() in _HINDI_ROMAN:  return "H"

    if _RE_LATIN.match(t):
        if t[0].isupper() and t.lower() not in _COMMON_EN and not t.isupper():
            return "Name"

    if lang == "hi" and _RE_LATIN.match(t) and qwen_tag in ("H", "E"):
        return qwen_tag                                  # Qwen3's own tag for the word

    if lang == "hi" and _RE_LATIN.match(t) and t[0].islower():
        return "H"

    if _RE_LATIN.match(t):                           return "E"
    return "T" if lang == "ta" else "H"


def generate_mapping(sentence: str, lang: str, qwen_tags=None) -> dict:
    toks = sentence.split()
    tags = qwen_tags if qwen_tags and len(qwen_tags) == len(toks) else [None] * len(toks)
    return {tok: _classify_token(tok, tag, lang) for tok, tag in zip(toks, tags)}


# ── I/O helpers ────────────────────────────────────────────────────────────────
def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ── Main processing ────────────────────────────────────────────────────────────
def process_language(src_path: str, lang: str, n: int,
                     out_path: str, rng: random.Random) -> None:
    print(f"\n── {lang.upper()} ──────────────────────────────────────────────────")
    all_rows = load_jsonl(src_path)
    print(f"  Loaded {len(all_rows):,} sentences from {Path(src_path).name}")

    sample = rng.sample(all_rows, min(n, len(all_rows)))
    total  = len(sample)
    print(f"  Sampling {total} sentences → {out_path}", flush=True)

    results = []
    for i, row in enumerate(sample, 1):
        text = (row.get("text") or row.get("messy") or
                row.get("sentence") or list(row.values())[0])
        mapping = generate_mapping(text, lang, row.get("qwen_tags"))
        results.append({
            "id":      row.get("id", f"{lang}_{i:05d}"),
            "lang":    lang,
            "text":    text,
            "mapping": mapping,
        })
        if i % 500 == 0:
            print(f"    {i:,}/{total:,} processed …", flush=True)

    write_jsonl(out_path, results)
    print(f"  {lang.upper()} done. {total} rows → {Path(out_path).name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",    type=int, default=42,          help="Random seed")
    parser.add_argument("--n",       type=int, default=SAMPLE_SIZE,  help="Samples per language")
    parser.add_argument("--hi",      default=MESSY_HI,               help="Hindi JSONL path")
    parser.add_argument("--ta",      default=MESSY_TA,               help="Tamil JSONL path")
    parser.add_argument("--out-dir", default=OUT_DIR,                help="Output directory")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    process_language(args.hi, "hi", args.n,
                     f"{args.out_dir}/mappings_v5_hi.jsonl", rng)
    process_language(args.ta, "ta", args.n,
                     f"{args.out_dir}/mappings_v5_ta.jsonl", rng)

    print(f"\nDone.\n  {args.out_dir}/mappings_v5_hi.jsonl\n  {args.out_dir}/mappings_v5_ta.jsonl")
