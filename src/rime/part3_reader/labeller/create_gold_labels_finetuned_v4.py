"""
create_gold_labels_finetuned_v4.py
==================================
v3 with its token classifier REPLACED by our MuRIL + char-CNN + CRF Labeller (Labeller_v4, trained on
mappings_v9_hi_ta.jsonl = mappings_v8_hi.jsonl + mappings_v5_ta.jsonl; 11 labels incl. T and Email).
Everything downstream of the labels (typo map, abbreviation / number / date / time conversion, ambiguous-word
rules, post-processing) is unchanged from v3.

  * Hindi AND Tamil (Labeller_v4 knows the T label).
  * Labeller strips , . ; : ! ? " ' from word edges (as in training); a token that is only punctuation gets 'E'.
  * New label 'Email': read character by character (letters as English letter names, digits as number words,
    '@' as at-the-rate, '.' as dot). Emails / UPI IDs reach the labeller as ONE token (_normalize_keep_emails).
  * '2–3 days' (en dash / em dash / minus between digits) is a range, not 23.
  * Tamil '5-ம் தேதி' is the ordinal ஐந்தாம், not ஐந்தும்.
  * Labeller path: --labeller (default ./Labeller_v4)

IndicXlit (Hindi words, label H): loaded AUTOMATICALLY when both exist, exactly as in v3:
    indicxlit_ct2_finetune/finetuned_ct2_v2/   fine-tuned IndicXlit exported to CTranslate2 (or --xlit-ct2 DIR)
    reranker/                                  hi_xlit.py, unigram_rerank.py, bigram_rerank.py, xlit_variants.py,
                                               __init__.py, hi_bigram_mix30.pkl (+ hi_unigram.pkl fallback)
  CT2 beam 10 -> unigram rerank -> variant fallback -> bigram context stage (gold_rules OVERRIDES / DEFAULTS / NEXT_ONLY).
  If they are missing (or --no-xlit), H words stay in Roman script.

v3 notes follow.
-----------------------------------
v2 + everything we validated with the probes:
  * tiny override table (gold_rules.OVERRIDES: darr, nhi, pr, kr, toh)  [used by the IndicXlit stage]
  * ambiguous E-vs-H words (me/to/do/hi/par/mat/tab/jab/din/lag/ban): context rules, Hinglish sentences only
  * labels kept as a LIST (v2 used a dict keyed by token, so repeated tokens collided)
  * typo map (pls/plz, glti, tiket), "3%" -> percent word, "5 min" -> minute word,
    ALL-CAPS abbreviations forced to Abbrev, Abbrev guard for non-caps tokens
  * per-sentence "notes" (label-rule changes) written to the output for review

Reads from:  data/messy_hi_v5.jsonl + data/messy_ta_v5.jsonl   (rows with a "text" field)
Outputs:     pairs_finetuned_v4_hi.jsonl + pairs_finetuned_v4_ta.jsonl

Usage (run from the project folder):
  python create_gold_labels_finetuned_v4.py --n 50 --seed 42 --out-dir gold_v4
  python create_gold_labels_finetuned_v4.py --no-rules                       # labeller labels only
  python create_gold_labels_finetuned_v4.py --text "Aapka OTP 482913 hai, share mat karo." --lang hi
"""

import re, json, random, argparse, sys, os
from pathlib import Path

import torch

# ── Make sure utils / gold_rules / labeller_model are importable ──────────────
from rime.part3_reader.labeller import work_dir
HP4_DIR = Path(work_dir())           # run folder: Labeller_v4/, data/, lookup_tables/, reranker/
sys.path.insert(0, str(HP4_DIR))       # so that the optional reranker/ package next to the data is importable

from rime.part3_reader.labeller.utils import (
    expand_amount_hi, expand_amount_ta,
    expand_date_hi,   expand_date_ta,
    expand_time_hi,   expand_time_ta,
    expand_id,
    normalize_text,
    expand_num_hi, expand_num_ta,
    is_amount_lookahead,
    tamil_currency_word,
    hindi_currency_word,
    attach_ta_suffix, split_ta_suffix,
)
from rime.part3_reader.labeller import gold_rules as GR
from rime.part3_reader.labeller.labeller_model import load_labeller, encode_batch, strip_tok
from rime.part3_reader.labeller.utils import _ta_int_to_words

# ── Paths ──────────────────────────────────────────────────────────────────────
LABELLER_PATH = str(HP4_DIR / "Labeller_v4")
FINETUNED_CT2 = str(HP4_DIR / "indicxlit_ct2_finetune" / "ct2_ft_v1")   # relative to the run folder
# reranker/: the run folder's copy if present, else the one shipped in this package (tables *.pkl sit next to it)
_RERANK_HOME = HP4_DIR if (HP4_DIR / "reranker" / "hi_xlit.py").exists() else Path(__file__).resolve().parent
sys.path.insert(0, str(_RERANK_HOME))
MESSY_HI      = str(HP4_DIR / "data" / "messy_hi_v5.jsonl")
MESSY_TA      = str(HP4_DIR / "data" / "messy_ta_v5.jsonl")
OUT_DIR       = str(HP4_DIR)
SAMPLE_N      = 50

# ── Abbreviation expansion tables ──────────────────────────────────────────────
_ABBREV_HI = {
    "SMS":"एस एम एस",  "ATM":"ए टी एम",    "CM":"सी एम",      "PM":"पी एम",         "AM":"ए एम",           # spoken as letters whatever the sense
    "KYC":"के वाई सी",
    "PIN":"पी आई एन",  "ID":"आई डी",         "UPI":"यू पी आई",
    "NEFT":"एन ई एफ टी","IMPS":"आई एम पी एस","RTGS":"आर टी जी एस",
    "PNR":"पी एन आर",  "EMI":"ई एम आई",      "RD":"आर डी",
    "FD":"एफ डी",      "OTP":"ओ टी पी",      "GST":"जी एस टी",
    "ITR":"आई टी आर",  "TPA":"टी पी ए",      "BP":"बी पी",
    "DTH":"डी टी एच",  "ICU":"आई सी यू",     "OPD":"ओ पी डी",
    "UAN":"यू ए एन",   "PF":"पी एफ",         "EPF":"ई पी एफ",
    "EPFO":"ई पी एफ ओ","IRCTC":"आई आर सी टी सी","HRS":"एच आर एस",
    "TDS":"टी डी एस",     "MSG":"एम एस जी",
}
_ABBREV_TA = {
    "UPI":"யூ பி ஐ",   "EMI":"இ எம் ஐ",      "FD":"எஃப் டி",
    "NEFT":"என் இ எஃப் டி","IMPS":"ஐ எம் பி எஸ்","RTGS":"ஆர் டி ஜி எஸ்",
    "ATM":"ஏ டி எம்",  "OTP":"ஓ டி பி",      "PIN":"பி ஐ என்",
    "SMS":"எஸ் எம் எஸ்","ID":"ஐ டி",          "PNR":"பி என் ஆர்",
    "GST":"ஜி எஸ் டி", "ITR":"ஐ டி ஆர்",     "TDS":"டி டி எஸ்",
    "KYC":"கே வை சி",     "ICU":"ஐ சி யூ",
    "CM":"சி எம்",     "PM":"பி எம்",        "AM":"ஏ எம்",          # spoken as letters whatever the sense
    "OPD":"ஓ பி டி",   "PF":"பி எஃப்",        "EPF":"இ பி எஃப்",
    "EPFO":"இ பி எஃப் ஓ","UAN":"யூ ஏ என்",    "MSG":"எம் எஸ் ஜி",
}

_LEX = GR.Lexicon(os.path.join(str(HP4_DIR), "lookup_tables", "english_words.txt"), [MESSY_HI, MESSY_TA])
_KEEP_LATIN = {"PAN"}      # stays 'PAN' in Latin script (Hindi and Tamil); case-sensitive, ALL-CAPS only

# ── Load the MuRIL + CRF Labeller ──────────────────────────────────────────────
_DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model = _tokenizer = _CFG = _ID2LABEL = None


def _load_labeller(path: str = LABELLER_PATH):
    global _model, _tokenizer, _CFG, _ID2LABEL
    print(f"Loading Labeller from {path} (device={_DEV}) …", flush=True)
    _model, _tokenizer, _CFG = load_labeller(path, _DEV)
    _ID2LABEL = {i: l for l, i in _CFG["label2id"].items()}
    print(f"Labeller loaded. Labels: {list(_ID2LABEL.values())}", flush=True)


# ── IndicXlit (CTranslate2) for Hindi H-token conversion — optional ──────────
_XLIT = None            # HiXlit engine (set in __main__); None -> H words stay Roman
_resolve = None


def _load_xlit_hi(ct2_dir: str = FINETUNED_CT2, use_variants: bool = True, beam: int = 10):
    """Returns a HiXlit engine (CT2 N-best + unigram + variants + context), or None if the model / reranker is missing."""
    global _resolve
    if not os.path.isdir(ct2_dir):
        print(f"  [xlit] {ct2_dir} not found — H tokens stay Roman.")
        return None
    if not (_RERANK_HOME / "reranker" / "hi_xlit.py").exists():
        print(f"  [xlit] {_RERANK_HOME / 'reranker'} not found — H tokens stay Roman.")
        return None
    try:
        import ctranslate2
        from reranker.hi_xlit import HiXlit, resolve
        translator = ctranslate2.Translator(ct2_dir, device="cpu")
        _resolve = resolve
        print(f"  [xlit] fine-tuned IndicXlit (CT2) ready: {ct2_dir}\n")
        return HiXlit(translator, overrides=GR.OVERRIDES, use_variants=use_variants, beam=beam,
                      defaults=getattr(GR, "DEFAULTS", None))
    except Exception as e:
        print(f"  [xlit][warn] IndicXlit unavailable ({e}). H tokens stay Roman.")
        return None


def _transliterate_hi(word: str) -> str:
    """Roman Hindi word -> Devanagari (stage-1 pick, no context). Unchanged when no transliterator is loaded."""
    if _XLIT is not None:
        return _XLIT.get(word)[0]
    return word


# ── Inference ─────────────────────────────────────────────────────────────────
def predict_labels(tokens: list) -> list:
    """Run the Labeller (CRF decode); return one label per whitespace-token (a LIST: repeated tokens must not collide).
    Tokens are shown with edge punctuation stripped (as in training); punctuation-only tokens get 'E'."""
    idx   = [i for i, t in enumerate(tokens) if strip_tok(t)]
    words = [strip_tok(tokens[i]) for i in idx]
    labels = ["E"] * len(tokens)
    if not words:
        return labels
    b, kept = encode_batch(_tokenizer, [words], _CFG["char2id"])
    with torch.no_grad():
        path, _ = _model.decode({k: v.to(_DEV) for k, v in b.items()})
    for pos, w in enumerate(kept[0]):                  # words beyond the 192-subword limit stay 'E'
        labels[idx[w]] = _ID2LABEL[path[0][pos]]
    return labels


# ── Token conversion ───────────────────────────────────────────────────────────
def _convert_token(token: str, label: str, lang: str, h_pick: str = None) -> str:
    """Convert a single token to its gold form based on its predicted label."""

    # Strip surrounding punctuation for lookup; reattach at end
    stripped = token.strip('.,!?;:\'"()')
    prefix   = token[:len(token) - len(token.lstrip('.,!?;:\'"()'))]
    suffix   = token[len(token.rstrip('.,!?;:\'"()')):] if stripped else ""
    t = stripped

    # Words that stay in Latin script exactly as written, whatever label the model gave (never spelled out).
    # Only the word itself: a real PAN number such as ABCDE1234F is still an ID.
    if re.sub(r'-[^\x00-\x7f]+$', '', t) in _KEEP_LATIN:        # 'PAN' and Tamil 'PAN-ல'
        return token

    if label in ("E", "Name", "H") and lang == "hi":      # 'rupaye' / 'rupees' / 'Rs' -> रुपये (not रुपियों / रस)
        hi_curr = hindi_currency_word(t)
        if hi_curr:
            return prefix + hi_curr + suffix

    if label == "Email":                               # email / UPI-ID part: every character read in order
        spoken = expand_id(t, lang)                    # letters as English letter names, digits as number words
        return prefix + spoken + suffix if spoken else token

    if label in ("E", "Name"):
        if lang == "ta":
            ta_curr = tamil_currency_word(token)
            if ta_curr:
                return ta_curr
        return token                                   # keep as-is

    if label == "H" and lang == "ta":
        ta_curr = tamil_currency_word(token)
        if ta_curr:
            return ta_curr

    if label == "T":
        return token                                   # already Tamil script

    if label == "H":
        if h_pick is None:
            h_pick = _transliterate_hi(t)
        return prefix + h_pick.replace('।', '') + suffix

    if label == "Abbrev":
        abbrev_map = _ABBREV_HI if lang == "hi" else _ABBREV_TA
        key = t
        ta_suffix = ""
        if lang == "ta":
            # e.g. "ATM-ல" → key="ATM", ta_suffix="ல"
            m = re.match(r'^([A-Za-z0-9]+)-([^-]+)$', t)
            if m:
                key, ta_suffix = m.group(1), m.group(2)
        if not GR.abbrev_guard_ok(key):                      # 'min', 'Rs', 'Dr' ... are not abbreviations
            return token
        upper    = key.upper()
        expanded = abbrev_map.get(upper, expand_id(upper, lang))
        return prefix + attach_ta_suffix(expanded, ta_suffix) + suffix

    if label == "ID":
        clean_id = re.sub(r'[\s\-+()\.]', '', t)
        if clean_id.isdigit():
            return prefix + expand_id(clean_id, lang) + suffix
        return prefix + expand_id(t.upper(), lang) + suffix

    if label == "Amount":
        try:
            fn = expand_amount_hi if lang == "hi" else expand_amount_ta
            return prefix + fn(t) + suffix
        except Exception:
            return token

    if label == "Date":
        try:
            fn = expand_date_hi if lang == "hi" else expand_date_ta
            return prefix + fn(t) + suffix
        except Exception:
            return token

    if label == "Time":
        try:
            fn = expand_time_hi if lang == "hi" else expand_time_ta
            return prefix + fn(t) + suffix
        except Exception:
            return token

    if label == "Num" and lang == "ta":
        mo = _RE_TA_ORDINAL.match(t)
        if mo:                                            # 5-ம் தேதி -> ஐந்தாம் தேதி (same ordinal form as the date reader)
            w = _ta_int_to_words(int(mo.group(1)))
            return prefix + (w[:-1] if w.endswith("ு") else w) + "ாம்" + suffix

    if label == "Num":
        fn = expand_num_hi if lang == "hi" else expand_num_ta
        return prefix + fn(t) + suffix

    return token   # fallback: keep original


# "₹2.5 lakh" → "₹2.5lakh" so the amount stays a single whitespace token
_RE_AMOUNT_SCALE = re.compile(
    r'(₹\s*\d[\d,]*(?:\.\d+)?)\s+(lakh|lac|crore|cr|thousand|k|l)\b',
    re.IGNORECASE
)

_RE_DASH_RANGE = re.compile(r'(?<=\d)\s*[–—−]\s*(?=\d)')          # digit – digit (en dash, em dash, minus sign)
_RE_TA_ORDINAL = re.compile(r'^(\d{1,3})-?ம்$')                              # Tamil '5-ம்' = 5th (ஐந்தாம்), the -ம் is NOT a case suffix

_RE_NUMERIC = re.compile(r'^(?:\d+\.\d+|\d{1,3}(?:,\d{2,3})+(?:\.\d+)?)%?$')   # 8.5 · 99.5 · 25,500 · 12,50,000
_RE_RS_BEFORE =re.compile(r'\bRs\.?\s*(\d[\d,]*(?:\.\d+)?)', re.IGNORECASE)

_RE_TIMEISH = re.compile(r'^(\d{1,2})(?::([0-5]\d))?$')            # 5:45 · 11  (an hour on a 12-hour clock)


def _ampm_merge(tokens: list, i: int, lang: str):
    """tokens[i] is AM/PM right after a time ('5:45' + 'PM', Tamil 'PM-ல்' too): return the time spoken WITH its
    period word ('शाम पाँच बजकर पैंतालीस मिनट') to replace the previous token's output, else None.
    In this data AM/PM follow a time in ~2,500 rows per language and never mean Prime Minister / Prime Meridian;
    anywhere else (no time before it) the token stays the letters पी एम / பி எம்."""
    if i == 0:
        return None
    punct = '.,!?;:\'"()'
    tail = tokens[i][len(tokens[i].rstrip(punct)):]
    core = tokens[i].strip(punct)
    suf = ""
    if lang == "ta":
        core, suf = split_ta_suffix(core)
    if core.upper() not in ("AM", "PM"):
        return None
    prev = tokens[i - 1]
    m = _RE_TIMEISH.match(prev.strip(punct))
    if not m or not (1 <= int(m.group(1)) <= 12) or prev[len(prev.rstrip(punct)):]:
        return None                                              # '10-12 AM', '5:45, PM' ... stay as letters
    prefix = prev[:len(prev) - len(prev.lstrip(punct))]
    t = f"{int(m.group(1))}:{m.group(2) or '00'} {core.upper()}"
    words = (expand_time_hi if lang == "hi" else expand_time_ta)(t)
    return prefix + attach_ta_suffix(words, suf) + tail


# An email / UPI ID ('meera.k@ybl', 'rahul.sharma@gmail.com') must reach the labeller as ONE token. utils.normalize_text
# would turn it into 'meera dot k at the rate ybl', so the text around the IDs is normalised and the IDs are kept whole.
_RE_EMAIL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._%+\-]*@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*")


def _normalize_keep_emails(sentence: str, lang: str) -> str:
    out, last = [], 0
    for m in _RE_EMAIL.finditer(sentence):
        out.append(("T", sentence[last:m.start()]))
        out.append(("E", m.group(0)))
        last = m.end()
    out.append(("T", sentence[last:]))
    res = ""
    for kind, seg in out:
        if kind == "E":
            res += seg
        elif seg.strip():
            lead = seg[:len(seg) - len(seg.lstrip())]
            trail = seg[len(seg.rstrip()):]
            res += lead + normalize_text(seg.strip(), lang) + trail
        else:
            res += seg
    return res


USE_RULES = True
USE_CTX = True
CTX_MARGIN = None        # None -> bigram_rerank.MARGIN


def convert_sentence(sentence: str, lang: str, detail: dict = None):
    """Label all tokens then convert each; returns (clean_sentence, notes).
    detail: optional dict that is filled with normed / tokens / labels / converted (for debugging)."""
    notes = []
    sentence  = GR.apply_typos(sentence)
    sentence  = _RE_DASH_RANGE.sub('-', sentence)                      # '2–3 days' (en dash) -> '2-3 days' = a range, not 23
    sentence  = GR.preprocess_percent(sentence)
    sentence  = GR.preprocess_units(sentence)                            # '10kg' -> '10 kg'
    sentence  = _RE_RS_BEFORE.sub(r"₹\1", sentence)                     # 'Rs 500' / 'Rs.500' -> '₹500'
    sentence  = _RE_AMOUNT_SCALE.sub(lambda m: m.group(1) + m.group(2), sentence)
    text      = _normalize_keep_emails(sentence, lang)
    tokens    = text.split()
    # The labeller is casing-sensitive (OK / NO / URGENT in capitals come out as Hindi, ok / no / urgent as English):
    # show it the lowercase form of an ALL-CAPS token that is an ordinary word. Abbreviations keep their capitals.
    abbrev_tbl = _ABBREV_HI if lang == "hi" else _ABBREV_TA
    shown = [tk.lower() if (tk.strip('.,!?;:\'"()').isalpha() and tk.strip('.,!?;:\'"()').isupper()
                            and len(tk.strip('.,!?;:\'"()')) >= 2 and tk.strip('.,!?;:\'"()') not in abbrev_tbl
                            and _LEX.is_word(tk.strip('.,!?;:\'"()').lower())) else tk for tk in tokens]
    labels    = predict_labels(shown)

    abbrev_map = _ABBREV_HI if lang == "hi" else _ABBREV_TA
    for i, tok in enumerate(tokens):                     # ALL-CAPS known abbreviations are Abbrev
        if labels[i] not in ("Abbrev", "Email") and GR.force_abbrev(tok, lang, abbrev_map, _LEX):
            notes.append(f"{tok}: {labels[i]}->Abbrev")
            labels[i] = "Abbrev"
    # Fallback: a token that is just a number is a Num, whatever ID / Time / E / Name the model said.
    # plain decimal 8.5 · grouped 25,500 / 12,50,000 · a bare digit string labelled Time.
    # (A bare digit string labelled ID stays ID: OTPs / reference numbers are read digit by digit.)
    for i, tok in enumerate(tokens):
        core = tok.strip('.,!?;:\'"()')
        if labels[i] in ("ID", "Time", "E", "Name") and _RE_NUMERIC.match(core):
            notes.append(f"{tok}: {labels[i]}->Num")
            labels[i] = "Num"
        elif labels[i] == "Time" and core.isdigit():
            notes.append(f"{tok}: Time->Num")
            labels[i] = "Num"
    if USE_RULES and lang == "hi":
        labels, n = GR.apply_ambig_rules(tokens, labels)
        notes += n

    # purely-numeric ID followed by a currency word → Amount
    for i, tok in enumerate(tokens):
        if labels[i] == "ID":
            stripped = tok.strip('.,!?;:\'"()')
            if stripped.isdigit():
                nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
                if is_amount_lookahead(nxt):
                    labels[i] = "Amount"

    # Hindi H tokens: one batched CT2 call, then context-resolved picks (only when IndicXlit is loaded)
    picks = {}
    if _XLIT is not None and _resolve is not None:
        h_tokens = [t for t, l in zip(tokens, labels) if l == "H"]
        if lang == "hi" and h_tokens:
            _XLIT.prefetch(h_tokens)
        picks, n = _resolve(tokens, labels, _XLIT, margin=CTX_MARGIN, use_ctx=(USE_CTX and lang == "hi"),
                            next_only=getattr(GR, "NEXT_ONLY", frozenset()))
        notes += n

    converted = []
    unit_last = ""
    for i, tok in enumerate(tokens):
        merged = _ampm_merge(tokens, i, lang)
        if merged is not None:                                              # '5:45' 'PM' -> 'शाम पाँच बजकर पैंतालीस मिनट'
            notes.append(f"{tokens[i - 1]} {tok}: AM/PM merged into the time")
            converted[-1] = merged
            converted.append("")                                            # keep converted aligned with tokens
            continue
        if (i and labels[i - 1] == "Amount" and any(s in tokens[i - 1] for s in "₹$€£")
                and is_amount_lookahead(tok)):                              # '₹500 rupaye': the symbol already said it
            notes.append(f"{tok}: duplicate currency word dropped")
            converted[-1] += tok[len(tok.rstrip(',!?;:')):]
            converted.append("")
            continue
        if (i and unit_last and tok.strip('.,!?;:\'"()') == unit_last):     # '100 kmph வேகம்' -> unit already says it
            notes.append(f"{tok}: repeated unit word dropped")
            converted[-1] += tok[len(tok.rstrip(',!?;:')):]                  # keep its trailing comma / ?
            converted.append("")
            unit_last = ""
            continue
        unit_last = ""
        special = GR.post_token(tok, tokens[i - 1] if i else "", lang)      # 'percent' / 'min' / 'kg' after a number
        if special is not None:
            converted.append(special)
            unit_last = special.strip('.,!?;:\'"()').split()[-1] if special.split() else ""
            continue
        converted.append(_convert_token(tok, labels[i], lang, picks.get(i)))
    # An ID that ends in a digit, directly followed by something spoken as number words, gets a comma so the two
    # do not run together ('…सात नौ एक, एक हज़ार दो सौ पचास रुपये': ID …1 then the amount 1,250).
    for i in range(len(tokens) - 1):
        core = tokens[i].strip('.,!?;:\'"()')
        if (labels[i] == "ID" and core[-1:].isdigit() and converted[i]
                and converted[i][-1] not in ",.!?;:।"
                and labels[i + 1] in ("Amount", "Date", "Time", "Num") and converted[i + 1]):
            converted[i] += ","
            notes.append(f"{tokens[i]}: comma added before {tokens[i + 1]}")
    clean = " ".join(converted)

    # Normalize Hindi danda
    if lang == "hi":
        clean = " ".join(w if "@" in w else re.sub(r'(?<!\d)\.(?!\d)', '।', w)     # an unlabelled email keeps its dots
                         for w in clean.split(" "))

    if detail is not None:
        detail.update(normed=text, tokens=tokens, labels=labels, converted=converted)
    return re.sub(r'  +', ' ', clean).strip(), notes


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


# ── Main ───────────────────────────────────────────────────────────────────────
def process_language(src_path: str, lang: str, n: int,
                     out_path: str, rng: random.Random) -> None:
    print(f"\n── {lang.upper()} ──────────────────────────────────────────────────")
    if not os.path.exists(src_path):
        print(f"  [skip] {src_path} not found")
        return
    all_rows = load_jsonl(src_path)
    sample   = rng.sample(all_rows, min(n, len(all_rows)))
    print(f"  Sampled {len(sample)} sentences from {Path(src_path).name}")

    results = []
    for i, row in enumerate(sample, 1):
        messy = (row.get("text") or row.get("messy") or
                 row.get("sentence") or list(row.values())[0])
        try:
            clean, notes = convert_sentence(messy, lang)
        except Exception as e:
            print(f"  [warn] row {i} failed: {e}")
            clean, notes = messy, [f"FAILED: {e}"]

        results.append({
            "id":    row.get("id", f"{lang}_{i:05d}"),
            "lang":  lang,
            "messy": messy,
            "clean": clean,
            "notes": notes,
        })

        # Print sample for quick inspection
        print(f"\n  [{i:02d}] MESSY: {messy}")
        print(f"       CLEAN: {clean}")
        if notes:
            print(f"       NOTES: " + " | ".join(notes))

    write_jsonl(out_path, results)
    print(f"\n  Written {len(results)} pairs → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",       type=int, default=SAMPLE_N, help="Samples per language")
    parser.add_argument("--seed",    type=int, default=42)
    parser.add_argument("--hi",      default=MESSY_HI)
    parser.add_argument("--ta",      default=MESSY_TA)
    parser.add_argument("--labeller", default=LABELLER_PATH, help="Labeller directory (config.json, head.pt, encoder/)")
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--no-rules",    action="store_true", help="disable the ambiguous-word E/H rules")
    parser.add_argument("--xlit-ct2",    default=FINETUNED_CT2, help="fine-tuned IndicXlit CTranslate2 folder")
    parser.add_argument("--no-xlit",     action="store_true", help="do not load IndicXlit (H words stay Roman)")
    parser.add_argument("--no-ctx",      action="store_true", help="disable the bigram context stage")
    parser.add_argument("--no-variants", action="store_true", help="disable the collapsed-spelling fallback")
    parser.add_argument("--beam",        type=int, default=10, help="CT2 beam / N-best size (10 measured best; 20 is worse)")
    parser.add_argument("--ctx-margin",  type=float, default=None, help="context override margin (default 1.0)")
    parser.add_argument("--text",    default=None, help="convert one sentence and print labels + output")
    parser.add_argument("--lang",    default="hi", choices=["hi", "ta"], help="language of --text")
    args = parser.parse_args()
    USE_RULES, USE_CTX, CTX_MARGIN = (not args.no_rules), (not args.no_ctx), args.ctx_margin
    _load_labeller(args.labeller)
    if not args.no_xlit:
        _XLIT = _load_xlit_hi(args.xlit_ct2, use_variants=not args.no_variants, beam=args.beam)

    if args.text:
        d = {}
        clean, notes = convert_sentence(args.text, args.lang, d)
        print("LAB  :", " ".join(f"{t}/{l}" for t, l in zip(d["tokens"], d["labels"])))
        print("CLEAN:", clean)
        if notes:
            print("NOTES:", " | ".join(notes))
        sys.exit(0)

    rng = random.Random(args.seed)

    print(f"  rules={'on' if USE_RULES else 'off'}  IndicXlit={'on' if _XLIT else 'off (H words stay Roman)'}  "
          f"context={'on' if USE_CTX else 'off'}  variants={'off' if args.no_variants else 'on'}")
    process_language(args.hi, "hi", args.n,
                     f"{args.out_dir}/pairs_finetuned_v4_hi.jsonl", rng)
    process_language(args.ta, "ta", args.n,
                     f"{args.out_dir}/pairs_finetuned_v4_ta.jsonl", rng)

    print(f"\nDone.")
    print(f"  {args.out_dir}/pairs_finetuned_v4_hi.jsonl")
    print(f"  {args.out_dir}/pairs_finetuned_v4_ta.jsonl")
