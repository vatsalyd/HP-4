"""
utils.py
========
Shared utility functions for Part 3 offline data pipeline.

Used by:
  generate_messy.py   — prompts for Ollama Qwen3:14b
  create_gold_labels.py — token classification and normalization

Functions
---------
  load_lookup_tables()       : loads all JSON lookup tables into memory
  classify_token()           : decides what to do with each token
  expand_amount_hi()         : ₹1.5 lakh, ₹2.5 cr → Hindi words
  expand_amount_ta()         : ₹1.5 lakh → Tamil words
  expand_date_hi()           : 15/3/2025 → Hindi words
  expand_date_ta()           : 15/3/2025 → Tamil words
  expand_id()                : PNR B7X92 → letter-by-letter Hindi/Tamil
  phonemicize_en_to_hi()     : "loan" → "लोन"
  phonemicize_en_to_ta()     : "loan" → "லோன்"
  dakshina_lookup()          : roman word → native script (with fallback)
  lince_tag()                : roman word → HINDI / ENGLISH / NAME / …
"""

import json
import re
from pathlib import Path
from functools import lru_cache

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

from rime.part3_reader.labeller import work_dir
LOOKUP_DIR = Path(work_dir()) / "lookup_tables"

# ---------------------------------------------------------------------------
# Lookup table loader
# ---------------------------------------------------------------------------

_TABLES = {}

def load_lookup_tables():
    """Load all JSON lookup tables once into module-level cache."""
    global _TABLES
    if _TABLES:
        return _TABLES

    table_files = {
        "dakshina_hi":      "dakshina_hi.json",
        "dakshina_ta":      "dakshina_ta.json",
        "aksharantar_hi":   "aksharantar_hi.json",
        "aksharantar_ta":   "aksharantar_ta.json",
        "lince":            "lince_lang_tags.json",
        "gluecos":          "gluecos_lang_tags.json",
    }

    for key, fname in table_files.items():
        fpath = LOOKUP_DIR / fname
        if fpath.exists():
            with open(fpath, encoding="utf-8") as f:
                _TABLES[key] = json.load(f)
            print(f"  [utils] Loaded {fname}: {len(_TABLES[key]):,} entries")
        else:
            _TABLES[key] = {}
            print(f"  [utils] WARNING: {fname} not found — run build_lookup_tables.py first")

    return _TABLES

# ---------------------------------------------------------------------------
# Token classification
# ---------------------------------------------------------------------------

# Regex patterns
_RE_RUPEE_AMOUNT = re.compile(
    r"₹\s*(\d[\d,]*(?:\.\d+)?)(?:\s*(lakh|lac|l|crore|cr|c|thousand|k)\b)?",
    re.IGNORECASE,
)
_RE_DATE = re.compile(
    r"\b(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{2,4})\b"
)
_RE_TIME = re.compile(
    r"\b(\d{1,2}):(\d{2})\s*(AM|PM|am|pm)?\b"
)
_RE_ALPHANUMERIC_ID = re.compile(
    # Group 1: letter-led IDs — 1-4 uppercase letters, then a digit, then 2-16 more chars
    # Group 2: purely uppercase alphanumeric blocks — 6-18 chars (covers GSTIN = 15, PAN = 10, etc.)
    # Group 3: digit-led IDs — starts with 1-2 digits followed by uppercase letters (e.g. 27AABCU...)
    r"\b([A-Z]{1,4}\d[\w]{2,16}|[A-Z0-9]{6,18}|\d{1,2}[A-Z][A-Z0-9]{4,16})\b"
)
_RE_PHONE = re.compile(
    r"\b[6-9]\d{9}\b"
)
_RE_UPI_REF = re.compile(
    r"\b(UPI|IMPS|NEFT|RTGS)[:\s]?((?=[A-Z0-9]*\d)[A-Z0-9]{6,16})\b",
    re.IGNORECASE,
)


def classify_token(token: str, lang: str = "hi", tables: dict = None) -> str:
    """
    Classify a single token into one of:
      AMOUNT | DATE | TIME | ID | PHONE | UPI
      HINDI  | TAMIL | NAME | ENGLISH | MIXED | UNKNOWN

    Args:
        token: the raw token string
        lang:  "hi" for Hindi, "ta" for Tamil
        tables: pre-loaded lookup tables dict (or None to load fresh)

    Returns:
        classification string
    """
    if tables is None:
        tables = load_lookup_tables()

    t = token.strip()

    # --- Structural patterns first ------------------------------------------
    if _RE_RUPEE_AMOUNT.search(t):
        return "AMOUNT"
    if _RE_DATE.search(t):
        return "DATE"
    if _RE_TIME.search(t):
        return "TIME"
    if _RE_PHONE.search(t):
        return "PHONE"
    if _RE_UPI_REF.search(t):
        return "UPI"
    if _RE_ALPHANUMERIC_ID.search(t) and len(t) >= 6:
        return "ID"

    tl = t.lower()

    # --- Dakshina / Aksharantar lookup (roman → Indic script) ---------------
    dak_key = f"dakshina_{lang}"
    aks_key = f"aksharantar_{lang}"
    if tl in tables.get(dak_key, {}) or tl in tables.get(aks_key, {}):
        if lang == "hi":
            return "HINDI"
        else:
            return "TAMIL"

    # --- LinCE / GLUECoS language tag ---------------------------------------
    lince_label = tables.get("lince", {}).get(tl)
    gluecos_label = tables.get("gluecos", {}).get(tl)
    label = lince_label or gluecos_label

    if label:
        if label in ("HINDI", "LANG1"):
            return "HINDI"
        if label in ("ENGLISH", "LANG2"):
            return "ENGLISH"
        if label in ("NAME", "NE"):
            return "NAME"
        if label == "MIXED":
            return "MIXED"

    # --- Pure ASCII → probably English (no Dakshina entry) ------------------
    if re.match(r"^[a-zA-Z]+$", t):
        return "ENGLISH"

    # --- Already in Devanagari ----------------------------------------------
    if re.search(r"[ऀ-ॿ]", t):
        return "HINDI_NATIVE"

    # --- Already in Tamil script --------------------------------------------
    if re.search(r"[஀-௿]", t):
        return "TAMIL_NATIVE"

    return "UNKNOWN"


# ---------------------------------------------------------------------------
# Dakshina lookup helper
# ---------------------------------------------------------------------------

def dakshina_lookup(roman: str, lang: str, tables: dict) -> "Optional[str]":
    """
    Look up roman → native script. Tries Dakshina first, Aksharantar second.
    Returns None if not found.
    """
    tl = roman.lower()
    dak_key = f"dakshina_{lang}"
    aks_key = f"aksharantar_{lang}"

    result = tables.get(dak_key, {}).get(tl)
    if result:
        return result
    return tables.get(aks_key, {}).get(tl)


def lince_tag(token: str, tables: dict) -> "Optional[str]":
    """
    Returns LinCE / GLUECoS language tag for token, or None.
    """
    tl = token.lower()
    return tables.get("lince", {}).get(tl) or tables.get("gluecos", {}).get(tl)


# ---------------------------------------------------------------------------
# Amount expansion — Hindi
# ---------------------------------------------------------------------------

_HI_ONES = [
    # 0–30 (original)
    "", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह",
    "अठारह", "उन्नीस", "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस",
    "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस", "तीस",
    # 31–40
    "इकत्तीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस",
    "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस", "चालीस",
    # 41–50
    "इकतालीस", "बयालीस", "तैंतालीस", "चवालीस", "पैंतालीस",
    "छयालीस", "सैंतालीस", "अड़तालीस", "उनचास", "पचास",
    # 51–60
    "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन",
    "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ", "साठ",
    # 61–70
    "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ",
    "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर", "सत्तर",
    # 71–80
    "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर",
    "छिहत्तर", "सतहत्तर", "अठहत्तर", "उन्यासी", "अस्सी",
    # 81–90
    "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी",
    "छियासी", "सत्तासी", "अट्ठासी", "नवासी", "नब्बे",
    # 91–99
    "इक्यानबे", "बानबे", "तिरानबे", "चौरानबे", "पचानबे",
    "छियानबे", "सत्तानबे", "अट्ठानबे", "निन्यानबे",
]

_HI_TENS = ["", "", "बीस", "तीस", "चालीस", "पचास", "साठ", "सत्तर", "अस्सी", "नब्बे"]

_HI_FRACTION_MAP = {
    "0.25": "पाव",
    "0.5":  "आधा",
    "0.75": "पौन",
    "1.25": "सवा",   # e.g. ₹1.25 lakh → "सवा लाख"
    "1.5":  "डेढ़",
    "2.5":  "ढाई",
    # X.5 for X>=3 → "साढ़े X"
}

_HI_SCALE = {
    "lakh": "लाख", "lac": "लाख", "l": "लाख",
    "crore": "करोड़", "cr": "करोड़", "c": "करोड़",
    "thousand": "हज़ार", "k": "हज़ार",
}


def _hi_int_to_words(n: int) -> str:
    """Convert a non-negative integer to Hindi words (Indian scale: हज़ार / लाख / करोड़)."""
    if n == 0:
        return "शून्य"
    if n >= 10_000_000:
        cr, rest = divmod(n, 10_000_000)
        w = f"{_hi_int_to_words(cr)} करोड़"
        return w if rest == 0 else f"{w} {_hi_int_to_words(rest)}"
    if n >= 100_000:
        lk, rest = divmod(n, 100_000)
        w = f"{_hi_int_to_words(lk)} लाख"
        return w if rest == 0 else f"{w} {_hi_int_to_words(rest)}"
    if n < 100:
        return _HI_ONES[n]   # _HI_ONES covers 0–99 with correct compound forms
    if n < 1000:
        hundreds = n // 100
        rest = n % 100
        h_word = ("एक सौ" if hundreds == 1 else f"{_HI_ONES[hundreds]} सौ")
        return h_word if rest == 0 else f"{h_word} {_hi_int_to_words(rest)}"
    thousands = n // 1000
    rest = n % 1000
    t_word = f"{_hi_int_to_words(thousands)} हज़ार"
    return t_word if rest == 0 else f"{t_word} {_hi_int_to_words(rest)}"


def expand_amount_hi(token: str) -> str:
    """
    Expand a rupee amount token into Hindi words.

    Examples:
      "₹2.5cr"   → "ढाई करोड़"
      "₹1.5lakh" → "डेढ़ लाख"
      "₹50000"   → "पचास हज़ार"
      "₹1,00,000"→ "एक लाख"
    """
    # Normalize token
    t = token.replace(",", "").replace(" ", "").lower()
    t = re.sub(r"/-$", "", t)

    m = re.search(
        r"(?:₹|rs\.?|inr|\$|€|£)?\s*(\d+(?:\.\d+)?)\s*(lakh|lac|l|crore|cr|c|thousand|k)?",
        t, re.IGNORECASE
    )
    if not m:
        return token

    num_str = m.group(1)
    scale   = (m.group(2) or "").lower()

    try:
        num = float(num_str)
    except ValueError:
        return token

    n = int(num)

    # Currency word — appended to every output path ($ -> डॉलर, € -> यूरो, £ -> पाउंड, otherwise रुपये)
    rupaye = next((w for s, w in _HI_CURRENCY_SYM.items() if s in t), "रुपये")

    # Plain amount with paise: ₹99.50 -> निन्यानबे रुपये पचास पैसे
    if not scale and "." in num_str and n < 100_000:
        frac = num_str.split(".")[1]
        p = int((frac + "0")[:2])
        base = f"{_hi_int_to_words(n)} {rupaye}"
        if p:
            base += f" {_hi_int_to_words(p)} " + ("पैसे" if rupaye == "रुपये" else "सेंट")
        return base

    # Auto-convert large plain numbers to लाख/करोड़ (Indian comma notation: ₹1,25,000)
    if not scale:
        if n >= 10_000_000:
            cr = n / 10_000_000
            frac_key = f"{cr:.2f}".rstrip("0").rstrip(".")
            if frac_key in _HI_FRACTION_MAP:
                return f"{_HI_FRACTION_MAP[frac_key]} करोड़ {rupaye}"
            rest = n % 10_000_000
            w = f"{_hi_int_to_words(int(cr))} करोड़"
            base = w if rest == 0 else f"{w} {_hi_int_to_words(rest)}"
            return f"{base} {rupaye}"
        elif n >= 100_000:
            lk = n / 100_000
            frac_key = f"{lk:.2f}".rstrip("0").rstrip(".")
            if frac_key in _HI_FRACTION_MAP:
                return f"{_HI_FRACTION_MAP[frac_key]} लाख {rupaye}"
            lk_int = int(lk)
            rest = n % 100_000
            w = f"{_hi_int_to_words(lk_int)} लाख"
            base = w if rest == 0 else f"{w} {_hi_int_to_words(rest)}"
            return f"{base} {rupaye}"

    # Check for named fractions (1.5, 2.5, etc.)
    frac_key = f"{num:.2f}".rstrip("0").rstrip(".")
    if frac_key in _HI_FRACTION_MAP and scale:
        num_word = _HI_FRACTION_MAP[frac_key]
    elif num != int(num) and f"{num - int(num):.2f}"[1:] == ".5" and num >= 3:
        # 3.5 → "साढ़े तीन", 4.5 → "साढ़े चार" etc.
        num_word = f"साढ़े {_hi_int_to_words(n)}"
    elif num != int(num) and f"{num - int(num):.2f}"[1:] == ".25" and scale:
        num_word = f"सवा {_hi_int_to_words(n)}"                       # 2.25 lakh -> सवा दो लाख
    elif num != int(num) and f"{num - int(num):.2f}"[1:] == ".75" and scale:
        num_word = f"पौने {_hi_int_to_words(n + 1)}"                  # 2.75 lakh -> पौने तीन लाख
    elif num != int(num) and scale:
        dec = num_str.split(".")[1]
        num_word = f"{_hi_int_to_words(n)} दशमलव " + " ".join(_HINDI_DIGITS[d] for d in dec)
    else:
        num_word = _hi_int_to_words(n)

    if scale and scale in _HI_SCALE:
        return f"{num_word} {_HI_SCALE[scale]} {rupaye}"
    return f"{num_word} {rupaye}"


_HI_CURRENCY_SYM = {"$": "डॉलर", "€": "यूरो", "£": "पाउंड", "₹": "रुपये"}


# ---------------------------------------------------------------------------
# Amount expansion — Tamil
# ---------------------------------------------------------------------------

_TA_ONES = [
    "", "ஒன்று", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து",
    "ஆறு", "ஏழு", "எட்டு", "ஒன்பது", "பத்து",
    "பதினொன்று", "பன்னிரண்டு", "பதின்மூன்று", "பதினான்கு", "பதினைந்து",
    "பதினாறு", "பதினேழு", "பதினெட்டு", "பத்தொன்பது", "இருபது",
]

_TA_TENS = [
    "", "பத்து", "இருபது", "முப்பது", "நாற்பது", "ஐம்பது",
    "அறுபது", "எழுபது", "எண்பது", "தொண்ணூறு",
]
# Connector forms used when a ones digit follows the tens word (sandhi)
_TA_TENS_JOIN = [
    "", "பத்தி", "இருபத்தி", "முப்பத்தி", "நாற்பத்தி", "ஐம்பத்தி",
    "அறுபத்தி", "எழுபத்தி", "எண்பத்தி", "தொண்ணூத்தி",
]

_TA_HUNDREDS = [
    "", "நூறு", "இருநூறு", "முந்நூறு", "நானூறு", "ஐந்நூறு",
    "அறுநூறு", "எழுநூறு", "எண்ணூறு", "தொள்ளாயிரம்",
]
# Sandhi form used when something follows the hundreds: நூற்று ஐம்பது (150), இருநூற்று ஐம்பது (250)
_TA_HUNDREDS_JOIN = [
    "", "நூற்று", "இருநூற்று", "முந்நூற்று", "நானூற்று", "ஐந்நூற்று",
    "அறுநூற்று", "எழுநூற்று", "எண்ணூற்று", "தொள்ளாயிரத்து",
]


def _ta_below_100(n: int) -> str:
    if n <= 20:
        return _TA_ONES[n]
    t, o = divmod(n, 10)
    return _TA_TENS_JOIN[t] + " " + _TA_ONES[o] if o else _TA_TENS[t]


def _ta_attrib(words: str) -> str:
    """Number word used directly before a noun: ஒன்று -> ஒரு (ஒரு லட்சம், ஒரு மணி), பதினொன்று -> பதினொரு.
    Only the last word is touched, so 150 stays 'நூற்று ஐம்பது'."""
    parts = words.split()
    if parts and parts[-1] == "ஒன்று":
        parts[-1] = "ஒரு"
    elif parts and parts[-1] == "பதினொன்று":
        parts[-1] = "பதினொரு"
    return " ".join(parts)


def _ta_int_to_words(n: int) -> str:
    """Convert a non-negative integer to Tamil words (ஆயிரம் / லட்சம் / கோடி: 1250000 -> பன்னிரண்டு லட்சத்து ஐம்பது ஆயிரம்)."""
    if n < 0:
        return "கழித்தல் " + _ta_int_to_words(-n)
    if n >= 100_000:
        for unit, word, joined in ((10_000_000, "கோடி", "கோடியே"), (100_000, "லட்சம்", "லட்சத்து")):
            if n >= unit:
                q, rest = divmod(n, unit)
                head = _ta_attrib(_ta_int_to_words(q))
                return f"{head} {joined} {_ta_int_to_words(rest)}" if rest else f"{head} {word}"
    if n == 0:
        return "சுழியம்"

    parts = []
    remainder = n
    if remainder >= 1000:
        thousands, rest_after_k = divmod(remainder, 1000)
        suffix = "ஆயிரத்து" if rest_after_k else "ஆயிரம்"
        # 1000-1999 has no leading "ஒன்று": 1250 = ஆயிரத்து இருநூற்று ஐம்பது
        parts.append(suffix if thousands == 1 else f"{_ta_below_100(thousands)} {suffix}")
        remainder = rest_after_k
    if remainder >= 100:
        hundreds, remainder = divmod(remainder, 100)
        parts.append(_TA_HUNDREDS_JOIN[hundreds] if remainder else _TA_HUNDREDS[hundreds])
    if remainder > 0:
        parts.append(_ta_below_100(remainder))
    return " ".join(parts)


_TA_SCALE = {
    "lakh": "லட்சம்", "lac": "லட்சம்", "l": "லட்சம்",
    "crore": "கோடி", "cr": "கோடி", "c": "கோடி",
    "thousand": "ஆயிரம்", "k": "ஆயிரம்",
}

_TA_CURRENCY_SYM = {"$": "டாலர்", "€": "யூரோ", "£": "பவுண்ட்", "₹": "ரூபாய்"}


def _ta_half(word: str) -> str:
    """x.5 -> 'x and a half': இரண்டு -> இரண்டரை, ஒன்று -> ஒன்றரை, ஐந்து -> ஐந்தரை."""
    return (word[:-1] if word.endswith("ு") else word) + "ரை" if word.endswith("ு") else word + " அரை"


def expand_amount_ta(token: str) -> str:
    """Expand an amount token to Tamil words, currency word last:
    ₹75,000 -> எழுபத்தி ஐந்து ஆயிரம் ரூபாய் · ₹2.5lakh -> இரண்டரை லட்சம் ரூபாய் · $50 -> ஐம்பது டாலர் ·
    ₹500-க்கு -> ஐந்நூறு ரூபாய்க்கு (Tamil case suffix kept)."""
    core, suf = split_ta_suffix(token.strip())
    t = re.sub(r"/-$", "", core.replace(",", "").replace(" ", "").lower())
    m = re.search(r"(?:₹|rs\.?|inr|\$|€|£)?\s*(\d+(?:\.\d+)?)\s*(lakh|lac|l|crore|cr|c|thousand|k)?", t)
    if not m:
        return token
    num_str, scale = m.group(1), (m.group(2) or "").lower()
    num = float(num_str)
    n = int(num)
    cur = next((w for s, w in _TA_CURRENCY_SYM.items() if s in t), "ரூபாய்")

    if scale:
        frac = num - n
        if abs(frac) < 1e-9:
            num_word = _ta_attrib(_ta_int_to_words(n))
        elif abs(frac - 0.5) < 1e-9:
            num_word = "அரை" if n == 0 else _ta_half(_ta_int_to_words(n))
        else:
            mult = {"lakh": 100_000, "lac": 100_000, "l": 100_000, "crore": 10_000_000, "cr": 10_000_000,
                    "c": 10_000_000, "thousand": 1000, "k": 1000}[scale]
            return attach_ta_suffix(f"{_ta_int_to_words(round(num * mult))} {cur}", suf)
        return attach_ta_suffix(f"{num_word} {_TA_SCALE[scale]} {cur}", suf)

    if "." in num_str:                                     # ₹99.50 -> ... ரூபாய் ஐம்பது பைசா
        p = int((num_str.split(".")[1] + "0")[:2])
        words = f"{_ta_int_to_words(n)} {cur}" + (f" {_ta_int_to_words(p)} பைசா" if p else "")
        return attach_ta_suffix(words, suf)
    return attach_ta_suffix(f"{_ta_int_to_words(n)} {cur}", suf)


# ---------------------------------------------------------------------------
# Date expansion
# ---------------------------------------------------------------------------

_HI_MONTHS = [
    "", "जनवरी", "फरवरी", "मार्च", "अप्रैल", "मई", "जून",
    "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर",
]

_TA_MONTHS = [
    "", "ஜனவரி", "பிப்ரவரி", "மார்ச்", "ஏப்ரல்", "மே", "ஜூன்",
    "ஜூலை", "ஆகஸ்ட்", "செப்டம்பர்", "அக்டோபர்", "நவம்பர்", "டிசம்பர்",
]


_RE_DATE_ANY = re.compile(r"(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})|(\d{1,2})[/\-.](\d{1,2})(?:[/\-.](\d{2,4}))?")


def _parse_date(token: str):
    """-> (day, month, year or None) from dd/mm/yyyy, dd-mm-yyyy, dd.mm.yyyy, yyyy-mm-dd, dd/mm; else None."""
    m = _RE_DATE_ANY.search(token)
    if not m:
        return None
    if m.group(1):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        d, mo = int(m.group(4)), int(m.group(5))
        y = m.group(6)
        y = None if y is None else (int(y) + 2000 if len(y) == 2 else int(y))
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return None
    return d, mo, y


def expand_date_hi(token: str) -> str:
    """
    15/3/2025 → "पंद्रह मार्च दो हज़ार पच्चीस"   (also 15-03-2025, 15.03.2025, 2025-03-15)
    """
    p = _parse_date(token)
    if not p:
        return token
    day, month, year = p
    out = f"{_hi_int_to_words(day)} {_HI_MONTHS[month]}"
    return out if year is None else f"{out} {_hi_year_to_words(year)}"


def _hi_year_to_words(year: int) -> str:
    """2025 → 'दो हज़ार पच्चीस' ; 1998 → 'उन्नीस सौ अट्ठानबे'"""
    if 1100 <= year <= 1999 and year % 100:
        return f"{_hi_int_to_words(year // 100)} सौ {_hi_int_to_words(year % 100)}"
    return _hi_int_to_words(year)


TA_DATE_ORDINAL = True      # say the day as an ordinal + தேதி (இருபத்தி ஒன்றாம் தேதி); False = plain cardinal


def _ta_ordinal(n: int) -> str:
    """5 -> ஐந்தாம், 21 -> இருபத்தி ஒன்றாம்."""
    w = _ta_int_to_words(n)
    return (w[:-1] if w.endswith("ு") else w) + "ாம்"


def expand_date_ta(token: str) -> str:
    """
    02/12/2026 → "இரண்டாம் தேதி டிசம்பர் இரண்டு ஆயிரத்து இருபத்தி ஆறு"
    A glued Tamil case suffix is kept on the last word (21/12/2026-ல -> ... ஆறில்).
    """
    core, suf = split_ta_suffix(token.strip())
    p = _parse_date(core)
    if not p:
        return token
    day, month, year = p
    day_word = f"{_ta_ordinal(day)} தேதி" if TA_DATE_ORDINAL else _ta_int_to_words(day)
    out = f"{day_word} {_TA_MONTHS[month]}"
    if year is not None:
        out += " " + _ta_int_to_words(year)
    return attach_ta_suffix(out, suf)


# ---------------------------------------------------------------------------
# ID expansion
# ---------------------------------------------------------------------------

_EN_LETTER_NAMES_HI = {
    "A": "ए", "B": "बी", "C": "सी", "D": "डी", "E": "ई",
    "F": "एफ", "G": "जी", "H": "एच", "I": "आई", "J": "जे",
    "K": "के", "L": "एल", "M": "एम", "N": "एन", "O": "ओ",
    "P": "पी", "Q": "क्यू", "R": "आर", "S": "एस", "T": "टी",
    "U": "यू", "V": "वी", "W": "डब्ल्यू", "X": "एक्स", "Y": "वाई",
    "Z": "ज़ेड",
}

_HINDI_DIGITS = {
    "0": "शून्य", "1": "एक", "2": "दो", "3": "तीन", "4": "चार",
    "5": "पाँच", "6": "छह", "7": "सात", "8": "आठ", "9": "नौ",
}

_EN_LETTER_NAMES_TA = {
    "A": "ஏ", "B": "பி", "C": "சி", "D": "டி", "E": "இ",
    "F": "எஃப்", "G": "ஜி", "H": "எச்", "I": "ஐ", "J": "ஜே",
    "K": "கே", "L": "எல்", "M": "எம்", "N": "என்", "O": "ஓ",
    "P": "பி", "Q": "க்யூ", "R": "ஆர்", "S": "எஸ்", "T": "டி",
    "U": "யூ", "V": "வி", "W": "டபிள்யூ", "X": "எக்ஸ்", "Y": "வை",
    "Z": "ஜட்",
}

_TAMIL_DIGITS = {
    "0": "சுழியம்", "1": "ஒன்று", "2": "இரண்டு", "3": "மூன்று",
    "4": "நான்கு", "5": "ஐந்து", "6": "ஆறு", "7": "ஏழு",
    "8": "எட்டு", "9": "ஒன்பது",
}

_SPECIAL_CHARS_HI = {
    "@": "एट द रेट", ".": "डॉट", "_": "अंडरस्कोर", "/": "स्लैश",
}

_SPECIAL_CHARS_TA = {
    "@": "அட் தி ரேட்", ".": "டாட்", "_": "அண்டர்ஸ்கோர்", "/": "ஸ்லாஷ்",
}


def expand_id(token: str, lang: str = "hi") -> str:
    """
    Expand an alphanumeric ID character by character.

    PNR B7X92 → "बी सात एक्स नौ दो" (Hindi)
    LN78X42   → "एल एन सात आठ एक्स चार दो"

    Args:
        token: the raw ID string (e.g. "B7X92", "LN78X42")
        lang:  "hi" or "ta"
    """
    if lang == "ta":                                    # 'RX266007-ல' / 'SRN954441ஐ': keep the suffix
        core, suf = split_ta_suffix(token)
        if suf:
            return attach_ta_suffix(expand_id(core, lang), suf)
    letter_map = _EN_LETTER_NAMES_HI if lang == "hi" else _EN_LETTER_NAMES_TA
    digit_map  = _HINDI_DIGITS       if lang == "hi" else _TAMIL_DIGITS
    special    = _SPECIAL_CHARS_HI   if lang == "hi" else _SPECIAL_CHARS_TA

    parts = []
    for ch in token.upper():
        if ch in letter_map:
            parts.append(letter_map[ch])
        elif ch.isdigit():
            parts.append(digit_map.get(ch, ch))
        elif ch in special:
            parts.append(special[ch])
        # else skip (spaces handled by caller)

    return " ".join(parts)


def expand_phone(token: str, lang: str = "hi") -> str:
    """
    Expand a 10-digit phone number digit by digit.
    """
    digits_only = re.sub(r"\D", "", token)
    digit_map = _HINDI_DIGITS if lang == "hi" else _TAMIL_DIGITS
    return " ".join(digit_map.get(d, d) for d in digits_only)


# ---------------------------------------------------------------------------
# Phonemic transliteration of common English loanwords into Devanagari/Tamil
# ---------------------------------------------------------------------------

# Key loanwords that appear in banking/service agent dialogue
# These prevent accent-switching in TTS output (Appendix C rule 2 compliant)
_PHONEME_HI = {
    # Finance
    "loan":         "लोन",
    "emi":          "ईएमआई",
    "approve":      "अप्रूव",
    "approved":     "अप्रूव्ड",
    "credit":       "क्रेडिट",
    "debit":        "डेबिट",
    "bank":         "बैंक",
    "account":      "अकाउंट",
    "balance":      "बैलेंस",
    "payment":      "पेमेंट",
    "transaction":  "ट्रांजेक्शन",
    "transfer":     "ट्रांसफर",
    "interest":     "इंटरेस्ट",
    "penalty":      "पेनल्टी",
    "due":          "ड्यू",
    "amount":       "अमाउंट",
    "upi":          "यूपीआई",
    "neft":         "नेफ्ट",
    "imps":         "आईएमपीएस",
    "rtgs":         "आरटीजीएस",
    "pin":          "पिन",
    "otp":          "ओटीपी",
    # Service
    "contact":      "कॉन्टैक्ट",
    "update":       "अपडेट",
    "issue":        "इश्यू",
    "process":      "प्रोसेस",
    "service":      "सर्विस",
    "customer":     "कस्टमर",
    "support":      "सपोर्ट",
    "status":       "स्टेटस",
    "application":  "एप्लीकेशन",
    "verify":       "वेरीफाई",
    "document":     "डॉक्यूमेंट",
    "upload":       "अपलोड",
    "download":     "डाउनलोड",
    "login":        "लॉगिन",
    "register":     "रजिस्टर",
    "activate":     "एक्टिवेट",
    "mobile":       "मोबाइल",
    "number":       "नंबर",
    "email":        "ईमेल",
    "ticket":       "टिकट",
    "booking":      "बुकिंग",
    "appointment":  "अपॉइंटमेंट",
    "insurance":    "इंश्योरेंस",
    "policy":       "पॉलिसी",
    "premium":      "प्रीमियम",
    "claim":        "क्लेम",
    "delivery":     "डिलीवरी",
    "order":        "ऑर्डर",
    "cancel":       "कैंसल",
    "refund":       "रिफंड",
    "wallet":       "वॉलेट",
    "offer":        "ऑफर",
    "cashback":     "कैशबैक",
    "discount":     "डिस्काउंट",
}

_PHONEME_TA = {
    "loan":         "லோன்",
    "emi":          "இ.எம்.ஐ",
    "approve":      "அப்ரூவ்",
    "approved":     "அப்ரூவ்ட்",
    "credit":       "கிரெடிட்",
    "debit":        "டெபிட்",
    "bank":         "பேங்க்",
    "account":      "அக்கவுண்ட்",
    "balance":      "பேலன்ஸ்",
    "payment":      "பேமெண்ட்",
    "transaction":  "டிரான்ஸாக்ஷன்",
    "transfer":     "டிரான்ஸ்ஃபர்",
    "interest":     "இண்டரெஸ்ட்",
    "penalty":      "பெனால்டி",
    "due":          "டியூ",
    "amount":       "அமவுண்ட்",
    "upi":          "யூ.பி.ஐ",
    "contact":      "கான்டாக்ட்",
    "update":       "அப்டேட்",
    "service":      "சர்வீஸ்",
    "customer":     "கஸ்டமர்",
    "support":      "சப்போர்ட்",
    "status":       "ஸ்டேட்டஸ்",
    "mobile":       "மொபைல்",
    "number":       "நம்பர்",
    "email":        "இமெயில்",
    "ticket":       "டிக்கெட்",
    "booking":      "புக்கிங்",
    "insurance":    "இன்சூரன்ஸ்",
    "policy":       "பாலிசி",
    "premium":      "பிரீமியம்",
    "claim":        "கிளெய்ம்",
    "wallet":       "வாலட்",
    "offer":        "ஆஃபர்",
    "cashback":     "காஷ்பேக்",
    "discount":     "டிஸ்கவுண்ட்",
    "cancel":       "கான்சல்",
    "order":        "ஆர்டர்",
    "delivery":     "டெலிவரி",
}


def phonemicize_en_to_hi(word: str) -> "Optional[str]":
    """
    Convert an English loanword to its Devanagari phonemic form.
    Returns None if the word is not in the phoneme map
    (caller can then decide to keep it in Latin).
    """
    return _PHONEME_HI.get(word.lower())


def phonemicize_en_to_ta(word: str) -> "Optional[str]":
    """
    Convert an English loanword to its Tamil phonemic form.
    Returns None if not in map.
    """
    return _PHONEME_TA.get(word.lower())


# ---------------------------------------------------------------------------
# Time expansion
# ---------------------------------------------------------------------------

_RE_TIME_ANY = re.compile(r"(\d{1,2})(?::(\d{2}))?\s*(AM|PM|am|pm)?")


def _parse_time(token: str):
    m = _RE_TIME_ANY.search(token)
    if not m or (m.group(2) is None and m.group(3) is None):
        return None
    hour, minute, period = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").upper()
    if not period and hour > 12:                       # 18:30 -> 6:30 PM
        hour, period = hour - 12, "PM"
    elif not period and hour == 0:
        hour, period = 12, "AM"
    if hour > 23 or minute > 59:
        return None
    return hour, minute, period


def _period(hour: int, period: str, lang: str) -> str:
    """AM: 4-11 morning, 12/1-3 night; PM: 12-3 afternoon, 4-7 evening, 8-11 night."""
    hi = lang == "hi"
    if period == "AM":
        return ("सुबह" if hi else "காலை") if 4 <= hour <= 11 else ("रात" if hi else "இரவு")
    if period == "PM":
        if hour == 12 or hour < 4:
            return "दोपहर" if hi else "மதியம்"
        if hour < 8:
            return "शाम" if hi else "மாலை"
        return "रात" if hi else "இரவு"
    return ""


def expand_time_ta(token: str) -> str:
    """4:30 PM → "மாலை நான்கு மணி முப்பது நிமிடம்" (Tamil case suffix kept: 10:30 AM-க்கு)"""
    core, suf = split_ta_suffix(token.strip())
    p = _parse_time(core)
    if not p:
        return token
    hour, minute, period = p
    hour_word = _ta_attrib(_ta_int_to_words(hour % 12 or 12))
    res = f"{_period(hour, period, 'ta')} {hour_word} மணி"
    if minute:
        res += f" {_ta_int_to_words(minute)} நிமிடம்"
    return attach_ta_suffix(res.strip(), suf)


def expand_time_hi(token: str) -> str:
    """4:30 PM → "शाम चार बजकर तीस मिनट" ; 10:00 AM → "सुबह दस बजे" """
    p = _parse_time(token)
    if not p:
        return token
    hour, minute, period = p
    hour_word = _hi_int_to_words(hour % 12 or 12)
    res = f"{_period(hour, period, 'hi')} {hour_word} बजे" if minute == 0 else \
          f"{_period(hour, period, 'hi')} {hour_word} बजकर {_hi_int_to_words(minute)} मिनट"
    return res.strip()


# ---------------------------------------------------------------------------
# Text normalisation — Pass 0 (runs before any pipeline pass)
# ---------------------------------------------------------------------------

# 1. Hardcoded Hinglish word fixes (whole-word, case-insensitive)
_WORD_FIXES_HI: dict = {
    "challan": "chalaan",
    "ration":  "raation",
}

# 2. Currency symbol → English spoken name
#    Applied as: ₹1,25,000  →  1,25,000 रुपये
_CURRENCY_NAMES: dict = {
    "₹": "रुपये",
    "$": "dollar",
    "€": "euro",
    "£": "pound",
}

# 3. Symbol → spoken English word
#    Excludes: ? ! (natural speech), / - , (structural/numeric; handled
#    by Pass 1 date/amount expanders)
_SYMBOL_SPOKEN_HI: list = [
    ("@",  "at the rate"),
    ("#",  "hash"),
    ("%",  "percent"),
    ("*",  "star"),
    ("&",  "and"),
    ("+",  "plus"),
    ("=",  "equals"),
    ("_",  "underscore"),
    ("^",  "caret"),
    ("~",  "tilde"),
    ("|",  "pipe"),
    ("\\", "backslash"),
    ("<",  "less than"),
    (">",  "greater than"),
]


def _expand_currency(text: str) -> str:
    """
    ₹1,25,000  →  1,25,000 रुपये
    ₹2.5 lakh  →  2.5 lakh रुपये
    Removes the symbol, appends the currency name after the number.
    """
    for sym, name in _CURRENCY_NAMES.items():
        text = re.sub(
            re.escape(sym) + r"\s*([\d,]+(?:\.\d+)?(?:\s*(?:lakh|crore|thousand|lac|cr|k)\b)?)",
            r"\1 " + name,
            text,
            flags=re.IGNORECASE,
        )
    return text


def _expand_dots_in_ids(text: str) -> str:
    """
    Expand '.' to 'dot' inside alphanumeric tokens (emails, UPI IDs).
    Leaves decimal numbers (2.5, 1.5) and sentence-ending dots untouched.

    Step 1 — email/UPI tokens (anything containing @):
      expand ALL dots regardless of digit/letter context, because
      numeric octets like 112.113.114@ybl are part of an address.
        112.113.114@ybl  →  112 dot 113 dot 114@ybl
        rahul.sharma@oksbi → rahul dot sharma@oksbi
        bijli.bill@ybl   →  bijli dot bill@ybl

    Step 2 — remaining dots:
      letter.letter or letter.digit or digit.letter → 'dot'
      digit.digit                                   → keep (decimal: 2.5, 1.5)
    """
    # Step 1: expand every dot inside tokens that contain @
    def _expand_email(m: re.Match) -> str:
        return m.group(0).replace(".", " dot ")

    text = re.sub(r"[\w.]+@[\w.]+", _expand_email, text)

    # Step 2: expand remaining dot-separated alphanumeric pairs,
    #         but skip digit.digit (decimals)
    def _sub(m: re.Match) -> str:
        left, right = m.group(1), m.group(2)
        if left[-1].isdigit() and right[0].isdigit():
            return m.group(0)   # decimal — leave alone
        return left + " dot " + right

    return re.sub(r"([A-Za-z0-9]+)\.([A-Za-z0-9])", _sub, text)


def normalize_text(text: str, lang: str = "hi") -> str:
    """
    Pass 0: normalise a Hinglish/Tamil-mix notification string before the
    main pipeline passes run.

    Transformations (in order):
      1. Hardcoded word fixes          (challan→chalaan, ration→raation)
      2. "no." / "No." → "नंबर"       (before dot expansion so the dot is consumed)
      3. Dot expansion in IDs/emails   (rahul.sharma → rahul dot sharma)
      4. @ and other symbol expansion  (@ # % * & + = _ ^ ~ | \\ < >)
         NOTE: % is intentionally left out — Pass 1 handles it via expand_amount_hi
      5. ? and ! left as-is            (natural speech punctuation)
      6. ₹ / $ / € left as-is         (Pass 1 handles via _RE_RUPEE_AMOUNT + expand_amount_hi)
      7. / - , left as-is              (Pass 1 date/amount expanders handle them)
    """
    # 1. Word fixes (whole-word, case-insensitive)
    # Join Aadhaar-format digit groups: "7845 2316 9900" -> "784523169900"
    # so they are caught by _RE_ALPHANUMERIC_ID and expanded digit-by-digit.
    text = re.sub(r"\b(\d{4})\s+(\d{4})\s+(\d{4})\b", r"\1\2\3", text)
    # Also handle 16-digit card number "DDDD DDDD DDDD DDDD"
    text = re.sub(r"\b(\d{4})\s+(\d{4})\s+(\d{4})\s+(\d{4})\b", r"\1\2\3\4", text)

    fixes = _WORD_FIXES_HI if lang == 'hi' else {}
    for src, tgt in fixes.items():
        text = re.sub(r"\b" + re.escape(src) + r"\b", tgt, text, flags=re.IGNORECASE)

    # 2. "no." / "No." abbreviation → नंबर  (must run before dot-expansion)
    # Handle both ASCII period (no.) and Devanagari danda (no।)
    if lang == "hi":
        text = re.sub(r"\bno[\.।]\s*", "नंबर ", text, flags=re.IGNORECASE)
    else:
        text = re.sub(r"\bno[\.।]\s*", "Number ", text, flags=re.IGNORECASE)

    # 3. Dots inside IDs/emails
    text = _expand_dots_in_ids(text)

    # 4. Symbols → spoken words
    #    NOTE: % excluded — Pass 1's expand_amount_hi already handles "8.5%"
    #          ₹/$/€ excluded — Pass 1's _RE_RUPEE_AMOUNT must see the ₹ intact
    _SYMBOLS_PASS0 = [(s, w) for s, w in _SYMBOL_SPOKEN_HI if s not in ("%",)]
    for sym, spoken in _SYMBOLS_PASS0:
        text = text.replace(sym, f" {spoken} ")

    # Collapse extra whitespace introduced by substitutions
    text = re.sub(r"  +", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Category detection (for data generation sampling)
# ---------------------------------------------------------------------------

CATEGORY_PATTERNS = {
    "AMOUNT": [_RE_RUPEE_AMOUNT],
    "DATE":   [_RE_DATE],
    "ID":     [_RE_ALPHANUMERIC_ID, _RE_UPI_REF],
    "PHONE":  [_RE_PHONE],
    "TIME":   [_RE_TIME],
}


def detect_categories(text: str) -> list:
    """
    Returns a list of categories present in text.
    e.g. "₹2.5 cr" → ["AMOUNT"]
    """
    found = []
    for cat, patterns in CATEGORY_PATTERNS.items():
        for pat in patterns:
            if pat.search(text):
                found.append(cat)
                break
    return found


# ---------------------------------------------------------------------------
# Tamil case suffixes on Latin / digit tokens  (ATM-ல, ID-ஐ, RX266007-ல, 21/12/2026ல், ₹500-க்கு)
# ---------------------------------------------------------------------------

_RE_TA_CHAR = re.compile(r"[஀-௿]")


def split_ta_suffix(token: str):
    """'ATM-ல' -> ('ATM', 'ல') ; 'SRN954441ஐ' -> ('SRN954441', 'ஐ') ; 'பணம்' / 'ATM' -> (token, '').
    Only splits when the token starts with a non-Tamil character and ends in Tamil letters."""
    if not token or _RE_TA_CHAR.match(token[0]):
        return token, ""
    m = re.match(r"^(.*?[^஀-௿\-])-?([஀-௿][஀-௿]*)$", token)
    if not m:
        return token, ""
    return m.group(1), m.group(2)


_TA_LOC = {"ல", "ல்", "இல்", "ில்", "லே", "ல்ல", "யில்"}
_TA_DAT = {"க்கு", "கு", "உக்கு", "ுக்கு", "க்க", "ுக்க"}
_TA_ACC = {"ஐ", "ை", "யை"}
# Number words ending in ம்: ஆயிரம் -> ஆயிரத்தில் (NOT ஆயிரம்மில்; the doubling rule is only for letter names like எம்)
_TA_NUM_WORDS_M = ("ஆயிரம்", "லட்சம்", "சுழியம்", "நிமிடம்", "சதவீதம்")


def attach_ta_suffix(spoken: str, suf: str) -> str:
    """Join a Tamil case suffix to the last spoken word with the usual sandhi:
       ஏ எம் + ல  -> ஏ எம்மில்     (consonant+pulli-final: doubled consonant)
       ஐ டி + ல   -> ஐ டியில்      (vowel-final: ய glide)
       ஆயிரம் + ல -> ஆயிரத்தில்    சுழியம் + ல -> சுழியத்தில்    (number words ending ம்)
       இரண்டு + ல -> இரண்டில்      (u-final)
       ஐ டி + க்கு -> ஐ டிக்கு   ஏ எம் + க்கு -> ஏ எம்முக்கு   ஆயிரம் + க்கு -> ஆயிரத்துக்கு
       ரூபாய் + க்கு -> ரூபாய்க்கு   ரூபாய் + ல -> ரூபாயில்
    Any other suffix is glued on as written."""
    if not suf:
        return spoken
    kind = "loc" if suf in _TA_LOC else "dat" if suf in _TA_DAT else "acc" if suf in _TA_ACC else None
    if kind is None or not spoken:
        return spoken + suf
    if spoken.endswith(_TA_NUM_WORDS_M):                     # ஆயிரம் -> ஆயிரத்தில்
        stem = spoken[:-2] + "த்த"
        return stem + {"loc": "ில்", "dat": "ுக்கு", "acc": "ை"}[kind]
    last = spoken[-1]
    if spoken.endswith("ய்"):                                # ரூபாய்
        return spoken + "க்கு" if kind == "dat" else spoken[:-1] + {"loc": "ில்", "acc": "ை"}[kind]
    if last == "்" and len(spoken) >= 2:                     # எம் -> எம்மில் / எம்முக்கு / எம்மை
        cons = spoken[-2]
        return spoken + cons + {"loc": "ில்", "dat": "ுக்கு", "acc": "ை"}[kind]
    if last == "ு":                                          # இரண்டு -> இரண்டில் / இரண்டுக்கு / இரண்டை
        return spoken + "க்கு" if kind == "dat" else spoken[:-1] + {"loc": "ில்", "acc": "ை"}[kind]
    return spoken + {"loc": "யில்", "dat": "க்கு", "acc": "யை"}[kind]   # டி -> டியில் / டிக்கு / டியை


# ---------------------------------------------------------------------------
# Num tokens (counts, decimals, ranges, ordinals, glued units)
# ---------------------------------------------------------------------------

_HI_ORDINALS = {1: "पहला", 2: "दूसरा", 3: "तीसरा", 4: "चौथा", 6: "छठा"}
_UNIT_WORDS = {
    "kg":  ("किलो", "கிலோ"),            "gm": ("ग्राम", "கிராம்"),       "g": ("ग्राम", "கிராம்"),
    "mg":  ("मिलीग्राम", "மில்லிகிராம்"),  "km": ("किलोमीटर", "கிலோமீட்டர்"),
    "cm":  ("सेंटीमीटर", "சென்டிமீட்டர்"), "mm": ("मिलीमीटर", "மில்லிமீட்டர்"),
    "ml":  ("मिलीलीटर", "மில்லிலிட்டர்"),  "ltr": ("लीटर", "லிட்டர்"), "l": ("लीटर", "லிட்டர்"),
    "kmph": ("किलोमीटर प्रति घंटा", "கிலோமீட்டர் வேகம்"),
    "°c":  ("डिग्री सेल्सियस", "டிகிரி செல்சியஸ்"), "°f": ("डिग्री फ़ारेनहाइट", "டிகிரி ஃபாரன்ஹீட்"),
    "gb":  ("जी बी", "ஜி பி"), "mb": ("एम बी", "எம் பி"), "kb": ("के बी", "கே பி"), "tb": ("टी बी", "டி பி"),
}
_RE_GLUED = re.compile(r"^(\d+(?:\.\d+)?)\s*(°[cCfF]|[a-zA-Z]{1,4})$")


def _hi_decimal(core: str) -> str:
    a, b = core.split(".", 1)
    return _hi_int_to_words(int(a or 0)) + " दशमलव " + " ".join(_HINDI_DIGITS[d] for d in b)


def expand_num_hi(token: str) -> str:
    """Num token -> Hindi words.  3 -> तीन · 2-3 -> दो से तीन · 8.5 -> आठ दशमलव पाँच · 25,500 -> पच्चीस हज़ार पाँच सौ ·
    3rd -> तीसरा · 500mg -> पाँच सौ मिलीग्राम · 12% -> बारह प्रतिशत."""
    t = token.strip()
    pct = t.endswith("%")
    core = t.rstrip("%").replace(",", "")
    words = None
    m_range = re.fullmatch(r"(\d{1,6})-(\d{1,6})", core)
    m_ord = re.fullmatch(r"(\d+)(st|nd|rd|th)", core, re.IGNORECASE)
    m_glue = _RE_GLUED.match(core)
    if m_range:
        words = f"{_hi_int_to_words(int(m_range.group(1)))} से {_hi_int_to_words(int(m_range.group(2)))}"
    elif m_ord:
        n = int(m_ord.group(1))
        words = _HI_ORDINALS.get(n, _hi_int_to_words(n) + "वाँ")
    elif re.fullmatch(r"\d*\.\d+", core):
        words = _hi_decimal(core)
    elif m_glue and m_glue.group(2).lower() in _UNIT_WORDS:
        num = m_glue.group(1)
        words = (_hi_decimal(num) if "." in num else _hi_int_to_words(int(num))) + " " + _UNIT_WORDS[m_glue.group(2).lower()][0]
    else:
        digits = re.sub(r"[^\d]", "", core)
        if digits:
            words = _hi_int_to_words(int(digits))
    if words is None:
        return token
    return words + (" प्रतिशत" if pct else "")


def expand_num_ta(token: str) -> str:
    """Num token -> Tamil words: decimals with the point (8.5 -> எட்டு புள்ளி ஐந்து), trailing % spoken (சதவீதம்),
    and a trailing Tamil case suffix kept (3-ல -> மூன்றில்)."""
    core, suf = split_ta_suffix(token.strip())
    pct = core.endswith("%")
    core = core.rstrip("%").replace(",", "")
    dec = re.fullmatch(r"(\d+)\.(\d+)", core)
    m_glue = _RE_GLUED.match(core)
    m_ord = re.fullmatch(r"(\d+)(st|nd|rd|th)", core, re.IGNORECASE)
    if dec:
        words = (_ta_int_to_words(int(dec.group(1))) + " புள்ளி "
                 + " ".join(_TAMIL_DIGITS[d] for d in dec.group(2)))
    elif m_ord:
        words = _ta_ordinal(int(m_ord.group(1)))
    elif m_glue and m_glue.group(2).lower() in _UNIT_WORDS:
        num = m_glue.group(1)
        words = expand_num_ta(num) + " " + _UNIT_WORDS[m_glue.group(2).lower()][1]
    else:
        words = _expand_num_ta_core(core)
    if pct:
        words += " சதவீதம்"
    return attach_ta_suffix(words, suf)


def _expand_num_ta_core(token: str) -> str:
    """
    Expand a count token (Num class) to Tamil words.

    Examples:
      "10"   → "பத்து"
      "3"    → "மூன்று"
      "3-4"  → "மூன்று முதல் நான்கு"   (range)
    """
    t, suf = split_ta_suffix(token.strip())            # '3-ல' -> ('3', 'ல')
    m_range = re.match(r"^(\d{1,6})-(\d{1,6})$", t)
    if m_range:
        lo   = _ta_int_to_words(int(m_range.group(1)))
        hi_w = _ta_int_to_words(int(m_range.group(2)))
        return attach_ta_suffix(f"{lo} முதல் {hi_w}", suf)
    digits = re.sub(r"[^\d]", "", t)
    if digits:
        return attach_ta_suffix(_ta_int_to_words(int(digits)), suf)
    return token


# ---------------------------------------------------------------------------
# Currency words written out ('500 rupaye', 'Rs', 'ரூபாய்')
# ---------------------------------------------------------------------------

_CURRENCY_WORDS = {"rupaye", "rupaiye", "rupay", "rupaya", "rupiya", "rupiye", "rupees", "rupee", "rs", "inr",
                   "ரூபாய்", "ரூ", "rupai", "rubai"}
_PUNCT = '.,!?;:\'"()'


def hindi_currency_word(token: str):
    """'rupaye' / 'rupees' / 'Rs' -> रुपये (not रुपियों / रस); else None."""
    return "रुपये" if token.strip(_PUNCT).lower() in _CURRENCY_WORDS else None


def tamil_currency_word(token: str):
    """'rupees' / 'Rs' / 'ரூபாய்' (with case suffix) -> ரூபாய் (+ suffix, punctuation kept); else None."""
    core = token.strip(_PUNCT)
    if not core:
        return None
    base, suf = split_ta_suffix(core)
    if base.lower() not in _CURRENCY_WORDS:
        return None
    lead = token[:len(token) - len(token.lstrip(_PUNCT))]
    tail = token[len(token.rstrip(_PUNCT)):]
    return lead + attach_ta_suffix("ரூபாய்", suf) + tail


def is_amount_lookahead(token: str) -> bool:
    """True when the next token is a currency word ('482913 rupaye' -> the number is an Amount)."""
    core = split_ta_suffix(token.strip(_PUNCT))[0]
    return core.lower() in _CURRENCY_WORDS
