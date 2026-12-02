"""
gold_rules.py   (next to the gold scripts)
===================================================================
Small, explicit, reviewable rules used by create_gold_labels_finetuned_v3/v4.py and the labeller data build.
Pure Python (no model / torch), so it can be unit-tested.

  TYPOS              chat typos fixed BEFORE labelling            pls -> please, glti -> galti
  OVERRIDES          tiny Roman -> Devanagari table (H tokens)    darr -> डर, nhi -> नहीं ...
  preprocess_percent "3%" -> "3 percent" (normalize_text drops the %)
  post_token         'percent' / 'min' after a digit -> प्रतिशत / मिनट (Tamil: சதவீதம் / நிமிடம்)
  preprocess_units   '10kg' -> '10 kg' (the unit word is then read by post_token)
  Lexicon            English dictionary + frequent lowercase corpus words (tells words from abbreviations)
  force_abbrev       ALL-CAPS tokens that are abbreviations are Abbrev whatever the labeller said
  apply_ambig_rules  me / to / do / hi / par / mat / tab / jab / din / lag / ban : E-vs-H from context
"""
import collections, re

PUNCT = '.,!?;:\'"()'


def _w(tok: str) -> str:
    return tok.strip(PUNCT).lower()


# ── 1. typos ------------------------------------------------------------------
TYPOS = {"pls": "please", "plz": "please", "plzz": "please", "glti": "galti", "tiket": "ticket"}


def apply_typos(sentence: str) -> str:
    out = []
    for tok in sentence.split():
        core = tok.strip(PUNCT)
        fix = TYPOS.get(core.lower())
        out.append(tok.replace(core, fix) if fix else tok)
    return " ".join(out)


# ── 2. tiny override table (H tokens only) -------------------------------------
# Every entry is a hard-coded decision: keep this list SHORT. Words that corpus counts / context /
# variants already get right must not be added.
OVERRIDES = {
    "darr": "डर",     # CT2 cannot tell ड from द (dar = दर); doubled r in chat is डर
    "nhi":  "नहीं",   # vowel-less chat spelling
    "pr":   "पर",     # vowel-less chat spelling
    "kr":   "कर",     # vowel-less chat spelling (also CT2's own pick; kept as a guard)
    "toh":  "तो",     # CT2 gives तोह when the corpus is thin
    "waha": "वहाँ",   # CT2 gives वह; in chat 'waha' is the place word (server gold_rules 2026-12-02)
    "aajao": "आ जाओ",  # CT2 glues it to आजाओ (server gold_rules 2026-12-02)
    "aajaao": "आ जाओ",
    "kal":  "कल",     # the context stage flipped "kal se" to काल (Wikipedia bias) (server gold_rules 2026-12-02)
}


# Stage-1 DEFAULT readings (not overrides): the word stays in the candidate list, so the context stage can
# still move away from it. 'kam' is typed for कम ("less") far more often than for काम, which people spell 'kaam'.
DEFAULTS = {"kam": "कम",
            "bata": "बता",    # "tell"; counts cannot separate it from बेटा (server gold_rules 2026-12-02)
            "patta": "पत्ता"}  # beam-1 पट्टा vs पत्ता too close for the ratio rule (server gold_rules 2026-12-02)

# Gender/number-agreement words: the right form depends on the FOLLOWING noun (की तरफ, पहले वाला point),
# never on the word before them, so the context stage may use only the next word for these.
NEXT_ONLY = {"ka", "ke", "ki", "wala", "wale", "wali", "vala", "vale", "vali"}


# ── 3. percent / minutes / units -------------------------------------------------
_RE_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def preprocess_percent(sentence: str) -> str:
    return _RE_PCT.sub(r"\1 percent", sentence)


_UNITS = ("kmph", "kg", "km", "cm", "mm", "mg", "ml", "gm", "ltr")
_RE_UNIT = re.compile(r"\b(\d+(?:\.\d+)?)(" + "|".join(_UNITS) + r")\b", re.IGNORECASE)


def preprocess_units(sentence: str) -> str:
    """'10kg' -> '10 kg', '2.5km' -> '2.5 km' (GB/MB stay glued: the labeller reads them as one Num/ID token)."""
    return _RE_UNIT.sub(r"\1 \2", sentence)


_WORDS = {"percent": {"hi": "प्रतिशत", "ta": "சதவீதம்"},
          "min":     {"hi": "मिनट",    "ta": "நிமிடம்"},
          "mins":    {"hi": "मिनट",    "ta": "நிமிடம்"},
          "kg":      {"hi": "किलो",     "ta": "கிலோ"},
          "gm":      {"hi": "ग्राम",    "ta": "கிராம்"},
          "mg":      {"hi": "मिलीग्राम", "ta": "மில்லிகிராம்"},
          "km":      {"hi": "किलोमीटर", "ta": "கிலோமீட்டர்"},
          "kmph":    {"hi": "किलोमीटर प्रति घंटा", "ta": "கிலோமீட்டர் வேகம்"},
          "cm":      {"hi": "सेंटीमीटर", "ta": "சென்டிமீட்டர்"},
          "mm":      {"hi": "मिलीमीटर", "ta": "மில்லிமீட்டர்"},
          "ml":      {"hi": "मिलीलीटर", "ta": "மில்லிலிட்டர்"},
          "ltr":     {"hi": "लीटर",     "ta": "லிட்டர்"}}


def post_token(token: str, prev_token: str, lang: str):
    """Replacement for `token` (punctuation and a Tamil suffix re-attached) or None. Only fires right after a number."""
    core = token.strip(PUNCT)
    suf = ""
    if lang == "ta":
        from rime.part3_reader.labeller.utils import split_ta_suffix
        core, suf = split_ta_suffix(core)
    key = core.lower()
    if key in _WORDS and any(c.isdigit() for c in prev_token):
        word = _WORDS[key][lang]
        if suf:
            from rime.part3_reader.labeller.utils import attach_ta_suffix
            word = attach_ta_suffix(word, suf)
        stripped = token.strip(PUNCT)
        return token.replace(stripped, word)
    return None


# ── 4. abbreviations ---------------------------------------------------------------
class Lexicon:
    """Ordinary words, so an ALL-CAPS token can be told apart from an abbreviation without a word list per case:
         * an English dictionary (lookup_tables/english_words.txt), and
         * lowercase tokens that occur >= MIN_LOWER times in the corpus ('aap', 'chal', 'lab', 'ok' typed in caps are words).
       LAB / AAP / CHAL are words; POS / CVV / QR / IFSC / PMAY are neither -> abbreviations."""
    MIN_LOWER = 25

    def __init__(self, english_path=None, corpus_paths=()):
        import json, os
        self.english = set()
        self.lower = collections.Counter()
        if english_path and os.path.exists(english_path):
            with open(english_path, encoding="utf-8") as f:
                self.english = {w.strip() for w in f if w.strip()}
        for p in corpus_paths:
            if not p or not os.path.exists(p):
                continue
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    for tok in (r.get("text") or r.get("messy") or "").split():
                        c = tok.strip(PUNCT)
                        if c.isalpha() and c.islower():
                            self.lower[c] += 1

    def is_word(self, w: str) -> bool:
        return w in self.english or self.lower[w] >= self.MIN_LOWER


def force_abbrev(token: str, lang: str, abbrev_map: dict, lex: "Lexicon" = None) -> bool:
    """ALL-CAPS token (optionally Tamil 'ATM-ல') that is an abbreviation:
       in the abbreviation table, or (with a Lexicon) 2-4 capital letters, not one repeated letter (XXXX mask),
       and not an ordinary word (OK / NO / URGENT typed in capitals are words)."""
    t = token.strip(PUNCT)
    if lang == "ta":
        m = re.match(r"^([A-Z0-9]{2,})-?([^\x00-\x7f].*)$", t)
        if m:
            t = m.group(1)
    if len(t) < 2 or t != t.upper():
        return False
    if t in abbrev_map:
        return True
    return (lex is not None and re.fullmatch(r"[A-Z]{2,4}", t) is not None and len(set(t)) > 1
            and not lex.is_word(t.lower()))


def abbrev_guard_ok(key: str) -> bool:
    """An Abbrev label is trusted only for ALL-CAPS (or digit) keys; 'min', 'Rs', 'Dr' are not abbreviations."""
    return key == key.upper()


# ── 5. ambiguous words: English or Hindi? -------------------------------------------
AMBIG = {"me", "to", "do", "hi", "par", "mat", "tab", "jab", "din", "lag", "ban"}

_ME_E = {"give", "tell", "call", "let", "show", "send", "text", "remind", "help", "contact", "email",
         "ask", "meet", "get", "bring", "lend", "teach", "hit", "love", "like", "hate", "thank", "excuse"}
_TO_E = {"want", "wants", "wanted", "need", "needs", "how", "going", "have", "has", "had", "able", "try",
         "trying", "like", "used", "got", "ready", "way", "time", "back", "up"}
_TO_NEXT_E = {"be", "the", "a", "an", "my", "your", "his", "her", "our", "their"}
_DO_PREV_E = {"to", "please", "can", "will", "would", "should", "must", "let's", "lets", "dont", "don't",
              "not", "didn't", "does", "did", "you"}
_DO_NEXT_E = {"not", "it", "this", "that", "the", "a", "an", "you", "some", "any", "so", "my", "your",
              "the", "all", "what", "something"}
_PAR_E = {"at", "below", "above", "under", "over", "on"}          # "at par"
_MAT_E = {"yoga", "floor", "door", "bath", "mouse", "welcome", "exercise", "car", "place", "prayer"}
_TAB_E = {"new", "browser", "open", "close", "chrome", "a", "the", "this", "that", "next", "another", "each"}
_TAB_NEXT_E = {"mein", "me", "pe", "par", "bar"}
_JAB_PREV_E = {"flu", "covid", "booster", "vaccine", "tetanus"}
_JAB_NEXT_E = {"lagaya", "laga", "lagwaya", "lagwa"}
_DIN_E = {"the", "a", "loud", "constant", "such"}
_LAG_H = {"raha", "rahi", "rahe", "sakta", "sakti", "gaya", "gayi", "gaye", "gya", "gye", "jata", "jati",
          "jayega", "jayegi", "payega", "paya", "lagi"}
_BAN_H = {"gaya", "gayi", "gaye", "gya", "gye", "jayega", "jayegi", "jata", "jati", "jaata", "raha", "rahi",
          "rahe", "sakta", "sakti", "chuka", "chuki"}
_BAN_E = {"a", "the", "ip", "permanent", "account", "temporary"}


def _rule(word, tok, prev, nxt, i):
    """'E', 'H' or None (= keep the labeller's label)."""
    if word == "me":
        return "E" if prev in _ME_E else "H"
    if word == "to":
        return "E" if (prev in _TO_E or nxt in _TO_NEXT_E) else "H"
    if word == "do":
        return "E" if (prev in _DO_PREV_E or nxt in _DO_NEXT_E) else "H"
    if word == "hi":
        core = tok.strip(PUNCT)
        return "E" if (i == 0 and (core[:1].isupper() or tok[-1:] in ",!")) else "H"
    if word == "par":
        return "E" if prev in _PAR_E else "H"
    if word == "mat":
        return "E" if prev in _MAT_E else "H"
    if word == "tab":
        return "E" if (prev in _TAB_E or nxt in _TAB_NEXT_E) else "H"
    if word == "jab":
        if prev in _JAB_PREV_E or (prev == "ne" and nxt in _JAB_NEXT_E):
            return "E"
        return "H"
    if word == "din":
        return "E" if prev in _DIN_E else "H"
    if word == "lag":
        return "H" if nxt in _LAG_H else "E"
    if word == "ban":
        if nxt in _BAN_H:
            return "H"
        if prev in _BAN_E:
            return "E"
        return None
    return None


def apply_ambig_rules(tokens: list, labels: list):
    """Re-decide E-vs-H for AMBIG words, but only in a Hinglish sentence.

    Gate: the sentence must contain Hindi evidence = a non-ambiguous token labelled H or T.
    An all-English sentence keeps the labeller's labels (so 'Do not call me' stays English).
    Only tokens currently labelled E / H / Name are touched.
    Returns (new_labels, notes).
    """
    labels = list(labels)
    notes = []
    evidence = any(l in ("H", "T") and _w(t) not in AMBIG for t, l in zip(tokens, labels))
    if not evidence:
        return labels, notes
    for i, (tok, lab) in enumerate(zip(tokens, labels)):
        w = _w(tok)
        if w not in AMBIG or lab not in ("E", "H", "Name"):
            continue
        # context words: ignore a neighbour across phrase-ending punctuation
        prev = _w(tokens[i - 1]) if i > 0 and tokens[i - 1][-1:] not in ",.!?;:" else ""
        nxt = _w(tokens[i + 1]) if i + 1 < len(tokens) and tok[-1:] not in ",.!?;:" else ""
        new = _rule(w, tok, prev, nxt, i)
        if new and new != lab:
            notes.append(f"{tok}: {lab}->{new}")
            labels[i] = new
    return labels, notes
