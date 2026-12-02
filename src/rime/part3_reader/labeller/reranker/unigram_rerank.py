"""
Idea C - Word-frequency reranking for Hindi xlit N-best.   (place in /home/cse/hp4/reranker/)

Only overrides beam-1 when the best-frequency hypothesis is at least
RATIO times more frequent. This prevents spurious overrides on short
common words where CT2 beam-1 is already correct.

Danda fix: the table hi_unigram.pkl was built with a regex that treats the danda
(U+0964) as part of a word, so it holds separate entries such as 'है' and 'है।'.
CT2 often emits 'X।' hypotheses. We therefore
  * strip a trailing danda from every hypothesis (and de-duplicate), and
  * count a word as freq[w] + freq[w + '।'].
No rebuild of the table is needed.
"""
import os, pickle, unicodedata

_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hi_unigram.pkl")
# R=15 since 2026-12-02: measured on the fine-tuned IndicXlit (ct2_ft_v1) it is >= R=5 on every probe and fixes
# 'ham' -> हम (हैं is ~4x more frequent, so R=5 switched to it). R=5 was tuned for the older model.
_RATIO = float(os.environ.get("HP4_R", "15.0"))                    # ratio for the DEFAULT pick (env HP4_R = variant)
_RATIO_ALT = float(os.environ.get("HP4_R_ALT", str(_RATIO)))       # optional alternative pick for the context stage
                                                                   # (rerank_both); equal to _RATIO = off
_DANDA = "।"
MAX_UNIQUE = None     # keep only the first K distinct hypotheses (None = all). Set from threshold_probe --sweep.
EDIT_FILTER = True    # drop hypotheses that are beam-1 with whole letters cut off / added (see letter_edit)
_freq: dict = None


def _load() -> dict:
    """Unigram counts. Preferred source: the mixed (wiki + subtitles) table that the bigram stage
    already loads, so there is ONE table in memory and no danda entries. Fallback: hi_unigram.pkl."""
    global _freq
    if _freq is None:
        try:
            from reranker import bigram_rerank as _br
            _freq = _br._load()["uni"]
        except Exception:
            with open(_MODEL_PATH, "rb") as f:
                _freq = pickle.load(f)
    return _freq


def count(word: str) -> int:
    """Corpus count of a (danda-free) word, merging the 'word।' entry."""
    f = _load()
    return f.get(word, 0) + f.get(word + _DANDA, 0)


def _canon(w: str) -> str:
    """Spelling-only normalisation used by the truncation filter: य+े (ये) and ए are the same sound, so
    आयेगा and आएगा compare equal. Only used for comparison; the word that is returned is never changed."""
    return w.replace("ये", "ए")


def letter_edit(a: str, b: str) -> bool:
    """True when one word is the other with whole LETTERS cut off or added (a contiguous substring whose
    extra part contains a consonant/vowel letter). Matra / virama / nasal-only differences do not count.
        लेकर vs कर (le dropped), आएगा vs आए (ga dropped), लो vs लोक (k added)  -> True
        गा vs ग (matra), हम् vs हम (virama), हैं vs है (nasal)                  -> False
    A wide CT2 beam emits such truncations ('lekar' -> कर); being very frequent words they win the
    frequency vote and silently replace the right answer."""
    a, b = _canon(a), _canon(b)          # आयेगा vs आए: ये == ए, so 'आए' is a cut-off 'आएगा'
    if a == b:
        return False
    s, l = (a, b) if len(a) < len(b) else (b, a)
    i = l.find(s)
    if i < 0:
        return False
    extra = l[:i] + l[i + len(s):]
    return any(unicodedata.category(c) == "Lo" for c in extra)


def prep(hypotheses: list) -> list:
    """Drop <unk> hypotheses, strip trailing danda, de-duplicate (order kept)."""
    out, seen = [], set()
    for h in hypotheses:
        if "<unk>" in h:
            continue
        h = h.rstrip(_DANDA).strip()
        if h and h not in seen:
            seen.add(h)
            out.append(h)
    if MAX_UNIQUE:
        out = out[:MAX_UNIQUE]
    if EDIT_FILTER and out and count(out[0]) > 0:
        out = [h for i, h in enumerate(out) if i == 0 or not letter_edit(h, out[0])]
    return out


def rerank_both(hypotheses: list):
    """(pick at _RATIO, pick at _RATIO_ALT). The first is the default; when the two differ, the caller lets
    the context stage choose between them (hi_xlit.HiXlit.get puts both in the candidate list)."""
    return rerank(hypotheses), rerank(hypotheses, ratio=_RATIO_ALT)


def rerank(hypotheses: list, ratio: float | None = None) -> str:
    """
    hypotheses - CT2 N-best Devanagari strings, best-first.
    Returns the best hypothesis (danda-free), only overriding beam-1 when a
    corpus word is at least `ratio` (default _RATIO) times more frequent.
    """
    if ratio is None:
        ratio = _RATIO
    if not hypotheses:
        return ""
    clean = prep(hypotheses)
    if not clean:
        return hypotheses[0].rstrip(_DANDA)
    if len(clean) == 1:
        return clean[0]

    scored = [(count(h), h) for h in clean]
    best_count, best_hyp = max(scored, key=lambda x: x[0])

    # nothing in corpus -> trust beam-1
    if best_count == 0:
        return clean[0]

    # beam-1 is already the most frequent -> keep it
    if best_hyp == clean[0]:
        return clean[0]

    beam1_count = count(clean[0])

    # beam-1 unknown -> any corpus word wins
    if beam1_count == 0:
        return best_hyp

    # only override if significantly more frequent
    if best_count >= ratio * beam1_count:
        return best_hyp

    return clean[0]
