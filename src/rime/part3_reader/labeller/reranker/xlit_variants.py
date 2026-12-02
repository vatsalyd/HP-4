"""
xlit_variants.py   (place in /home/cse/hp4/reranker/)
=====================================================
Spelling-variant fallback for Romanized words whose transliteration is not a real Hindi word
(e.g. 'darr' -> दर्र, which never appears in the corpus; the right answer डर is not in the N-best).

Chat spellings stretch words: darr, plzzz, kyaaa, sooo. Writing the letter twice is emphasis or
habit, not a different word. So when stage 1 lands on a RARE word, we also transliterate a few
collapsed spellings and accept one only if it gives a clearly more common word.

Variants (all generic, no word list):
  * collapse identical consecutive CONSONANTS      darr -> dar,  hmmm -> hm
  * collapse any run of 3+ identical letters to 2  kyaaaa -> kyaa,  soooo -> soo
  * both of the above combined

Safe by construction: a variant is only tried when the original pick is rare (count < RARE),
and only accepted when its pick is common (>= ACCEPT_MIN) and >= ACCEPT_RATIO x the original's
count. Legitimate doubles (accha, mitti, patta) never reach this code: their pick is common.

Usage in the H-token path (xlit_pick = a function  roman -> stage-1 Devanagari pick):
    from reranker.xlit_variants import best_variant
    word = xlit_pick(t)
    word = best_variant(t, word, xlit_pick, count_fn=unigram_rerank.count)
"""
import re

RARE = 30             # original pick below this count is "suspicious"
ACCEPT_MIN = 300      # variant pick must be at least this common ...
ACCEPT_RATIO = 20.0   # ... and this many times more common than the original pick

_VOWELS = set("aeiou")
_RUN3 = re.compile(r"(.)\1{2,}")


def _collapse_cons(w: str) -> str:
    out = []
    for ch in w:
        if out and ch == out[-1] and ch not in _VOWELS and ch.isalpha():
            continue
        out.append(ch)
    return "".join(out)


def _collapse_runs(w: str) -> str:
    return _RUN3.sub(lambda m: m.group(1) * 2, w)


def variants(roman: str) -> list:
    """Collapsed spellings of `roman` (lowercase), excluding the original; order = least change first."""
    w = roman.lower()
    cands = [_collapse_runs(w), _collapse_cons(w), _collapse_cons(_collapse_runs(w))]
    out, seen = [], {w}
    for c in cands:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def best_variant(roman: str, pick: str, xlit_pick, count_fn) -> str:
    """Return `pick`, or the pick of a collapsed spelling when `pick` is rare and the variant is clearly better."""
    c0 = count_fn(pick)
    if c0 >= RARE:
        return pick
    best, best_c = pick, c0
    for v in variants(roman):
        p = xlit_pick(v)
        c = count_fn(p)
        if c >= ACCEPT_MIN and c >= ACCEPT_RATIO * max(c0, 1) and c > best_c:
            best, best_c = p, c
    return best
