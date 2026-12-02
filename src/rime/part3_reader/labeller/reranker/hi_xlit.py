"""
hi_xlit.py   (place in /home/cse/hp4/reranker/)
================================================
Hindi transliteration engine used by the gold script. One place for the whole chain:

  CT2 N-best (beam 10: taki/bad/toh/kr/darr-type words are only in the 6th-10th hypotheses)
    -> stage 1  unigram rerank        (unigram_rerank.rerank, mixed wiki+subtitles counts, danda merged)
    -> variants rare pick? retry collapsed spellings   (xlit_variants)
    -> stage 2  context rerank        (bigram_rerank.pick, margin) using the NEIGHBOURING Hindi words

  eng = HiXlit(ctranslate2.Translator(...), overrides={"darr": "डर", ...})
  eng.prefetch(words)                           # one batched CT2 call for a whole sentence
  picks, notes = resolve(tokens, labels, eng)   # {token_index: devanagari}, [human-readable context flips]
"""
import re

from reranker import unigram_rerank as ur
from reranker import bigram_rerank as br
from reranker import xlit_variants as xv

STRIP = '.,!?;\'"()'
_BREAK = ".,!?;:"                      # punctuation that ends a phrase: no context across it
_DEV = re.compile(r"[ऀ-ॿ]")


def _plain(w: str) -> str:
    return w.replace("\u093c", "").replace("\u0901", "\u0902")


def _key(word: str) -> str:
    return word.strip(STRIP).lower()


class HiXlit:
    def __init__(self, translator, overrides: dict | None = None, use_variants: bool = True, beam: int = 10,
                 defaults: dict | None = None):
        self.tr = translator
        self.ov = {k.lower(): v for k, v in (overrides or {}).items()}
        self.use_variants = use_variants
        self.defaults = {k.lower(): v for k, v in (defaults or {}).items()}
        self.beam = beam
        self._hyps: dict = {}      # roman (lower) -> list of raw CT2 hypotheses
        self._final: dict = {}     # roman (lower) -> (stage-1/variant pick, candidate shortlist)

    # ---- CT2 ----------------------------------------------------------------
    def _fetch(self, words) -> None:
        need = [w for w in dict.fromkeys(words) if w and w not in self._hyps and w not in self.ov]
        if not need:
            return
        res = self.tr.translate_batch([["__hi__", *list(w)] for w in need],
                                      beam_size=self.beam, num_hypotheses=self.beam)
        for w, r in zip(need, res):
            self._hyps[w] = ["".join(h) for h in r.hypotheses]

    def prefetch(self, words) -> None:
        """Batch CT2 for every word of a sentence (and, in a second batch, the variants of rare picks)."""
        ws = [k for k in (_key(w) for w in words) if k]
        self._fetch(ws)
        if self.use_variants:
            vs = []
            for w in ws:
                if w in self.ov or w in self._final or not self._hyps.get(w):
                    continue
                if ur.count(ur.rerank(self._hyps[w])) < xv.RARE:
                    vs.extend(xv.variants(w))
            self._fetch(vs)

    # ---- one word -------------------------------------------------------------
    def get(self, word: str):
        """(pick, candidates) for a Roman word. `pick` is the stage-1 (+variant) answer."""
        w = _key(word)
        if not w:
            return word, [word]
        if w in self.ov:
            return self.ov[w], [self.ov[w]]
        if w in self._final:
            return self._final[w]
        self._fetch([w])
        hy = self._hyps.get(w, [])
        if not hy:
            self._final[w] = (w, [w])
            return self._final[w]
        pick, alt = ur.rerank_both(hy)               # R=5 pick (default) and R=15 pick
        cands = br.shortlist(ur.prep(hy)) or [pick]
        if alt and alt != pick and alt not in cands:  # both readings compete in the context stage;
            cands = cands + [alt]                     # with no context evidence the R=5 pick stands
        if self.use_variants and ur.count(pick) < xv.RARE:
            vs = xv.variants(w)
            self._fetch(vs)
            xp = lambda v: ur.rerank(self._hyps[v]) if self._hyps.get(v) else ""
            better = xv.best_variant(w, pick, xp, ur.count)
            if better != pick:
                pick, cands = better, [better]       # variant answer: no context rescoring
        d = self.defaults.get(w)
        if d and d in cands:                        # preferred stage-1 reading; context may still move off it
            pick = d
        if pick not in cands:
            cands = [pick] + cands
        self._final[w] = (pick, cands)
        return self._final[w]


def resolve(tokens: list, labels: list, eng: HiXlit, margin: float | None = None, use_ctx: bool = True,
            next_only: set | None = None):
    """Devanagari pick for every H token, with the context stage applied left to right.

    tokens/labels are parallel lists (labels already final, ambiguous-word rules applied).
    Context for token i = the converted Hindi words at i-1 and i+1, and only when
    they are H tokens with no phrase-ending punctuation between them.
    Returns ({i: devanagari}, [notes]).
    """
    picks, cands = {}, {}
    for i, (t, l) in enumerate(zip(tokens, labels)):
        if l == "H":
            picks[i], cands[i] = eng.get(t)
    notes = []
    if not use_ctx:
        return picks, notes
    for i in sorted(picks):
        c = cands[i]
        if len(c) < 2:
            continue
        prev = picks.get(i - 1) if (i - 1 in picks and tokens[i - 1][-1:] not in _BREAK) else None
        nxt = picks.get(i + 1) if (i + 1 in picks and tokens[i][-1:] not in _BREAK) else None
        if next_only and _key(tokens[i]) in next_only:     # agreement words: only the following word counts
            prev = None
        if prev and not _DEV.search(prev):
            prev = None
        if nxt and not _DEV.search(nxt):
            nxt = None
        if not (prev or nxt):
            continue
        best, _ = br.pick(c, prev, nxt, default=picks[i], margin=margin)
        if best != picks[i] and _plain(best) != _plain(picks[i]):    # ignore nukta/chandrabindu-only flips
            notes.append(f"{tokens[i]}: {picks[i]}->{best}  (ctx {prev or '_'} | {nxt or '_'})")
            picks[i] = best
    return picks, notes
