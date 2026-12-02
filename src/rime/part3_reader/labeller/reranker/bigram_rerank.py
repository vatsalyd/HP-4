"""
bigram_rerank.py  (place in /home/cse/hp4/reranker/)
====================================================
Context-aware second stage for the Hindi xlit N-best reranker.

Stage 1 (unigram_rerank) picks a word from its N-best using corpus frequency alone.
That cannot separate words the user types identically (kam = कम / काम, kal = कल / काल,
ham = हम / हैं). Stage 2 re-scores the *plausible* candidates using the already-converted
neighbouring Hindi words:

    score(c) = log P(c | prev) + log P(next | c)
    P(b | a) = LAMBDA * count(a b)/count(a)  +  (1-LAMBDA) * (count(b)+1)/(N+V)

It only overrides stage 1 when there is real bigram evidence (>= EVID_MIN corpus hits
involving a candidate and a neighbour). With no Devanagari neighbour, or no evidence,
the caller keeps the stage-1 answer.
"""
import os, math, pickle

_DIR = os.path.dirname(os.path.abspath(__file__))
# prefer the conversational-corpus mix (wiki + subtitles x30); fall back to the wiki-only table
_PATH = next((p for p in (os.path.join(_DIR, "hi_bigram_mix30.pkl"), os.path.join(_DIR, "hi_bigram.pkl"))
              if os.path.exists(p)), os.path.join(_DIR, "hi_bigram.pkl"))
LAMBDA = 0.7        # weight on the bigram estimate vs the smoothed unigram
GATE = 100.0        # a candidate is "plausible" if count >= top_count / GATE (beam-1 always is)
EVID_MIN = 5        # min total bigram hits (all candidates, both sides) to trust the bigram
PRIOR_W = 1.0       # (probe: 0.5 leaves 'PM par kar' पर->पार broken; 1.0 and 1.5 both fix it)  # extra margin per nat (ln) by which the stage-1 pick is MORE frequent than the winner
MARGIN = 1.0        # (probe-chosen on mix30) the context winner must beat the stage-1 pick by this many nats to override it
_m = None


def _load() -> dict:
    global _m
    if _m is None:
        with open(_PATH, "rb") as f:
            _m = pickle.load(f)
        _m["V"] = len(_m["uni"])
    return _m


def uni(w: str) -> int:
    return _load()["uni"].get(w, 0)


def bi(a: str, b: str) -> int:
    return _load()["bi"].get(a + " " + b, 0)


def _lp(a: str, b: str) -> float:
    """log P(b | a), interpolated with a add-one smoothed unigram."""
    m = _load()
    p_uni = (m["uni"].get(b, 0) + 1) / (m["N"] + m["V"])
    ca = m["uni"].get(a, 0)
    p_bi = (m["bi"].get(a + " " + b, 0) / ca) if ca else 0.0
    return math.log(LAMBDA * p_bi + (1.0 - LAMBDA) * p_uni)


def score(c: str, prev: str | None, nxt: str | None) -> float:
    s = 0.0
    if prev:
        s += _lp(prev, c)
    if nxt:
        s += _lp(c, nxt)
    return s


def evidence(c: str, prev: str | None, nxt: str | None) -> int:
    return (bi(prev, c) if prev else 0) + (bi(c, nxt) if nxt else 0)


def shortlist(hyps: list) -> list:
    """Plausible candidates, beam order preserved. hyps are already danda-stripped/deduped."""
    if not hyps:
        return []
    top = max(uni(h) for h in hyps)
    keep = [h for i, h in enumerate(hyps) if i == 0 or uni(h) * GATE >= top]
    return keep


def pick(cands: list, prev: str | None = None, nxt: str | None = None,
         channel: dict | None = None, gamma: float = 0.0, gated: bool = True,
         default: str | None = None, margin: float | None = None):
    """Return (best, used).

    default : the stage-1 (unigram) pick. The context stage only replaces it when the winner's
              score beats it by `margin` nats; otherwise `default` stands. None -> cands[0].
    margin  : override threshold (default MARGIN). Blocks flips between near-equal spellings
              (e.g. kyun: क्यों vs क्यूं) where the context gap is noise.
    channel : {candidate: CT2 log-prob}; gamma weights it: total = LM(c | context) + gamma*channel(c)
    gated   : True  -> only act when there is bigram evidence (>= EVID_MIN hits); else used=False
              False -> always rescore (noisy-channel mode); with no neighbours the LM term is
                       just the unigram prior log P(c)
    used=False means the caller should keep the stage-1 answer.
    """
    if default is None:
        default = cands[0] if cands else ""
    if margin is None:
        margin = MARGIN
    if len(cands) < 2:
        return default, False
    if gated:
        if not (prev or nxt):
            return default, False
        if sum(evidence(c, prev, nxt) for c in cands) < EVID_MIN:
            return default, False

    m = _load()
    floor = min(channel.values()) if channel else 0.0

    def total(c):
        lm = score(c, prev, nxt) if (prev or nxt) else math.log((uni(c) + 1) / (m["N"] + m["V"]))
        return lm + (gamma * channel.get(c, floor) if channel else 0.0)

    pool = cands if default in cands else cands + [default]
    best = max(pool, key=total)
    if best != default:
        # the rarer the winner is compared with the stage-1 pick, the more context evidence it needs:
        # a main/mein or par/paar flip must overcome a 100x frequency gap, a kam/kaam flip (equal counts) need not
        ratio = math.log((uni(default) + 1) / (uni(best) + 1))
        if total(best) - total(default) < margin + PRIOR_W * max(0.0, ratio):
            return default, True        # context looked, but not decisively: keep stage 1
    return best, True
