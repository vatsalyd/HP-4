"""Indian English training pool from Vaani `audio/English`: text rules and tier selection (pure Python).

Same structure and rules as the Part 1 Maithili pipeline (scripts/data/part1_run2_select.py, run on the cluster):
filters (language, 2.5-15 s of speech, 6-20 letters per speech second, clipping) and tiers H+ / H / A / B / C,
with Option 1 (two recognisers that agree may rescue a short or fast clip). What changes for English:
- the two recognisers are Whisper large-v3 (W, English forced) and SraVaani-1.0 (S), instead of IndicConformer and
  the Maithili w2v-BERT;
- the language score is the MMS-LID probability of English (the RESPIN Maithili-minus-Hindi score does not apply);
- a Vaani human transcript is used only if it is written in Latin script: most rows of the English folder are other
  languages with English glosses in braces;
- texts are compared after an English normaliser (case, punctuation, apostrophes, digits spelled out), so that
  "33" and "thirty three" agree.
"""
from __future__ import annotations

import math
import re
import unicodedata

from rime.common.ps_scoring import edit_distance

TAGS = re.compile(r"\[[^\]]*\]|<[^>]*>|\{[^}]*\}|\([^)]*\)")
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> str:
    """0 <= n < 10**9 in words, no 'and' (the style SraVaani and Whisper's normaliser use)."""
    if not 0 <= n < 10 ** 9:
        raise ValueError(f"number out of range: {n}")
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + number_words(n % 100))
    for size, name in ((10 ** 6, "million"), (1000, "thousand")):
        if n >= size:
            return number_words(n // size) + " " + name + ("" if n % size == 0 else " " + number_words(n % size))
    raise AssertionError("unreachable")


def strip_tags(text: str) -> str:
    """Vaani annotations ([noise], <noise>, {gloss}, (...)) removed, NFC, whitespace collapsed."""
    return " ".join(TAGS.sub(" ", unicodedata.normalize("NFC", text or "")).split())


def latin_share(text: str) -> float:
    """Share of letters that are ASCII Latin, after tags are removed (0.0 when there are no letters)."""
    letters = [c for c in strip_tags(text) if unicodedata.category(c)[0] == "L"]
    return sum("a" <= c.lower() <= "z" for c in letters) / len(letters) if letters else 0.0


def human_english(text: str, min_latin: float) -> str:
    """The Vaani human transcript as display text if it is English (Latin script), else ''."""
    clean = strip_tags(text)
    return clean if clean and latin_share(clean) >= min_latin else ""


def norm_words(text: str) -> list[str]:
    """English words for comparison: tags removed, lower case, digits spelled out, apostrophes dropped."""
    t = strip_tags(text).lower().replace("%", " percent ").replace("&", " and ")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)                      # 1,000 -> 1000
    t = re.sub(r"\d+", lambda m: " " + number_words(int(m.group())) + " " if len(m.group()) < 10 else " ", t)
    t = re.sub(r"['’]", "", t)
    return re.sub(r"[^a-z]+", " ", t).split()


def char_dist(ref: str, hyp: str) -> float:
    """Character edit distance between the normalised word strings, over the reference length."""
    a, b = " ".join(norm_words(ref)), " ".join(norm_words(hyp))
    if not a:
        return 0.0 if not b else 1.0
    return edit_distance(a, b) / len(a)


def letters_per_second(text: str, seconds: float) -> float:
    return len("".join(norm_words(text))) / max(seconds, 0.1)


def select_clip(x: dict, s: dict) -> dict:
    """Filters and tier for one clip, as in the Maithili Run 2 selection. `x` needs p_eng, vad_status,
    speech_seconds, clip_frac, whisper_text, sravaani_text, human_text (already filtered by human_english);
    `s` the config's select block. Returns reject_reason, tier, text, text_source, agree_level, dist fields."""
    w, sv, human = x.get("whisper_text", ""), x.get("sravaani_text", ""), x.get("human_text", "")
    sec = float(x.get("speech_seconds") or 0)
    out = dict(reject_reason="", tier="", text="", text_source="", agree_level="", dist_w_s="", dist_asr_human="",
               override="", cps=round(letters_per_second(w, sec), 2))
    if w and sv:
        d = char_dist(w, sv)
        out["dist_w_s"] = round(d, 4)
        out["agree_level"] = "A" if norm_words(w) == norm_words(sv) else ("B" if d <= s["near"] else "")
    if x.get("vad_status") != "complete":
        reason = "vad:" + (x.get("vad_status") or "missing")
    elif float(x["p_eng"]) < s["min_p_eng"]:
        reason = "lang"
    elif not s["min_sec"] <= sec <= s["max_sec"]:
        reason = "dur"
    elif not w:
        reason = "asr:empty"
    elif not s["min_cps"] <= out["cps"] <= s["max_cps"]:
        reason = "speed"
    elif float(x.get("clip_frac") or 0) > s["max_clip_frac"]:
        reason = "audio:clipping"
    else:
        reason = ""
    # Option 1: two recognisers agreeing lifts only the length (short side, never below abs_min_sec) and speed rules
    if (reason == "speed" or (reason == "dur" and s["abs_min_sec"] <= sec < s["min_sec"])) and out["agree_level"]:
        out["override"], reason = reason, ""
    out["reject_reason"] = reason
    if reason:
        return out
    if human:
        d_h = char_dist(human, w)
        out.update(dist_asr_human=round(d_h, 4), tier="H+" if d_h <= s["near"] else "H", text=human,
                   text_source="human_vaani")
    elif out["agree_level"] == "A":
        out.update(tier="A", text=strip_tags(w), text_source="asr_agreed_WS")
    elif out["agree_level"] == "B":
        out.update(tier="B", text=strip_tags(w), text_source="asr_near_WS")
    else:
        out.update(tier="C", text=strip_tags(w), text_source="asr_whisper")
    return out


def trim_span(regions: list[tuple[float, float]], pad: float, rate: int, n: int) -> tuple[int, int] | None:
    """Sample span from the first speech start to the last speech end, padded (the Maithili VAD rule);
    None when there is no speech."""
    regions = sorted((float(a), float(b)) for a, b in regions if float(b) > float(a))
    if not regions:
        return None
    start = max(0, int((regions[0][0] - pad) * rate))
    end = min(n, math.ceil((regions[-1][1] + pad) * rate))
    if end <= start:
        raise ValueError("empty_trim_span")
    return start, end


def clipped_run_fraction(x, threshold: float = 0.999, run: int = 3) -> float:
    """Share of samples in runs of >= `run` consecutive samples at |x| >= threshold (full-scale clipping)."""
    import numpy as np

    hit = np.abs(np.asarray(x, dtype=np.float64)) >= threshold
    if hit.size == 0:
        return 0.0
    edges = np.diff(np.concatenate(([0], hit.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    lengths = ends - starts
    return float(lengths[lengths >= run].sum() / hit.size)
