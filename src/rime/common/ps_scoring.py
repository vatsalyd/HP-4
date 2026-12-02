"""PS formulas for Track 1 automatic measures (clarified PS pp. 7-8, 22-24).

Pure functions only: model calls (WavLM, Whisper) live elsewhere and feed numbers in here.
"""
from __future__ import annotations

import unicodedata
from typing import Iterable


def normalize_for_cer(text: str) -> str:
    """NFC, lowercase, remove punctuation (Unicode category P*), collapse whitespace."""
    t = unicodedata.normalize("NFC", text).lower()
    t = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in t)
    return " ".join(t.split())


def edit_distance(ref: str, hyp: str) -> int:
    """Levenshtein distance over characters."""
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate of one item after PS normalization."""
    ref, hyp = normalize_for_cer(reference), normalize_for_cer(hypothesis)
    if not ref:
        raise ValueError("reference is empty after normalization")
    return edit_distance(ref, hyp) / len(ref)


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        raise ValueError("no values")
    return sum(vals) / len(vals)


def clamp01(x: float) -> float:
    return min(max(x, 0.0), 1.0)


def similarity_ratio(our_similarity: float, reference_similarity: float) -> float:
    """Our mean enrollment-vs-output cosine over the real recordings' value, kept in [0, 1].

    PS: where the reference value is 0 or less, use our own value instead, kept in [0, 1].
    """
    if reference_similarity <= 0:
        return clamp01(our_similarity)
    return clamp01(our_similarity / reference_similarity)


def intelligibility_ratio(our_cer: float, reference_cer: float) -> float:
    """(1 - our CER) / (1 - reference CER), kept in [0, 1]; own value if the denominator <= 0."""
    num, den = 1.0 - our_cer, 1.0 - reference_cer
    if den <= 0:
        return clamp01(num)
    return clamp01(num / den)


def cmos_share(mean_cmos: float) -> float:
    """(mean CMOS + 3) / 6, the share used by every CMOS measure."""
    return (mean_cmos + 3.0) / 6.0


PART2_POINTS = {"speaker_similarity": 2.0, "intelligibility": 1.5, "naturalness": 0.75, "pronunciation": 0.75}
PART2_LANGUAGES = ("hi", "ta", "en")


def part2_points(measure: str, per_language_ratio: dict[str, float]) -> float:
    """Weight x average ratio over hi/ta/en with equal weight."""
    missing = set(PART2_LANGUAGES) - set(per_language_ratio)
    if missing:
        raise ValueError(f"missing languages: {sorted(missing)}")
    return PART2_POINTS[measure] * mean(per_language_ratio[lang] for lang in PART2_LANGUAGES)
