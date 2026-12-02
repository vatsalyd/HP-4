"""Approximate syllable counts for Devanagari, Tamil and Latin text, to compare speaking tempo across languages.

Indic scripts (U+0900-U+0DFF): one syllable per independent vowel, and per consonant that is not followed by a
virama (a consonant + virama is the first part of a cluster or a coda, so it does not add a vowel nucleus).
Devanagari (Hindi, Maithili): a bare word-final consonant loses its inherent vowel in speech (schwa deletion), so it
adds no syllable in words of two or more syllables. Tamil marks final consonants with the pulli explicitly.
Latin words: one syllable per vowel group (a e i o u y), at least one per word. This is an approximation for
relative tempo (syllables per second) between systems on the same sentences; it is not a phonetic analysis.
"""
from __future__ import annotations

import re
import unicodedata

_INDIC_LO, _INDIC_HI = 0x0900, 0x0DFF
_DEVA_LO, _DEVA_HI = 0x0900, 0x097F
_VIRAMA = 0x4D
_LATIN_WORD = re.compile(r"[A-Za-z]")
_VOWEL_GROUP = re.compile(r"[aeiouy]+")


def _offset(ch: str) -> int | None:
    o = ord(ch)
    return o & 0x7F if _INDIC_LO <= o <= _INDIC_HI else None


def _is_vowel(off: int) -> bool:
    return 0x05 <= off <= 0x14 or off in (0x60, 0x61)


def _is_consonant(off: int) -> bool:
    return 0x15 <= off <= 0x39 or 0x58 <= off <= 0x5F


def _strip_punctuation(text: str) -> str:
    # Only punctuation and symbols become spaces; combining marks (matras, virama, pulli) must stay.
    return "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)


def syllables(text: str) -> int:
    """Approximate syllable count of a sentence (at least 1 for non-empty text)."""
    words = _strip_punctuation(text).split()
    n = 0
    for w in words:
        if _LATIN_WORD.search(w):
            n += max(1, len(_VOWEL_GROUP.findall(w.lower())))
            continue
        before = n
        for i, ch in enumerate(w):
            off = _offset(ch)
            if off is None:
                continue
            if _is_vowel(off):
                n += 1
            elif _is_consonant(off):
                nxt = _offset(w[i + 1]) if i + 1 < len(w) else None
                if nxt != _VIRAMA:
                    n += 1
        # Devanagari word-final schwa deletion: a bare final consonant (घर = ghar) adds no syllable of its own.
        last = w[-1]
        if (n - before > 1 and _DEVA_LO <= ord(last) <= _DEVA_HI and _is_consonant(ord(last) & 0x7F)):
            n -= 1
    return n if n or not text.strip() else 1


def syllable_rate(text: str, seconds: float) -> float:
    if seconds <= 0:
        raise ValueError("duration must be positive")
    return syllables(text) / seconds


def speech_seconds(x, sr: int, rel_db: float = -35.0, bridge: float = 0.25, frame: float = 0.02) -> float:
    """Seconds of speech in a mono signal: 20 ms frames whose RMS is within ``rel_db`` of the loudest frame, plus
    pauses shorter than ``bridge`` seconds between them (long pauses and edge silence are not counted).
    shortcut: an energy threshold, not a VAD; fine for clean TTS output and read enrollment clips, use a VAD for
    noisy field audio."""
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or sr <= 0:
        raise ValueError("need a mono signal and a positive sample rate")
    n = int(round(frame * sr))
    k = x.size // n
    if k == 0:
        return 0.0
    rms = np.sqrt((x[:k * n].reshape(k, n) ** 2).mean(axis=1))
    if rms.max() <= 0:
        return 0.0
    voiced = np.flatnonzero(20 * np.log10(np.maximum(rms, 1e-12) / rms.max()) > rel_db)
    gaps = np.diff(voiced) - 1  # silent frames between consecutive speech frames
    bridged = gaps[(gaps > 0) & (gaps * n / sr < bridge)].sum()
    return float((voiced.size + bridged) * n / sr)
