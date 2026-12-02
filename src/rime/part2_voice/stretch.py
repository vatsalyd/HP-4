"""Deterministic slow-down of generated speech toward a native speaking rate (pitch kept), numpy only.

WSOLA (waveform-similarity overlap-add): 30 ms Hann frames are overlap-added at a fixed output hop; each next input
frame is taken near its nominal position (input hop = output hop / factor) where it best continues the previous one
(cross-correlation within +-8 ms), so periods line up and pitch and timbre are kept. Used after generation because
asking OmniVoice itself for more time (longer target length) raised CER and accent leakage (native_tempo v2).
"""
from __future__ import annotations


def stretch_factor(n_syllables: int, speech_seconds: float, native_rate: float, max_factor: float) -> float:
    """Duration factor that brings the speech rate down to the native rate; 1.0 if already at or below it.
    Only slows down: speeding up is handled by the generation length (native_tempo v3)."""
    if speech_seconds <= 0 or native_rate <= 0 or max_factor < 1:
        raise ValueError("need speech_seconds > 0, native_rate > 0 and max_factor >= 1")
    return min(max_factor, max(1.0, n_syllables / native_rate / speech_seconds))


def wsola(x, sr: int, factor: float, frame_s: float = 0.03, tol_s: float = 0.008):
    """Return ``x`` played ``factor`` times longer (1.0 <= factor <= 2.0) with the same pitch."""
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or sr <= 0:
        raise ValueError("need a mono signal and a positive sample rate")
    if not 1.0 <= factor <= 2.0:
        raise ValueError(f"factor must be in [1, 2], got {factor}")
    if factor == 1.0:
        return x.copy()
    n = int(round(frame_s * sr))
    n -= n % 2
    hs, tol = n // 2, int(round(tol_s * sr))
    ha = hs / factor
    win = np.hanning(n + 1)[:-1]  # periodic Hann: frames at hop n/2 sum to 1
    n_out = int(round(x.size * factor))
    xp = np.pad(x, (tol, n + hs + 2 * tol))
    y = np.zeros(n_out + n)
    w = np.zeros(n_out + n)
    prev = None
    for k, out_pos in enumerate(range(0, n_out, hs)):
        nominal = int(round(k * ha)) + tol
        if prev is None:
            pos = nominal
        else:
            target = xp[prev + hs:prev + hs + n]  # natural continuation of the previous frame
            lo, hi = max(0, nominal - tol), min(xp.size - n, nominal + tol)
            pos = lo + int(np.argmax(np.correlate(xp[lo:hi + n], target, "valid")))
        y[out_pos:out_pos + n] += xp[pos:pos + n] * win
        w[out_pos:out_pos + n] += win
        prev = pos
    return (y / np.maximum(w, 1e-3))[:n_out]
