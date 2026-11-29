"""Controlled degradations for checking what each quality feature measures.

Used only for a sensitivity experiment (construct validity): known noise,
clipping, band-limiting, reverberation and truncation are added to clips a
native rater labelled clean, and each feature's response is measured. These
derived signals are never training data and never stand in for listener labels.
"""
import numpy as np
from scipy import signal


def active_power(x, rate, frame_ms=25.0):
    """Mean power of the louder half of frames (a speech-power proxy)."""
    frame = int(rate * frame_ms / 1000)
    n = max(1, len(x) // frame)
    frames = x[:n * frame].reshape(n, frame) if len(x) >= frame else x[None, :]
    power = np.mean(frames ** 2, axis=1)
    top = np.sort(power)[len(power) // 2:]
    return float(np.mean(top)) if len(top) else float(np.mean(x ** 2))


def _loop(noise, length):
    reps = int(np.ceil(length / max(1, len(noise))))
    return np.tile(noise, reps)[:length]


def add_at_snr(x, noise, snr_db, rate):
    """Scale ``noise`` so speech-power / noise-power equals ``snr_db``."""
    noise = _loop(np.asarray(noise, dtype=np.float64), len(x))
    p_noise = float(np.mean(noise ** 2))
    if p_noise <= 0:
        raise ValueError("Noise signal has zero power")
    gain = np.sqrt(active_power(x, rate) / (p_noise * 10 ** (snr_db / 10)))
    return x + gain * noise


def white(length, rng):
    return rng.standard_normal(length)


def hum(length, rate, fundamental=50.0, harmonics=6):
    t = np.arange(length) / rate
    return sum(np.sin(2 * np.pi * fundamental * k * t) / k for k in range(1, harmonics + 1))


def babble(others, length):
    """Sum of other speakers' clips, each normalized and looped."""
    if not others:
        raise ValueError("Babble needs at least one other clip")
    mix = np.zeros(length)
    for clip in others:
        clip = np.asarray(clip, dtype=np.float64)
        mix += _loop(clip / (np.sqrt(np.mean(clip ** 2)) + 1e-12), length)
    return mix


def clip_fraction(x, fraction):
    """Amplify until about ``fraction`` of samples exceed full scale, then clip."""
    level = np.quantile(np.abs(x), 1 - fraction)
    if level <= 0:
        raise ValueError("Cannot clip a silent signal")
    return np.clip(x / level, -1.0, 1.0)


def lowpass(x, rate, cutoff_hz):
    sos = signal.butter(10, cutoff_hz, btype="low", fs=rate, output="sos")
    return signal.sosfiltfilt(sos, x)


def reverb(x, rate, rt60_s, rng):
    length = int(rt60_s * rate)
    t = np.arange(length) / rate
    ir = rng.standard_normal(length) * np.exp(-6.9 * t / rt60_s)
    ir[0] = 1.0
    wet = signal.fftconvolve(x, ir)[:len(x)]
    return wet * np.sqrt(np.mean(x ** 2) / (np.mean(wet ** 2) + 1e-12))


def truncate_end(x, keep_fraction):
    return x[:max(1, int(len(x) * keep_fraction))]


def normalize_peak(x, peak=0.9):
    """Keep additive conditions from clipping so they test one factor at a time."""
    top = float(np.max(np.abs(x)))
    return x if top <= peak or top == 0 else x * (peak / top)
