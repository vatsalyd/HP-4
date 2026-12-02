"""Family A quality measures beyond ``audio_quality`` (numpy/scipy only).

- Minimum-statistics noise tracking (after Martin 2001): segmental and per-band SNR,
  and how much the tracked noise floor moves (non-stationary noise).
- SRMR-norm-style speech-to-reverberation modulation energy ratio (after Falk et al.
  2010; 4-40 Hz modulation range as in Santos et al. 2014). Our own implementation: values are comparable within this project,
  not to published srmrpy numbers.
- Dropouts (mid-speech digital-zero runs) and clicks (sample-step outliers).
- Codec traces: the sharpest high-band spectral shelf and spectral-hole share.
- ITU-R BS.1770 integrated loudness and a short-term loudness range. The K-weighting
  biquads are designed directly at the clip rate; at 16 kHz bilinear warping reads a
  997 Hz full-scale sine at about -3.3 instead of -3.01 LUFS. This is a fixed offset,
  fine for ranking clips, not for absolute broadcast compliance.
"""
import math

import numpy as np
from scipy import ndimage, signal


VERSION = "rime-p1-quality-signal-v1"
COLUMNS = ["ms_segsnr_db", "ms_snr_low_db", "ms_snr_mid_db", "ms_snr_high_db",
           "noise_nonstationarity_db", "srmr", "dropout_count", "dropout_s",
           "click_rate_per_s", "hf_shelf_hz", "hf_shelf_drop_db", "spectral_hole_ratio",
           "loudness_lufs", "loudness_range_lu"]
DIRECTIONS = {
    "ms_segsnr_db": "low", "ms_snr_low_db": "low", "ms_snr_mid_db": "low", "ms_snr_high_db": "low",
    "noise_nonstationarity_db": "high", "srmr": "low", "dropout_count": "high", "dropout_s": "high",
    "click_rate_per_s": "high", "hf_shelf_drop_db": "high", "spectral_hole_ratio": "high",
    "loudness_lufs": "low",
}
EXPLORATORY = ["hf_shelf_hz", "loudness_range_lu"]

_EPS = 1e-12
_NFFT, _HOP = 512, 256


def _db(x):
    return 10.0 * np.log10(np.maximum(x, _EPS))


def _stft_power(x):
    _, _, z = signal.stft(x, nperseg=_NFFT, noverlap=_NFFT - _HOP, window="hann",
                          boundary=None, padded=False)
    return np.abs(z.T) ** 2  # frames x bins


def _activity(power):
    energy = _db(power.sum(axis=1))
    floor, level = np.percentile(energy, 10), np.percentile(energy, 95)
    return energy > floor + 0.35 * (level - floor)


def min_statistics(x, rate, window_s=1.5, alpha=0.85, bias=1.5):
    """Segmental SNR and band SNRs from a minimum-tracked noise PSD."""
    p = _stft_power(x)
    if len(p) < 4:
        return {k: float("nan") for k in COLUMNS[:5]}
    smooth = signal.lfilter([1 - alpha], [1, -alpha], p, axis=0)
    frames = max(3, int(window_s * rate / _HOP))
    noise = bias * ndimage.minimum_filter1d(smooth, size=frames, axis=0, mode="nearest")
    freqs = np.fft.rfftfreq(_NFFT, 1.0 / rate)
    active = _activity(p)
    if not active.any():
        active = np.ones(len(p), dtype=bool)

    def seg(mask):
        s, n = p[active][:, mask].sum(axis=1), noise[active][:, mask].sum(axis=1)
        return float(np.mean(np.clip(_db(np.maximum(s - n, _EPS) / np.maximum(n, _EPS)), -10, 35)))

    level = _db(noise.sum(axis=1))
    return {"ms_segsnr_db": seg(np.ones_like(freqs, dtype=bool)),
            "ms_snr_low_db": seg(freqs < 1000), "ms_snr_mid_db": seg((freqs >= 1000) & (freqs < 4000)),
            "ms_snr_high_db": seg(freqs >= 4000),
            "noise_nonstationarity_db": float(np.std(level))}


def _erb_space(low, high, n):
    ear_q, min_bw = 9.26449, 24.7
    lo = math.log(low + ear_q * min_bw)
    hi = math.log(high + ear_q * min_bw)
    return np.exp(np.linspace(lo, hi, n)) - ear_q * min_bw


def srmr(x, rate, channels=23, env_rate=400, max_mod_hz=40.0):
    """Ratio of low (4-~11 Hz) to high (~15-40 Hz) modulation energy, summed over a
    gammatone filterbank. Reverberation fills the dips between syllables, raising the
    high bands and lowering the ratio. The modulation range stops at 40 Hz as in
    SRMR-norm (Santos et al. 2014): wider bands pick up voice-pitch beating (60-400 Hz),
    which made reverberant synthetic speech score *higher* and would also bias the
    measure by speaker pitch."""
    if len(x) < rate:
        return float("nan")
    centres = _erb_space(125.0, 0.45 * rate, channels)
    mod_centres = np.geomspace(4.0, max_mod_hz, 8)
    low = high = 0.0
    for fc in centres:
        b, a = signal.gammatone(fc, "iir", fs=rate)
        band = signal.lfilter(b, a, x)
        env = np.abs(signal.hilbert(band))
        env = signal.resample_poly(env, env_rate, rate)
        for k, mc in enumerate(mod_centres):
            lo_edge, hi_edge = mc / math.sqrt(2), min(mc * math.sqrt(2), 0.95 * env_rate / 2)
            sos = signal.butter(2, [lo_edge, hi_edge], btype="band", fs=env_rate, output="sos")
            energy = float(np.mean(signal.sosfilt(sos, env) ** 2))
            if k < 4:
                low += energy
            else:
                high += energy
    return float(low / high) if high > 0 else float("nan")


def dropouts_and_clicks(x, rate, min_zero_ms=2.0, click_ratio=6.0):
    p = _stft_power(x)
    if len(p) < 2:
        return {"dropout_count": float("nan"), "dropout_s": float("nan"), "click_rate_per_s": float("nan")}
    active = np.flatnonzero(_activity(p))
    start, end = (active[0] * _HOP, active[-1] * _HOP + _NFFT) if active.size else (0, len(x))
    span = x[start:min(end, len(x))]
    zero = np.abs(span) < 1e-7
    edges = np.diff(np.concatenate([[0], zero.astype(np.int8), [0]]))
    runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    long_runs = runs[runs >= int(rate * min_zero_ms / 1000)]
    step = np.abs(np.diff(span))
    # A click is a sample step far above the step energy of its own ~5 ms
    # neighbourhood (an isolated spike dominates its window; speech does not).
    window = max(3, int(rate * 0.005) | 1)
    local = np.sqrt(np.maximum(ndimage.uniform_filter1d(step ** 2, size=window, mode="nearest"), 0.0)) + _EPS
    near_full = np.abs(span[1:]) >= 0.98
    clicks = (step > click_ratio * local) & (step > 0.05) & ~near_full
    idx = np.flatnonzero(clicks)
    events = int(np.sum(np.diff(idx) > rate // 1000) + 1) if idx.size else 0
    seconds = max(len(span) / rate, _EPS)
    return {"dropout_count": int(len(long_runs)), "dropout_s": round(float(long_runs.sum()) / rate, 4),
            "click_rate_per_s": events / seconds}


def codec_traces(x, rate, hole_db=70.0):
    p = _stft_power(x)
    if len(p) < 2:
        return {"hf_shelf_hz": float("nan"), "hf_shelf_drop_db": float("nan"), "spectral_hole_ratio": float("nan")}
    active = _activity(p)
    speech = p[active] if active.any() else p
    freqs = np.fft.rfftfreq(_NFFT, 1.0 / rate)
    lt = _db(speech.mean(axis=0))
    width = max(2, int(round(300 / (rate / _NFFT))))
    best, where = -np.inf, float("nan")
    for i in np.flatnonzero((freqs >= 2500) & (freqs <= min(7500, rate / 2 - 300))):
        if i - width < 0 or i + width >= len(lt):
            continue
        drop = float(np.mean(lt[i - width:i]) - np.mean(lt[i:i + width]))
        if drop > best:
            best, where = drop, float(freqs[i])
    band = (freqs >= 1000) & (freqs <= min(7000, rate / 2))
    rel = _db(speech[:, band]) - _db(speech.max(axis=1, keepdims=True))
    return {"hf_shelf_hz": where, "hf_shelf_drop_db": best if np.isfinite(best) else float("nan"),
            "spectral_hole_ratio": float(np.mean(rel < -hole_db))}


def _k_weighting(rate):
    """ITU-R BS.1770 pre-filter and RLB high-pass as biquads for any sample rate."""
    g, q, fc = 3.99984385397, 0.7071752369554193, 1681.9744509555319
    a_ = 10 ** (g / 40)
    w0 = 2 * math.pi * fc / rate
    alpha = math.sin(w0) / (2 * q)
    cos = math.cos(w0)
    shelf_b = [a_ * ((a_ + 1) + (a_ - 1) * cos + 2 * math.sqrt(a_) * alpha),
               -2 * a_ * ((a_ - 1) + (a_ + 1) * cos),
               a_ * ((a_ + 1) + (a_ - 1) * cos - 2 * math.sqrt(a_) * alpha)]
    shelf_a = [(a_ + 1) - (a_ - 1) * cos + 2 * math.sqrt(a_) * alpha,
               2 * ((a_ - 1) - (a_ + 1) * cos),
               (a_ + 1) - (a_ - 1) * cos - 2 * math.sqrt(a_) * alpha]
    q, fc = 0.5003270373253953, 38.13547087613982
    w0 = 2 * math.pi * fc / rate
    alpha = math.sin(w0) / (2 * q)
    cos = math.cos(w0)
    hp_b = [(1 + cos) / 2, -(1 + cos), (1 + cos) / 2]
    hp_a = [1 + alpha, -2 * cos, 1 - alpha]
    return (shelf_b, shelf_a), (hp_b, hp_a)


def _block_loudness(y, rate, block_s, step_s):
    block, step = int(block_s * rate), int(step_s * rate)
    if len(y) < block:
        return np.array([])
    starts = range(0, len(y) - block + 1, step)
    return np.array([np.mean(y[s:s + block] ** 2) for s in starts])


def loudness(x, rate):
    (sb, sa), (hb, ha) = _k_weighting(rate)
    y = signal.lfilter(hb, ha, signal.lfilter(sb, sa, x))
    z = _block_loudness(y, rate, 0.4, 0.1)
    out = {"loudness_lufs": float("nan"), "loudness_range_lu": float("nan")}
    if z.size:
        lk = -0.691 + _db(z)
        z = z[lk > -70]
        if z.size:
            relative = -0.691 + _db(np.mean(z)) - 10
            z = z[-0.691 + _db(z) > relative]
            out["loudness_lufs"] = float(-0.691 + _db(np.mean(z)))
    short = _block_loudness(y, rate, 3.0, 1.0)
    if short.size >= 2:
        ls = -0.691 + _db(short)
        ls = ls[ls > -70]
        if ls.size >= 2:
            ls = ls[ls > -0.691 + _db(np.mean(10 ** ((ls + 0.691) / 10))) - 20]
            if ls.size >= 2:
                out["loudness_range_lu"] = float(np.percentile(ls, 95) - np.percentile(ls, 10))
    return out


def compute(samples, rate):
    """All family A columns; raises ValueError on empty or nonfinite audio."""
    x = np.asarray(samples, dtype=np.float64)
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("Empty or nonfinite audio")
    raw = x
    x = x - x.mean()
    out = {}
    out.update(min_statistics(x, rate))
    out["srmr"] = srmr(x, rate)
    out.update(dropouts_and_clicks(raw, rate))  # digital zeros are only exact before DC removal
    out.update(codec_traces(x, rate))
    out.update(loudness(x, rate))
    return {k: (round(v, 4) if isinstance(v, float) and math.isfinite(v) else v) for k, v in out.items()}
