"""P1-05: interpretable, model-free acoustic quality features for Part 1 clips.

Every value is a named measurement with a documented formula; no single opaque
score is produced here. Thresholds belong to a separately calibrated, versioned
policy (see ``quality_calibration``). Unreadable, empty or nonfinite audio is
reported as a feature *failure* status, never as a silent or noisy clip.

Dependencies: numpy and scipy only (no model downloads).
"""
from functools import lru_cache
import math

import numpy as np
from scipy.io import wavfile


FEATURE_VERSION = "rime-p1-audio-quality-v1"

DEFAULTS = {
    "frame_ms": 25.0,
    "hop_ms": 10.0,
    "clip_level": 0.999,           # |x| at or above this fraction of full scale counts as clipped
    "clip_run": 3,                 # consecutive full-scale samples that form a clipped run
    "activity_fraction": 0.35,     # speech threshold between floor (p10) and level (p95), in dB
    "bandwidth_drop_db": 50.0,     # bandwidth = highest bin within this of the long-term peak
    "hf_hz": 4000.0,               # high-band energy share above this frequency
    "edge_ms": 150.0,              # window inspected for a cut-off start/end
    "low_band_hz": 120.0,          # broadband low-band share (pitch-confounded; diagnostic only)
    "mains_hz": (50.0, 60.0),      # mains fundamentals checked for narrowband hum
    "mains_harmonics": 3,
    "min_duration_s": 0.3,
}

FEATURE_COLUMNS = [
    "status", "failure_reason", "sample_rate", "channels", "duration_s",
    "peak_dbfs", "rms_dbfs", "dc_offset", "clip_fraction", "clipped_run_fraction",
    "noise_floor_db", "speech_level_db", "percentile_snr_db", "wada_snr_db",
    "speech_ratio", "leading_silence_s", "trailing_silence_s",
    "start_edge_db", "end_edge_db", "bandwidth_hz", "hf_ratio_db", "noise_flatness",
    "nonspeech_fluctuation_db", "mains_hum_db", "low_band_ratio_db", "periodicity",
    "f0_median_hz",
]

_EPS = 1e-12


def read_wav(path):
    """Return (float64 mono samples in [-1, 1], rate, channels, full_scale_hit)."""
    rate, data = wavfile.read(str(path))
    channels = 1 if data.ndim == 1 else data.shape[1]
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        scale = float(max(abs(info.min), info.max))
        # Unsigned 8-bit WAV is offset-binary.
        samples = (data.astype(np.float64) - (128.0 if data.dtype == np.uint8 else 0.0)) / scale
    else:
        samples = data.astype(np.float64)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    return samples, int(rate), int(channels)


def _frames(x, frame, hop):
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    count = 1 + (len(x) - frame) // hop
    index = np.arange(frame)[None, :] + hop * np.arange(count)[:, None]
    return x[index]


def _db(power):
    return 10.0 * np.log10(np.maximum(power, _EPS))


@lru_cache(maxsize=1)
def _wada_table():
    """G(SNR) lookup for WADA-SNR (Kim & Stern, Interspeech 2008).

    Clean speech amplitude ~ Gamma(shape 0.4), noise ~ Gaussian. G is
    log(E|z|) - E[log|z|] of the mixture at each SNR. Built by a fixed-seed
    Monte Carlo so the table is deterministic and needs no external file.
    """
    rng = np.random.default_rng(20081122)
    n = 400_000
    speech = rng.gamma(0.4, 1.0, n) * rng.choice([-1.0, 1.0], n)
    speech /= np.sqrt(np.mean(speech ** 2))
    noise = rng.standard_normal(n)
    snrs = np.arange(-20.0, 100.5, 0.5)
    table = []
    for snr in snrs:
        z = np.abs(speech * 10 ** (snr / 20.0) + noise)
        table.append(math.log(np.mean(z)) - np.mean(np.log(z + _EPS)))
    return snrs, np.array(table)


def wada_snr(x):
    """Blind global SNR estimate in dB; NaN when undefined (silent input)."""
    amplitude = np.abs(x)
    if not np.any(amplitude > 0):
        return float("nan")
    amplitude = np.maximum(amplitude, 1e-10)
    g = math.log(np.mean(amplitude)) - np.mean(np.log(amplitude))
    snrs, table = _wada_table()
    # table increases with SNR; clamp to the modelled range.
    return float(np.interp(g, table, snrs, left=snrs[0], right=snrs[-1]))


def _periodicity(frames, rate):
    """Mean normalized autocorrelation peak (60-400 Hz lags) over frames."""
    lo, hi = int(rate / 400), int(rate / 60)
    if frames.shape[1] <= hi + 1 or not len(frames):
        return float("nan")
    centred = frames - frames.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centred, n=2 * frames.shape[1], axis=1)
    ac = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, :frames.shape[1]]
    peak = ac[:, lo:hi + 1].max(axis=1) / np.maximum(ac[:, 0], _EPS)
    return float(np.mean(np.clip(peak, 0.0, 1.0)))


def _mains_hum(x, rate, fundamentals, harmonics):
    """Narrowband mains hum: peak power at 50/60 Hz harmonics over local median, dB.

    A long-window Welch spectrum keeps stationary hum sharp while moving voice
    harmonics smear, so this tracks hum and not the speaker's pitch.
    """
    from scipy.signal import welch
    nper = min(len(x), 1 << 13)
    freqs, pxx = welch(x, fs=rate, nperseg=nper)
    best = -np.inf
    for fundamental in fundamentals:
        for k in range(1, harmonics + 1):
            f = fundamental * k
            peak_band = np.abs(freqs - f) <= 2.0
            side = (np.abs(freqs - f) >= 6.0) & (np.abs(freqs - f) <= 25.0)
            if peak_band.any() and side.sum() >= 3:
                best = max(best, float(_db(pxx[peak_band].max()) - _db(np.median(pxx[side]))))
    return best if np.isfinite(best) else float("nan")


def _f0_median(frames, rate, voicing=0.45):
    """Median autocorrelation F0 over clearly voiced frames (diagnostic for bias audits)."""
    lo, hi = int(rate / 400), int(rate / 60)
    if not len(frames) or frames.shape[1] <= hi + 1:
        return float("nan")
    centred = frames - frames.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centred, n=2 * frames.shape[1], axis=1)
    ac = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, :frames.shape[1]]
    segment = ac[:, lo:hi + 1]
    strength = segment.max(axis=1) / np.maximum(ac[:, 0], _EPS)
    voiced = strength > voicing
    if voiced.sum() < 5:
        return float("nan")
    lags = segment.argmax(axis=1)[voiced] + lo
    return float(np.median(rate / lags))


def compute_features(samples, rate, channels=1, settings=None):
    """Feature dict for decoded audio. Never raises on bad content: sets status."""
    s = dict(DEFAULTS, **(settings or {}))
    out = {column: "" for column in FEATURE_COLUMNS}
    out.update(status="ok", sample_rate=rate, channels=channels)
    x = np.asarray(samples, dtype=np.float64)
    if x.size == 0:
        out.update(status="failed", failure_reason="empty_audio", duration_s=0.0)
        return out
    if not np.all(np.isfinite(x)):
        out.update(status="failed", failure_reason="nonfinite_samples")
        return out
    duration = len(x) / rate
    out["duration_s"] = round(duration, 4)
    if duration < s["min_duration_s"]:
        out.update(status="failed", failure_reason="too_short_for_features")
        return out
    peak = float(np.max(np.abs(x)))
    if peak == 0.0:
        out.update(status="failed", failure_reason="digital_silence")
        return out

    clipped = np.abs(x) >= s["clip_level"]
    run = int(s["clip_run"])
    if clipped.any() and run > 1:
        window = np.convolve(clipped.astype(int), np.ones(run, dtype=int), mode="valid") >= run
        in_run = np.zeros_like(clipped)
        for offset in range(run):
            in_run[offset:offset + len(window)] |= window
        run_fraction = float(in_run.mean())
    else:
        run_fraction = float(clipped.mean()) if run <= 1 else 0.0

    frame = int(round(rate * s["frame_ms"] / 1000))
    hop = int(round(rate * s["hop_ms"] / 1000))
    x0 = x - x.mean()
    framed = _frames(x0, frame, hop)
    energy_db = _db(np.mean(framed ** 2, axis=1))
    floor, level = np.percentile(energy_db, 10), np.percentile(energy_db, 95)
    threshold = floor + s["activity_fraction"] * (level - floor)
    active = energy_db > threshold
    speech_idx = np.flatnonzero(active)

    window = np.hanning(frame)
    power = np.abs(np.fft.rfft(framed * window, axis=1)) ** 2
    freqs = np.fft.rfftfreq(frame, 1.0 / rate)
    speech_power = power[active] if active.any() else power
    quiet_power = power[~active] if (~active).sum() >= 3 else power[np.argsort(energy_db)[:max(3, len(energy_db) // 10)]]

    long_term = speech_power.mean(axis=0)
    # Effective bandwidth: highest frequency whose long-term speech level is
    # within ``bandwidth_drop_db`` of the spectral peak (detects 8 kHz-sampled
    # or heavily low-passed sources upsampled to 16 kHz).
    lt_db = _db(np.convolve(long_term, np.ones(5) / 5, mode="same"))
    above = np.flatnonzero(lt_db >= lt_db.max() - s["bandwidth_drop_db"])
    bandwidth = float(freqs[above[-1]]) if above.size else 0.0
    hf_ratio = float(_db(long_term[freqs >= s["hf_hz"]].sum() / max(long_term.sum(), _EPS)))
    noise_spec = quiet_power.mean(axis=0)[1:] + _EPS
    flatness = float(np.exp(np.mean(np.log(noise_spec))) / np.mean(noise_spec))
    quiet_db = energy_db[~active] if (~active).sum() >= 3 else np.sort(energy_db)[:max(3, len(energy_db) // 10)]
    low_band = float(_db(power[:, freqs < s["low_band_hz"]].sum() / max(power.sum(), _EPS)))
    f0_frames = _frames(x0, int(round(rate * 0.04)), hop)
    f0_energy = np.mean(f0_frames ** 2, axis=1)

    edge = max(1, int(round(s["edge_ms"] / s["hop_ms"])))
    first = speech_idx[0] if speech_idx.size else len(active)
    last = speech_idx[-1] if speech_idx.size else -1
    out.update(
        peak_dbfs=round(float(_db(peak ** 2)), 3),
        rms_dbfs=round(float(_db(np.mean(x0 ** 2))), 3),
        dc_offset=round(float(x.mean()), 6),
        clip_fraction=round(float(clipped.mean()), 6),
        clipped_run_fraction=round(run_fraction, 6),
        noise_floor_db=round(float(floor), 3),
        speech_level_db=round(float(level), 3),
        percentile_snr_db=round(float(level - floor), 3),
        wada_snr_db=round(wada_snr(x0), 3),
        speech_ratio=round(float(active.mean()), 4),
        leading_silence_s=round(first * hop / rate, 3),
        trailing_silence_s=round(max(0, len(active) - 1 - last) * hop / rate, 3),
        # Edge energy relative to the speech level: near 0 dB means speech runs
        # into the clip boundary (possible cut-off word).
        start_edge_db=round(float(np.mean(energy_db[:edge]) - level), 3),
        end_edge_db=round(float(np.mean(energy_db[-edge:]) - level), 3),
        bandwidth_hz=round(bandwidth, 1),
        hf_ratio_db=round(hf_ratio, 3),
        noise_flatness=round(flatness, 4),
        nonspeech_fluctuation_db=round(float(np.std(quiet_db)), 3),
        mains_hum_db=round(_mains_hum(x0, rate, s["mains_hz"], s["mains_harmonics"]), 3),
        low_band_ratio_db=round(low_band, 3),
        periodicity=round(_periodicity(framed[active] if active.any() else framed, rate), 4),
        f0_median_hz=round(_f0_median(f0_frames[f0_energy > np.percentile(f0_energy, 60)], rate), 1),
    )
    return out


def features_for_file(path, settings=None):
    """Read one WAV and measure it; read errors become an explicit failure row."""
    try:
        samples, rate, channels = read_wav(path)
    except (OSError, ValueError, EOFError) as exc:
        row = {column: "" for column in FEATURE_COLUMNS}
        row.update(status="failed", failure_reason=f"unreadable:{type(exc).__name__}")
        return row
    return compute_features(samples, rate, channels, settings)

