"""Pure post-processing for model-based quality scorers (no torch needed).

Kept separate from the model wrappers so every decision rule is unit-tested
without downloading or running a model.
"""
import math
import re
import unicodedata

import numpy as np


TAG_GROUPS = {
    "tag_music": ("music", "singing", "song", "musical instrument", "guitar", "drum", "flute", "harmonium"),
    "tag_vehicle": ("vehicle", "car", "motorcycle", "engine", "traffic", "truck", "bus", "horn", "train", "auto rickshaw"),
    "tag_crowd": ("crowd", "chatter", "babble", "hubbub", "children shouting", "cheering"),
    "tag_animal": ("animal", "dog", "bird", "livestock", "cattle", "rooster", "goat", "chicken", "cow"),
    "tag_wind": ("wind", "rustling", "rain"),
    "tag_tv": ("television", "radio"),
}
NONSPEECH_GROUPS = tuple(TAG_GROUPS)


def group_tag_scores(label_probs):
    """{label: probability} -> max probability per non-speech group, plus speech.

    Matching is by whole lower-case label containing a keyword, so "Speech
    synthesizer" is not "Speech" and "Car alarm" counts as vehicle.
    """
    out = {}
    lowered = {label.casefold(): float(p) for label, p in label_probs.items()}
    for group, keywords in TAG_GROUPS.items():
        hits = [p for label, p in lowered.items() if any(k in label for k in keywords)]
        out[group] = max(hits) if hits else 0.0
    out["tag_speech"] = max([p for label, p in lowered.items()
                             if label in {"speech", "male speech, man speaking", "female speech, woman speaking",
                                          "conversation", "narration, monologue"}] or [0.0])
    out["tag_nonspeech_max"] = max(out[g] for g in NONSPEECH_GROUPS)
    return out


def overlap_summary(speech_s, overlap_s):
    if speech_s < 0 or overlap_s < 0:
        raise ValueError("Durations must be non-negative")
    return {"overlap_s": round(overlap_s, 3),
            "overlap_ratio": round(overlap_s / speech_s, 4) if speech_s > 0 else float("nan")}


def diarization_summary(durations_by_speaker):
    """{speaker: seconds} -> speaker count and the dominant speaker's share."""
    total = sum(durations_by_speaker.values())
    if total <= 0:
        return {"n_speakers": 0, "dominant_share": float("nan")}
    return {"n_speakers": len([d for d in durations_by_speaker.values() if d > 0]),
            "dominant_share": round(max(durations_by_speaker.values()) / total, 4)}


def embedding_consistency(embeddings):
    """Cosine of each window embedding to the clip centroid: mean and minimum."""
    e = np.asarray(embeddings, dtype=np.float64)
    if e.ndim != 2 or len(e) < 2:
        return {"spk_consistency_mean": float("nan"), "spk_consistency_min": float("nan")}
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    centroid = e.mean(axis=0)
    centroid /= max(np.linalg.norm(centroid), 1e-12)
    cos = e @ centroid
    return {"spk_consistency_mean": round(float(cos.mean()), 4), "spk_consistency_min": round(float(cos.min()), 4)}


def brouhaha_summary(frames, vad_threshold=0.5):
    """frames: (N, 3) of vad probability, SNR dB, C50 dB -> speech-frame means."""
    f = np.asarray(frames, dtype=np.float64)
    if f.ndim != 2 or f.shape[1] != 3 or not len(f):
        raise ValueError("Brouhaha frames must be (N, 3)")
    speech = f[:, 0] > vad_threshold
    pick = f[speech] if speech.any() else f
    return {"brouhaha_snr_db": round(float(pick[:, 1].mean()), 3),
            "brouhaha_c50_db": round(float(pick[:, 2].mean()), 3),
            "brouhaha_speech_ratio": round(float(speech.mean()), 4)}


def ctc_confidence(log_probs, blank_id):
    """Frame-level CTC posteriors (T, C) -> confidence, entropy and blank share."""
    lp = np.asarray(log_probs, dtype=np.float64)
    if lp.ndim != 2 or not len(lp):
        raise ValueError("log_probs must be (T, C)")
    p = np.exp(lp)
    best = p.argmax(axis=1)
    nonblank = best != blank_id
    entropy = -(p * lp).sum(axis=1)
    return {"ctc_conf_mean": round(float(p.max(axis=1)[nonblank].mean()), 4) if nonblank.any() else float("nan"),
            "ctc_entropy_mean": round(float(entropy.mean()), 4),
            "ctc_blank_ratio": round(float(1 - nonblank.mean()), 4)}


def alignment_summary(token_frames, token_logprobs, n_frames, frame_s, n_oov, n_tokens):
    """Statistics from a forced alignment of the reference text.

    token_frames: frame index where each aligned token is emitted (sorted).
    ``align_end_gap_s`` near 0 means the last word runs into the clip edge.
    """
    frames = np.asarray(token_frames, dtype=np.float64)
    lps = np.asarray(token_logprobs, dtype=np.float64)
    if not len(frames):
        return {"align_logprob_mean": float("nan"), "align_low_conf_ratio": float("nan"),
                "align_start_gap_s": float("nan"), "align_end_gap_s": float("nan"),
                "align_chars_per_s": float("nan"), "align_oov_ratio": round(n_oov / n_tokens, 4) if n_tokens else float("nan")}
    span = max((frames[-1] - frames[0] + 1) * frame_s, frame_s)
    return {"align_logprob_mean": round(float(lps.mean()), 4),
            "align_low_conf_ratio": round(float(np.mean(lps < math.log(0.1))), 4),
            "align_start_gap_s": round(float(frames[0] * frame_s), 3),
            "align_end_gap_s": round(float((n_frames - 1 - frames[-1]) * frame_s), 3),
            "align_chars_per_s": round(len(frames) / span, 3),
            "align_oov_ratio": round(n_oov / n_tokens, 4) if n_tokens else float("nan")}


_PUNCT = re.compile(r"[।॥.,!?;:'\"()\[\]{}<>\-–—…]")


def normalize_text(text):
    """NFC, punctuation removal and whitespace collapse (the PS CER normalisation)."""
    text = unicodedata.normalize("NFC", text or "").casefold()
    return " ".join(_PUNCT.sub(" ", text).split())


def cer(reference, hypothesis):
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    if not ref:
        return float("nan") if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
        previous = current
    return round(previous[-1] / len(ref), 4)
