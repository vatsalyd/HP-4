"""Optional DNSMOS P.835 scorer (SIG / BAK / OVRL) for the P1-05 quality gate.

Follows Microsoft's reference ``dnsmos_local.py``: 16 kHz input, 9.01 s
windows with a 1 s hop, short clips repeated to fill one window, raw outputs
mapped by the published non-personalised polynomials, then averaged.
Model: microsoft/DNS-Challenge ``DNSMOS/DNSMOS/sig_bak_ovr.onnx`` (CC BY 4.0).
The weights are pinned by SHA-256 and never downloaded by this module.
"""
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from rime.common.artifacts import sha256_file


MODEL_SHA256 = "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd"
RATE = 16000
INPUT_LENGTH = 9.01
COLUMNS = ["dnsmos_sig", "dnsmos_bak", "dnsmos_ovr", "dnsmos_windows"]

_P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
_P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
_P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])


def windows(samples):
    """Reference windowing: repeat short audio, 9.01 s windows, 1 s hop."""
    audio = np.asarray(samples, dtype=np.float32)
    if audio.size == 0:
        raise ValueError("Empty audio")
    need = int(INPUT_LENGTH * RATE)
    while len(audio) < need:
        audio = np.append(audio, audio)
    hops = int(np.floor(len(audio) / RATE) - INPUT_LENGTH) + 1
    out = []
    for idx in range(hops):
        segment = audio[int(idx * RATE):int((idx + INPUT_LENGTH) * RATE)]
        if len(segment) >= need:
            out.append(segment[:need])
    return np.stack(out)


class DNSMOS:
    def __init__(self, model_path, expected_sha256=MODEL_SHA256, session=None):
        self.model_path = Path(model_path)
        if session is None:
            if expected_sha256 and sha256_file(self.model_path) != expected_sha256:
                raise ValueError(f"DNSMOS model hash mismatch: {self.model_path}")
            import onnxruntime as ort
            session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self.session = session
        self.input_name = session.get_inputs()[0].name

    def score(self, samples, rate):
        x = np.asarray(samples, dtype=np.float64)
        if not np.all(np.isfinite(x)):
            raise ValueError("Nonfinite samples")
        if rate != RATE:
            x = resample_poly(x, RATE, rate)
        batch = windows(x)
        raw = np.asarray(self.session.run(None, {self.input_name: batch.astype(np.float32)})[0], dtype=np.float64)
        if raw.shape != (len(batch), 3):
            raise ValueError(f"Unexpected DNSMOS output shape {raw.shape}")
        sig, bak, ovr = raw[:, 0], raw[:, 1], raw[:, 2]
        return {"dnsmos_sig": round(float(np.mean(_P_SIG(sig))), 4),
                "dnsmos_bak": round(float(np.mean(_P_BAK(bak))), 4),
                "dnsmos_ovr": round(float(np.mean(_P_OVR(ovr))), 4),
                "dnsmos_windows": len(batch)}
