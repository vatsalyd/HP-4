"""Model-based quality scorers for families B (learned MOS), C (contamination) and
D (ASR reliability). Heavy libraries are imported lazily inside each scorer so
each family can run in its own SSH environment. Scoring rules live in
``quality_postprocess`` and are unit-tested without models.

Every scorer: ``Scorer(cfg, device)`` then ``score(samples, rate, row) -> dict``.
``identity()`` returns what was loaded (repo, revision, file hashes) for receipts.
Unpinned revisions are refused unless ``cfg["allow_unpinned"]`` is true.
"""
import os

import numpy as np
from scipy.signal import resample_poly

from rime.common.artifacts import sha256_file
from rime.part1_data import quality_postprocess as qp


def _to_rate(x, rate, target):
    return x if rate == target else resample_poly(np.asarray(x, dtype=np.float64), target, rate)


def _check_pin(cfg, key="revision"):
    if not cfg.get(key) and not cfg.get("allow_unpinned"):
        raise ValueError(f"{cfg.get('repo', 'model')}: no pinned {key}; set it or allow_unpinned for a pilot")


def _allow_pyannote_globals():
    """pyannote 3.x checkpoints pickle a few plain classes; torch >= 2.6 loads with
    weights_only=True and refuses them unless they are allow-listed."""
    import torch
    allowed = [torch.torch_version.TorchVersion]
    try:
        from pyannote.audio.core.task import Problem, Resolution, Specifications
        allowed += [Problem, Resolution, Specifications]
        from pyannote.audio.core.model import Introspection
        allowed.append(Introspection)
    except ImportError:
        pass
    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals(allowed)


def _token(cfg):
    name = cfg.get("hf_token_env")
    return os.environ.get(name) if name else None


class Scorer:
    NAME = ""
    COLUMNS = []
    DIRECTIONS = {}
    EXPLORATORY = []

    def __init__(self, cfg, device="cpu"):
        self.cfg, self.device = dict(cfg), device

    def identity(self):
        return {k: v for k, v in self.cfg.items() if k not in {"hf_token_env"}}


# ---------------- family A: extended signal measures (numpy/scipy) ----------------

class SignalExtended(Scorer):
    NAME = "signal_extended"
    from rime.part1_data import quality_signal as _qs
    COLUMNS = list(_qs.COLUMNS)
    DIRECTIONS = dict(_qs.DIRECTIONS)
    EXPLORATORY = list(_qs.EXPLORATORY)

    def score(self, x, rate, row):
        return self._qs.compute(x, rate)


# ---------------- family B: learned quality predictors ----------------

class DnsmosP835(Scorer):
    NAME = "dnsmos_p835"
    COLUMNS = ["dnsmos_sig", "dnsmos_bak", "dnsmos_ovr", "dnsmos_windows"]
    DIRECTIONS = {"dnsmos_sig": "low", "dnsmos_bak": "low", "dnsmos_ovr": "low"}

    def __init__(self, cfg, device="cpu"):
        super().__init__(cfg, device)
        from rime.part1_data.dnsmos import DNSMOS
        self.model = DNSMOS(cfg["model_path"], cfg.get("sha256") or None)

    def score(self, x, rate, row):
        return self.model.score(x, rate)


class DnsmosP808(Scorer):
    """Single overall MOS (microsoft/DNS-Challenge DNSMOS/DNSMOS/model_v8.onnx)."""
    NAME = "dnsmos_p808"
    COLUMNS = ["dnsmos_p808"]
    DIRECTIONS = {"dnsmos_p808": "low"}

    def __init__(self, cfg, device="cpu"):
        super().__init__(cfg, device)
        if cfg.get("sha256") and sha256_file(cfg["model_path"]) != cfg["sha256"]:
            raise ValueError("DNSMOS P.808 model hash mismatch")
        import onnxruntime as ort
        self.session = ort.InferenceSession(cfg["model_path"], providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def score(self, x, rate, row=None):
        import librosa
        from rime.part1_data.dnsmos import windows
        values = []
        for segment in windows(_to_rate(x, rate, 16000)):
            # Reference dnsmos_local.py: 120-band log-mel of the window minus its last hop.
            mel = librosa.feature.melspectrogram(y=segment[:-160], sr=16000, n_fft=321, hop_length=160, n_mels=120)
            mel = (librosa.power_to_db(mel, ref=np.max) + 40) / 40
            out = self.session.run(None, {self.input_name: mel.T[np.newaxis].astype(np.float32)})[0]
            values.append(float(np.asarray(out).reshape(-1)[0]))
        return {"dnsmos_p808": round(float(np.mean(values)), 4)}


class Nisqa(Scorer):
    """NISQA v2 via torchmetrics: overall MOS and four diagnostic dimensions."""
    NAME = "nisqa"
    COLUMNS = ["nisqa_mos", "nisqa_noisiness", "nisqa_discontinuity", "nisqa_coloration", "nisqa_loudness"]
    DIRECTIONS = {c: "low" for c in COLUMNS}  # NISQA dimensions are MOS-like: higher is better

    def score(self, x, rate, row):
        import torch
        from torchmetrics.functional.audio.nisqa import non_intrusive_speech_quality_assessment as nisqa
        wave = torch.tensor(np.asarray(x, dtype=np.float32))
        values = nisqa(wave, rate).detach().cpu().numpy().reshape(-1)
        if values.size != 5:
            raise ValueError(f"Unexpected NISQA output size {values.size}")
        return {c: round(float(v), 4) for c, v in zip(self.COLUMNS, values)}


class Squim(Scorer):
    """TorchAudio-SQUIM objective: estimated STOI, PESQ and SI-SDR without a reference."""
    NAME = "squim"
    COLUMNS = ["squim_stoi", "squim_pesq", "squim_sisdr"]
    DIRECTIONS = {c: "low" for c in COLUMNS}

    def __init__(self, cfg, device="cpu"):
        super().__init__(cfg, device)
        import torchaudio
        self.model = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().to(device).eval()

    def score(self, x, rate, row):
        import torch
        wave = torch.tensor(_to_rate(x, rate, 16000), dtype=torch.float32)[None].to(self.device)
        with torch.inference_mode():
            stoi, pesq, sisdr = self.model(wave)
        return {"squim_stoi": round(float(stoi), 4), "squim_pesq": round(float(pesq), 4),
                "squim_sisdr": round(float(sisdr), 4)}


class Utmos(Scorer):
    """UTMOS22-strong exactly as pinned for Part 4 (SpeechMOS v1.2.0 source + release weights)."""
    NAME = "utmos"
    COLUMNS = ["utmos"]
    DIRECTIONS = {"utmos": "low"}

    def __init__(self, cfg, device="cpu"):
        super().__init__(cfg, device)
        import sys
        import torch
        if cfg.get("weights_sha256") and sha256_file(cfg["weights_path"]) != cfg["weights_sha256"]:
            raise ValueError("UTMOS weights hash mismatch")
        sys.path.insert(0, cfg["source_dir"])
        from speechmos.utmos22.strong.model import UTMOS22Strong
        model = UTMOS22Strong()
        model.load_state_dict(torch.load(cfg["weights_path"], map_location="cpu", weights_only=True), strict=True)
        self.model = model.to(device).eval()

    def score(self, x, rate, row):
        import torch
        wave = torch.tensor(np.asarray(x, dtype=np.float32))[None].to(self.device)
        with torch.inference_mode():
            return {"utmos": round(float(self.model(wave, rate).item()), 4)}


class Brouhaha(Scorer):
    """pyannote/brouhaha: frame VAD, SNR and C50 (reverberation) in one pass."""
    NAME = "brouhaha"
    COLUMNS = ["brouhaha_snr_db", "brouhaha_c50_db", "brouhaha_speech_ratio"]
    DIRECTIONS = {"brouhaha_snr_db": "low", "brouhaha_c50_db": "low"}
    EXPLORATORY = ["brouhaha_speech_ratio"]

    def __init__(self, cfg, device="cpu"):
        super().__init__(cfg, device)
        _check_pin(cfg)
        import torch
        from pyannote.audio import Inference, Model
        _allow_pyannote_globals()
        model = Model.from_pretrained(cfg["repo"], revision=cfg.get("revision"), use_auth_token=_token(cfg))
        self.inference = Inference(model, device=torch.device(device))

    def score(self, x, rate, row):
        import torch
        wave = torch.tensor(_to_rate(x, rate, 16000), dtype=torch.float32)[None]
        out = self.inference({"waveform": wave, "sample_rate": 16000})
        return qp.brouhaha_summary(np.asarray(out.data))


class Aesthetics(Scorer):
    """Meta Audiobox Aesthetics: production quality, content usefulness/enjoyment, complexity."""
    NAME = "aesthetics"
    COLUMNS = ["aes_pq", "aes_cu", "aes_ce", "aes_pc"]
    DIRECTIONS = {"aes_pq": "low", "aes_cu": "low", "aes_ce": "low"}
    EXPLORATORY = ["aes_pc"]

    def __init__(self, cfg, device="cpu"):
        super().__init__(cfg, device)
        from audiobox_aesthetics.infer import initialize_predictor
        self.predictor = initialize_predictor(cfg.get("checkpoint_path"))

    def score(self, x, rate, row):
        import torch
        wave = torch.tensor(np.asarray(x, dtype=np.float32))[None]
        result = self.predictor.forward([{"path": wave, "sample_rate": rate}])[0]
        return {"aes_pq": round(float(result["PQ"]), 4), "aes_cu": round(float(result["CU"]), 4),
                "aes_ce": round(float(result["CE"]), 4), "aes_pc": round(float(result["PC"]), 4)}


# ---------------- family C: contamination detectors ----------------

class AudioTags(Scorer):
    """AudioSet tagging (default MIT/ast-finetuned-audioset-10-10-0.4593); 10 s chunks, max over chunks."""
    NAME = "audio_tags"
    COLUMNS = list(qp.TAG_GROUPS) + ["tag_speech", "tag_nonspeech_max"]
    DIRECTIONS = {**{g: "high" for g in qp.TAG_GROUPS}, "tag_nonspeech_max": "high", "tag_speech": "low"}

    def __init__(self, cfg, device="cpu"):
        super().__init__(cfg, device)
        _check_pin(cfg)
        from transformers import ASTForAudioClassification, AutoFeatureExtractor
        self.extractor = AutoFeatureExtractor.from_pretrained(cfg["repo"], revision=cfg.get("revision"))
        self.model = ASTForAudioClassification.from_pretrained(cfg["repo"], revision=cfg.get("revision")).to(device).eval()
        self.labels = self.model.config.id2label

    def score(self, x, rate, row):
        import torch
        y = _to_rate(x, rate, 16000).astype(np.float32)
        chunk = 16000 * 10
        best = None
        for start in range(0, max(1, len(y) - 16000 // 2), chunk):
            piece = y[start:start + chunk]
            inputs = self.extractor(piece, sampling_rate=16000, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                probs = torch.sigmoid(self.model(**inputs).logits)[0].cpu().numpy()
            best = probs if best is None else np.maximum(best, probs)
        return qp.group_tag_scores({self.labels[i]: p for i, p in enumerate(best)})


class _PyannoteFile:
    @staticmethod
    def file(x, rate):
        import torch
        return {"waveform": torch.tensor(_to_rate(x, rate, 16000), dtype=torch.float32)[None], "sample_rate": 16000}


class Overlap(Scorer, _PyannoteFile):
    """Overlapped-speech share from pyannote/segmentation-3.0 (OSD and VAD pipelines)."""
    NAME = "overlap"
    COLUMNS = ["overlap_s", "overlap_ratio"]
    DIRECTIONS = {"overlap_ratio": "high", "overlap_s": "high"}

    def __init__(self, cfg, device="cpu"):
        super().__init__(cfg, device)
        _check_pin(cfg)
        import torch
        from pyannote.audio import Model
        from pyannote.audio.pipelines import OverlappedSpeechDetection, VoiceActivityDetection
        _allow_pyannote_globals()
        model = Model.from_pretrained(cfg["repo"], revision=cfg.get("revision"), use_auth_token=_token(cfg))
        model.to(torch.device(device))
        params = {"min_duration_on": 0.0, "min_duration_off": 0.0}
        self.osd = OverlappedSpeechDetection(segmentation=model)
        self.osd.instantiate(params)
        self.vad = VoiceActivityDetection(segmentation=model)
        self.vad.instantiate(params)

    def score(self, x, rate, row):
        f = self.file(x, rate)
        speech = self.vad(f).get_timeline().support().duration()
        overlap = self.osd(f).get_timeline().support().duration()
        return qp.overlap_summary(speech, overlap)


class Diarization(Scorer, _PyannoteFile):
    """Speaker count and dominant-speaker share from pyannote/speaker-diarization-3.1."""
    NAME = "diarization"
    COLUMNS = ["n_speakers", "dominant_share"]
    DIRECTIONS = {"n_speakers": "high", "dominant_share": "low"}

    def __init__(self, cfg, device="cpu"):
        super().__init__(cfg, device)
        _check_pin(cfg)
        import torch
        from pyannote.audio import Pipeline
        _allow_pyannote_globals()
        source = cfg["repo"]
        if cfg.get("segmentation_path"):
            # Use an already-cached segmentation checkpoint instead of the gated hub copy:
            # fetch only the pipeline's config.yaml and point its segmentation entry locally.
            import tempfile
            import yaml
            from huggingface_hub import hf_hub_download
            config_path = hf_hub_download(cfg["repo"], "config.yaml", revision=cfg.get("revision"), token=_token(cfg))
            with open(config_path, encoding="utf-8") as stream:
                config = yaml.safe_load(stream)
            config["pipeline"]["params"]["segmentation"] = cfg["segmentation_path"]
            handle = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8")
            yaml.safe_dump(config, handle)
            handle.close()
            source = handle.name
        extra = {"revision": cfg["revision"]} if cfg.get("revision") and source == cfg["repo"] else {}
        self.pipeline = Pipeline.from_pretrained(source, use_auth_token=_token(cfg), **extra)  # pyannote 3.x: no revision kwarg
        if self.pipeline is None:
            raise ValueError(f"{cfg['repo']}: download refused (gated model terms not accepted for this token)")
        self.pipeline.to(torch.device(device))

    def score(self, x, rate, row):
        annotation = self.pipeline(self.file(x, rate))
        durations = {}
        for segment, _, speaker in annotation.itertracks(yield_label=True):
            durations[speaker] = durations.get(speaker, 0.0) + segment.duration
        return qp.diarization_summary(durations)


class SpeakerConsistency(Scorer):
    """WavLM-base-plus-sv (as pinned for Part 4) on 1.5 s windows, 0.75 s hop."""
    NAME = "speaker_consistency"
    COLUMNS = ["spk_consistency_mean", "spk_consistency_min"]
    DIRECTIONS = {c: "low" for c in COLUMNS}

    def __init__(self, cfg, device="cpu"):
        super().__init__(cfg, device)
        _check_pin(cfg)
        from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(cfg["repo"], revision=cfg.get("revision"))
        self.model = WavLMForXVector.from_pretrained(cfg["repo"], revision=cfg.get("revision")).to(device).eval()

    def score(self, x, rate, row):
        import torch
        y = _to_rate(x, rate, 16000).astype(np.float32)
        win, hop = 24000, 12000
        pieces = [y[s:s + win] for s in range(0, len(y) - win + 1, hop)]
        if len(pieces) < 2:
            return qp.embedding_consistency([])
        inputs = self.extractor(pieces, sampling_rate=16000, return_tensors="pt", padding=True).to(self.device)
        with torch.inference_mode():
            embeddings = self.model(**inputs).embeddings.cpu().numpy()
        return qp.embedding_consistency(embeddings)


# ---------------- family D: ASR reliability ----------------

class CtcReliability(Scorer):
    """Maithili w2v-BERT 2.0 CTC: posterior confidence, greedy-text disagreement with the
    pipeline's RNN-T text, and a forced alignment of that RNN-T text.

    Needs ``row["reference_text"]`` (the RNN-T transcript from the ASR table) for the
    alignment and disagreement columns; without it only confidence is computed.
    """
    NAME = "ctc_reliability"
    COLUMNS = ["ctc_conf_mean", "ctc_entropy_mean", "ctc_blank_ratio", "asr_disagreement_cer",
               "align_logprob_mean", "align_low_conf_ratio", "align_start_gap_s", "align_end_gap_s",
               "align_chars_per_s", "align_oov_ratio"]
    DIRECTIONS = {"ctc_conf_mean": "low", "ctc_entropy_mean": "high", "ctc_blank_ratio": "high",
                  "asr_disagreement_cer": "high", "align_logprob_mean": "low", "align_low_conf_ratio": "high",
                  "align_end_gap_s": "low", "align_start_gap_s": "low"}
    EXPLORATORY = ["align_chars_per_s", "align_oov_ratio"]

    def __init__(self, cfg, device="cpu"):
        super().__init__(cfg, device)
        _check_pin(cfg)
        from transformers import AutoProcessor, Wav2Vec2BertForCTC
        self.processor = AutoProcessor.from_pretrained(cfg["repo"], revision=cfg.get("revision"))
        self.model = Wav2Vec2BertForCTC.from_pretrained(cfg["repo"], revision=cfg.get("revision")).to(device).eval()
        self.blank = self.processor.tokenizer.pad_token_id

    def score(self, x, rate, row):
        import torch
        import torchaudio.functional as F
        y = _to_rate(x, rate, 16000).astype(np.float32)
        inputs = self.processor(y, sampling_rate=16000, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            log_probs = torch.log_softmax(self.model(**inputs).logits, dim=-1)[0].float().cpu()
        out = qp.ctc_confidence(log_probs.numpy(), self.blank)
        greedy = self.processor.batch_decode(log_probs.argmax(-1)[None])[0]
        reference = (row or {}).get("reference_text", "")
        out["asr_disagreement_cer"] = qp.cer(reference, greedy) if reference else float("nan")
        frame_s = len(y) / 16000 / log_probs.shape[0]
        text = qp.normalize_text(reference).replace(" ", self.processor.tokenizer.word_delimiter_token or "|")
        vocab = self.processor.tokenizer.get_vocab()
        ids = [vocab[c] for c in text if c in vocab]
        n_oov = sum(c not in vocab for c in text)
        if ids and log_probs.shape[0] >= 2 * len(ids):
            labels, scores = F.forced_align(log_probs[None], torch.tensor([ids], dtype=torch.int32), blank=self.blank)
            labels, scores = labels[0].numpy(), scores[0].numpy()
            emitted = np.flatnonzero((labels != self.blank) & np.r_[True, labels[1:] != labels[:-1]])
            out.update(qp.alignment_summary(emitted, scores[emitted], log_probs.shape[0], frame_s, n_oov, len(text)))
        else:
            out.update(qp.alignment_summary([], [], log_probs.shape[0], frame_s, n_oov, len(text)))
        return out


REGISTRY = {cls.NAME: cls for cls in (SignalExtended, DnsmosP835, DnsmosP808, Nisqa, Squim, Utmos, Brouhaha, Aesthetics,
                                      AudioTags, Overlap, Diarization, SpeakerConsistency, CtcReliability)}
