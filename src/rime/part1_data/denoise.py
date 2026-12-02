"""P1-05 early subtask: label-free calibration comparison of DeepFilterNet, VAD trimming and KenLM.

Arms on the same 100 v2 calibration clips (calibration stages never read the sealed audit half;
denoise_audit.py applies the frozen recipe to it in separate folders):
- original: the exported calibration audio;
- resample: the DeepFilterNet rate round trip without enhancement (spec 7.3 bypass control);
- dfn: the same round trip with DeepFilterNet3;
- vad: Silero leading/trailing-silence trim, a separate experiment (spec P1-05 item 6).
IndicConformer transcribes every arm with identical settings, and a KenLM model built only from
training-eligible transcripts (the v2 exclusion ledger applied) scores those transcripts.

This is evidence for the gate, not a gate decision: native gold CER/WER and blinded listening are
still required. DeepFilterNet (p1-denoise) and IndicConformer/Silero/KenLM (p1-asr) live in separate
environments, so each stage imports its libraries only when it runs. A failed derivation stays a
failure; it never falls back to the original audio.
"""
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata

import numpy as np

from rime.common.artifacts import (active_path, atomic_stream, json_hash, preserve_bytes,
                                   sha256_file, single_writer, write_csv, write_json)


SPLITS = ("calibration", "audit")
ARMS = ("resample", "dfn", "vad")
LENGTH_PRESERVING = {"resample", "dfn"}
MAX_LENGTH_DRIFT = 2  # samples a rate round trip may add or drop
MAX_LAG_MS = 50
DERIVED_COLUMNS = [
    "source_id", "arm", "parent_audio_sha256", "derived_path", "derived_sha256", "status",
    "failure_reason", "parent_sample_rate", "parent_channels", "sample_rate", "parent_samples",
    "derived_samples", "trim_start_seconds", "trim_end_seconds", "lag_samples", "clipped_samples", "seconds",
]
TRANSCRIPT_COLUMNS = ["arm", "source_id", "decoder", "parent_audio_sha256", "input_path", "input_sha256",
                      "status", "text", "failure_reason", "seconds"]
SCORE_COLUMNS = ["arm", "source_id", "decoder", "input_sha256", "normalized_text", "words", "oov_words",
                 "perplexity", "lm_status", "kenlm_keep"]
LISTENING_COLUMNS = ["pair_id", "audio_1", "audio_2", "same_words", "changed_or_missing_words",
                     "consonant_damage", "artifacts_in", "clearer", "speaker_changed", "notes",
                     "reviewer_name", "native_maithili"]
MAPPING_COLUMNS = ["pair_id", "source_id", "parent_audio_sha256", "audio_1_arm", "audio_1_sha256",
                   "audio_2_arm", "audio_2_sha256"]
TAGS = re.compile(r"<[^>]*>|\[[^\]]*\]")
# Exactly what the onnxruntime CUDA provider links. Never libnvblas/libcufftw: loaded globally they
# intercept every BLAS/FFTW call in the process (NVBLAS without a CPU BLAS segfaults).
CUDA_LIBRARIES = ("libcudart.so", "libcublas.so", "libcublasLt.so", "libcufft.so", "libcurand.so",
                  "libnvrtc.so", "libnvrtc-builtins.so", "libcudnn")


class NoSpeech(Exception):
    """VAD found no speech: a deliberate rejection, distinct from a processing failure."""


def now():
    return datetime.now(timezone.utc).isoformat()


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    required = {"schema_version", "dev_dir", "manifest_dir", "reservation_ledger", "output_dir", "run_dir",
                "listening_dir", "seed", "denoiser", "vad", "asr", "kenlm"}
    if (not isinstance(config, dict) or set(config) != required
            or config["schema_version"] != "rime-p1-denoise-calibration-v1"):
        raise ValueError("Configuration keys do not match the denoising-calibration contract")
    if config["reservation_ledger"] != f"dev_reserved_{Path(config['dev_dir']).name}.csv":
        raise ValueError("The exclusion ledger must belong to the configured development version")
    denoiser, vad, asr, lm = (config[key] for key in ("denoiser", "vad", "asr", "kenlm"))
    if (not all(isinstance(part, dict) for part in (denoiser, vad, asr, lm)) or type(config["seed"]) is not int
            or type(denoiser.get("sample_rate")) is not int or denoiser["sample_rate"] <= 0
            or vad.get("sample_rate") not in (8000, 16000) or asr.get("sample_rate") != 16000
            or not asr.get("decoders") or set(asr["decoders"]) - {"ctc", "rnnt"}
            or type(lm.get("order")) is not int or lm["order"] < 2
            or not 0 < lm.get("heldout_fraction", 0) < 0.5 or not 0 < lm.get("keep_quantile", 0) <= 1):
        raise ValueError("Invalid denoiser/VAD/ASR/KenLM settings")
    return config


def locations(repo, config):
    repo = Path(repo).resolve()
    paths = dict(repo=repo, dev=active_path(repo, config["dev_dir"], "evaluation/dev"),
                 manifests=active_path(repo, config["manifest_dir"], "data/manifests"),
                 output=active_path(repo, config["output_dir"], "data/processed"),
                 run=active_path(repo, config["run_dir"], "runs/part1_data"),
                 listening=active_path(repo, config["listening_dir"], "evaluation/dev"))
    if paths["listening"].is_relative_to(paths["dev"]) or paths["dev"].is_relative_to(paths["listening"]):
        raise ValueError("The listening pack must not share the development review folder")
    return paths


def code_identity():
    base = Path(__file__).resolve().parents[1]
    files = [base / "common/artifacts.py", Path(__file__).resolve()]
    for extra in (base / "part1_data/denoise_audit.py", base.parents[1] / "scripts/data/denoise_calibration.py",
                  base.parents[1] / "scripts/data/denoise_audit.py"):
        if extra.is_file():
            files.append(extra)
    return {str(path.relative_to(base.parents[1])).replace("\\", "/"): sha256_file(path)
            for path in files}


def runtime(*packages):
    versions = {}
    for name in ("numpy", "soundfile") + packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not_installed"
    return dict(python=sys.version.split()[0], platform=platform.platform(), hostname=platform.node(),
                packages=versions)


def _bind(path, identity):
    """Resume only an identical recipe; a changed input/code/model needs a new output version."""
    recipe = json_hash(identity)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))["recipe_sha256"] != recipe:
            raise ValueError(f"{path.name}: inputs, code, model or settings changed; use new run/output versions")
    else:
        write_json(path, dict(created_utc=now(), recipe_sha256=recipe, identity=identity))
    return recipe


def _attempt(path, record):
    attempts = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    write_json(path, attempts + [record])


def _rank(seed, salt, value):
    return hashlib.sha256(f"{seed}|{salt}|{value}".encode("utf-8")).hexdigest()


def split_items(paths, split):
    """One exported development half, hash-checked; only that half's folder is opened."""
    if split not in SPLITS:
        raise ValueError(f"Unknown development split: {split}")
    name = split.capitalize()
    selection = json.loads((paths["dev"] / "selection.json").read_text(encoding="utf-8"))
    root = paths["dev"] / split
    rows = read_csv(root / "clips.csv")
    if (len(rows) != selection[split] or len({r["source_id"] for r in rows}) != len(rows)
            or len({r["audio_sha256"] for r in rows}) != len(rows)):
        raise ValueError(f"{name} list differs from its selection receipt")
    items = []
    for row in rows:
        path = (root / row["audio_path"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"{name} audio escapes its folder: {row['source_id']}")
        if sha256_file(path) != row["audio_sha256"]:
            raise ValueError(f"{name} audio changed: {row['source_id']}; preserve it and investigate")
        items.append(dict(source_id=row["source_id"], audio_sha256=row["audio_sha256"], path=path,
                          relative=path.relative_to(paths["repo"]).as_posix()))
    return sorted(items, key=lambda item: item["source_id"])


def calibration_items(paths):
    """The exported calibration clips, hash-checked; the audit half is never opened."""
    return split_items(paths, "calibration")


def read_mono(path):
    import soundfile as sf
    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return (data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]).astype(np.float32), rate, data.shape[1]


def write_pcm16(path, samples, rate):
    """Mono 16-bit PCM for every derived arm; out-of-range samples are counted, not hidden."""
    import soundfile as sf
    limit = 32767 / 32768
    clipped = int(np.count_nonzero((samples > limit) | (samples < -1.0)))
    pcm = np.round(np.clip(samples, -1.0, limit) * 32768).astype(np.int16)
    with atomic_stream(path, binary=True) as stream:
        sf.write(stream, pcm, rate, subtype="PCM_16", format="WAV")
    return sha256_file(path), clipped


def fit_length(samples, length):
    drift = len(samples) - length
    if abs(drift) > MAX_LENGTH_DRIFT:
        raise ValueError(f"length_changed_by_{drift}_samples")
    return samples[:length] if drift > 0 else np.pad(samples, (0, -drift))


def estimate_lag(reference, derived, rate):
    """Cross-correlation lag in samples (positive: derived is late), searched within MAX_LAG_MS."""
    limit = int(rate * MAX_LAG_MS / 1000)
    size = 1 << (len(reference) + len(derived) - 1).bit_length()
    spectrum = np.fft.rfft(derived.astype(np.float64), size) * np.conj(np.fft.rfft(reference.astype(np.float64), size))
    correlation = np.fft.irfft(spectrum, size)
    lags = np.concatenate([np.arange(limit + 1), np.arange(-limit, 0)])
    return int(lags[np.argmax(np.concatenate([correlation[:limit + 1], correlation[-limit:]]))])


def _resample(torchaudio, tensor, source, target):
    return tensor if source == target else torchaudio.functional.resample(tensor, source, target)


def resample_transform(repo, config):
    """Bypass control: the DeepFilterNet rate round trip with no enhancement."""
    import torch
    import torchaudio
    rate = config["denoiser"]["sample_rate"]
    def run(samples, source):
        x = torch.from_numpy(samples)[None]
        return _resample(torchaudio, _resample(torchaudio, x, source, rate), rate, source)[0].numpy(), {}
    return run, dict(round_trip_rate=rate, resampler="torchaudio.functional.resample defaults",
                     runtime=runtime("torch", "torchaudio")), lambda: {}


def dfn_transform(repo, config):
    import torch
    import torchaudio
    from df.enhance import enhance, init_df
    settings = config["denoiser"]
    model_dir = Path(repo) / settings["model_dir"]
    weights = [model_dir / "config.ini"] + sorted((model_dir / "checkpoints").glob("*"))
    files = {path.relative_to(model_dir).as_posix(): sha256_file(path) for path in weights}
    model, state, _ = init_df(model_base_dir=str(model_dir), post_filter=settings["post_filter"],
                              log_level="ERROR", log_file=None)
    rate = state.sr()
    if rate != settings["sample_rate"]:
        raise ValueError(f"DeepFilterNet runs at {rate} Hz, not the configured {settings['sample_rate']} Hz")
    def run(samples, source):
        x = _resample(torchaudio, torch.from_numpy(samples)[None], source, rate)
        # pad=True compensates the STFT delay, so output and input stay sample-aligned.
        y = enhance(model, state, x, pad=True, atten_lim_db=settings["atten_lim_db"])
        return _resample(torchaudio, y.detach().cpu().float(), rate, source)[0].numpy(), {}
    def stats():
        return dict(device=str(next(model.parameters()).device),
                    peak_gpu_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0)
    return run, dict(settings, model_files=files, round_trip_rate=rate,
                     resampler="torchaudio.functional.resample defaults",
                     runtime=runtime("deepfilternet", "torch", "torchaudio")), stats


def vad_transform(repo, config):
    import torch
    import torchaudio
    from silero_vad import get_speech_timestamps, load_silero_vad
    settings = config["vad"]
    model = load_silero_vad()
    rate = settings["sample_rate"]
    options = {key: settings[key] for key in ("threshold", "min_speech_duration_ms",
                                               "min_silence_duration_ms", "speech_pad_ms")}
    def run(samples, source):
        detect = _resample(torchaudio, torch.from_numpy(samples)[None], source, rate)[0]
        spans = get_speech_timestamps(detect, model, sampling_rate=rate, **options)
        if not spans:
            raise NoSpeech()
        # Keep everything from the first to the last speech span; nothing inside is cut.
        start = spans[0]["start"] * source // rate
        end = min(len(samples), -(-spans[-1]["end"] * source // rate))
        return samples[start:end], dict(trim_start_seconds=f"{start / source:.6f}",
                                        trim_end_seconds=f"{(len(samples) - end) / source:.6f}")
    return run, dict(settings, runtime=runtime("silero-vad", "torch", "torchaudio")), lambda: {}


TRANSFORMS = dict(resample=resample_transform, dfn=dfn_transform, vad=vad_transform)


def _check_derived(paths, row, item):
    if row["parent_audio_sha256"] != item["audio_sha256"]:
        raise ValueError(f"Derived row has a different parent: {row['source_id']}")
    if row["status"] != "complete":
        return None
    path = active_path(paths["repo"], row["derived_path"], "data/processed")
    if not path.is_relative_to(paths["output"]) or not path.is_file() or sha256_file(path) != row["derived_sha256"]:
        raise ValueError(f"Derived audio changed or missing: {row['source_id']}; preserve it and investigate")
    return path


def _derive_one(paths, arm, item, run):
    row = dict.fromkeys(DERIVED_COLUMNS, "")
    row.update(source_id=item["source_id"], arm=arm, parent_audio_sha256=item["audio_sha256"], status="failed")
    clock = time.perf_counter()
    try:
        samples, rate, channels = read_mono(item["path"])
        row.update(parent_sample_rate=rate, parent_channels=channels, sample_rate=rate, parent_samples=len(samples))
        derived, info = run(samples, rate)
        derived = np.asarray(derived, dtype=np.float32)
        if derived.ndim != 1 or not derived.size or not np.isfinite(derived).all():
            raise ValueError("empty_multichannel_or_nonfinite_output")
        if arm in LENGTH_PRESERVING:
            derived = fit_length(derived, len(samples))
            row["lag_samples"] = estimate_lag(samples, derived, rate)
        elif len(derived) > len(samples):
            raise ValueError("trim_lengthened_audio")
        target = paths["output"] / arm / f"{item['source_id']}.wav"
        digest, clipped = write_pcm16(target, derived, rate)
        row.update(info, derived_path=target.relative_to(paths["repo"]).as_posix(), derived_sha256=digest,
                   derived_samples=len(derived), clipped_samples=clipped, status="complete")
    except NoSpeech:
        row.update(status="rejected_no_speech", failure_reason="vad_found_no_speech")
    except Exception as exc:  # recorded per clip and counted in the report; never replaced by the original
        row.update(status="failed", failure_reason=f"{type(exc).__name__}: {exc}"[:300])
    row["seconds"] = f"{time.perf_counter() - clock:.3f}"
    return {key: str(value) for key, value in row.items()}


def derive(repo, config, arm, transform, *, split="calibration"):
    """One arm's derived audio for every clip of one half; resumable, failures retried on rerun."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    run, identity, stats = transform
    paths = locations(repo, config)
    out = paths["output"] / arm
    manifest = out / "derived_manifest.csv"
    with single_writer(paths["run"]), single_writer(out):
        items = split_items(paths, split)
        recipe = _bind(paths["run"] / f"derive_{arm}.json", dict(
            stage="derive", arm=arm, split=split, clips=[[i["source_id"], i["audio_sha256"]] for i in items],
            code=code_identity(), transform=identity))
        state = {r["source_id"]: r for r in read_csv(manifest)} if manifest.exists() else {}
        started, clock, processed = now(), time.monotonic(), 0
        for item in items:
            old = state.get(item["source_id"])
            if old and old["status"] != "failed":
                _check_derived(paths, old, item)
                continue
            state[item["source_id"]] = _derive_one(paths, arm, item, run)
            processed += 1
            write_csv(manifest, [state[i["source_id"]] for i in items if i["source_id"] in state], DERIVED_COLUMNS)
        rows = [state[i["source_id"]] for i in items]
        write_csv(manifest, rows, DERIVED_COLUMNS)
        counts = dict(Counter(r["status"] for r in rows))
        _attempt(paths["run"] / f"derive_{arm}.attempts.json", dict(
            started_utc=started, ended_utc=now(), processed=processed,
            seconds=round(time.monotonic() - clock, 3), status_counts=counts, **stats()))
        return dict(arm=arm, items=len(rows), status_counts=counts, processed_this_run=processed,
                    manifest=manifest.relative_to(paths["repo"]).as_posix(), recipe_sha256=recipe)


def pin_hub_revision(hub, repo, revision):
    """Route hub downloads for `repo` to the pinned commit and record each request.

    The IndicConformer remote code calls snapshot_download without a revision, i.e. "main": offline
    that is unresolvable, and online it would silently take newer weights than the pinned code.
    """
    requests = []
    for name in ("snapshot_download", "hf_hub_download"):
        def pinned(*args, _name=name, _original=getattr(hub, name), **kwargs):
            repo_id = kwargs.get("repo_id", args[0] if args else None)
            if repo_id == repo:
                if kwargs.get("revision") not in (None, "main", revision):
                    raise ValueError(f"{repo} requested revision {kwargs['revision']}, not the pinned {revision}")
                kwargs["revision"] = revision
            requests.append(dict(call=_name, repo_id=repo_id, revision=kwargs.get("revision")))
            return _original(*args, **kwargs)
        setattr(hub, name, pinned)
    return requests


def preload_cuda_libraries():
    """Load the CUDA 12/cuDNN 9 libraries that pip installed with torch, so onnxruntime-gpu finds them.

    onnxruntime-gpu 1.20 searches only the system loader path, which has no cuDNN 9 on the SSH machine,
    and then silently falls back to CPU (onnxruntime 1.21+ ships preload_dlls for this). Returns file names.
    """
    import ctypes
    spec = importlib.util.find_spec("nvidia")
    roots = [Path(p) for p in spec.submodule_search_locations or []] if spec else []
    pending = [path for root in roots for path in sorted(root.glob("*/lib/lib*.so*"))
               if path.name.startswith(CUDA_LIBRARIES)]
    loaded = []
    while pending:
        # Retry until no progress: a library loads once the ones it depends on are loaded.
        failed = []
        for path in pending:
            try:
                ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
                loaded.append(path.name)
            except OSError:
                failed.append(path)
        if len(failed) == len(pending):
            break
        pending = failed
    return loaded


def check_providers(used, requested):
    """Fail closed: a session that fell back to another provider would misreport the recipe and its cost."""
    if not used:
        raise RuntimeError("IndicConformer created no ONNX sessions; providers cannot be verified")
    wrong = sorted({tuple(p) for p in used if not p or p[0] != requested[0]})
    if wrong:
        raise RuntimeError(f"ONNX sessions run on {wrong} instead of {requested[0]}; check the CUDA/cuDNN libraries")


def indicconformer(repo, config):
    """Pinned IndicConformer, offline; its ONNX sessions must use the configured providers."""
    settings = config["asr"]
    os.environ.setdefault("HF_HOME", str(Path(repo).resolve() / settings["hf_home"]))
    os.environ["HF_HUB_OFFLINE"] = "1"
    preloaded = preload_cuda_libraries() if "CUDAExecutionProvider" in settings["providers"] else []
    import huggingface_hub
    import onnxruntime
    import torch
    import torchaudio
    from transformers import AutoModel
    hub_requests = pin_hub_revision(huggingface_hub, settings["repo"], settings["revision"])
    sessions = []
    class PinnedSession(onnxruntime.InferenceSession):
        def __init__(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kwargs):
            super().__init__(path_or_bytes, sess_options, providers=settings["providers"], **kwargs)
            sessions.append(self)
    # The remote model code builds its own sessions; otherwise ORT would try TensorRT first.
    onnxruntime.InferenceSession = PinnedSession
    model = AutoModel.from_pretrained(settings["repo"], revision=settings["revision"], trust_remote_code=True)
    def recognize(samples, rate, decoder):
        wav = _resample(torchaudio, torch.from_numpy(samples)[None], rate, settings["sample_rate"])
        with torch.inference_mode():
            text = model(wav, settings["language"], decoder)
        return str(text[0] if isinstance(text, (list, tuple)) else text)
    # Warm up every decoder so all sessions exist (and load time stays out of per-clip timing), then verify.
    warmup = (np.random.default_rng(0).standard_normal(settings["sample_rate"]) * 1e-3).astype(np.float32)
    for decoder in settings["decoders"]:
        recognize(warmup, settings["sample_rate"], decoder)
    check_providers([s.get_providers() for s in sessions], settings["providers"])
    def stats():
        return dict(onnx_providers=sorted({tuple(s.get_providers()) for s in sessions}),
                    hub_requests=[dict(r) for r in {tuple(r.items()) for r in hub_requests}],
                    cuda_libraries_preloaded=len(preloaded), cuda=torch.cuda.is_available())
    return recognize, dict(settings, remote_code_downloads="pinned to revision",
                           runtime=runtime("torch", "torchaudio", "transformers", "onnxruntime-gpu",
                                           "huggingface-hub")), stats


def _asr_inputs(paths, items):
    """Original clips plus every completed derived file, each bound to its original parent."""
    jobs = [dict(arm="original", source_id=i["source_id"], parent_audio_sha256=i["audio_sha256"],
                 input_path=i["relative"], input_sha256=i["audio_sha256"], path=i["path"]) for i in items]
    by_id = {i["source_id"]: i for i in items}
    for arm in ARMS:
        manifest = paths["output"] / arm / "derived_manifest.csv"
        for row in read_csv(manifest) if manifest.exists() else []:
            if row["source_id"] not in by_id:
                raise ValueError(f"Derived audio outside this clip list: {row['source_id']}")
            path = _check_derived(paths, row, by_id[row["source_id"]])
            if path is not None:
                jobs.append(dict(arm=arm, source_id=row["source_id"], parent_audio_sha256=row["parent_audio_sha256"],
                                 input_path=row["derived_path"], input_sha256=row["derived_sha256"], path=path))
    return jobs


def transcribe(repo, config, recognizer, *, split="calibration"):
    """Same model, language, decoders and 16 kHz conversion for every arm; raw text is kept."""
    recognize, identity, stats = recognizer
    paths = locations(repo, config)
    target = paths["run"] / "asr" / "transcripts.csv"
    decoders = config["asr"]["decoders"]
    with single_writer(paths["run"]):
        jobs = _asr_inputs(paths, split_items(paths, split))
        recipe = _bind(paths["run"] / "asr.json", dict(stage="asr", split=split, code=code_identity(),
                                                       recognizer=identity))
        keys = [(j["arm"], j["source_id"], d) for j in jobs for d in decoders]
        state = {(r["arm"], r["source_id"], r["decoder"]): r for r in read_csv(target)} if target.exists() else {}
        started, clock, processed = now(), time.monotonic(), 0
        for job in jobs:
            audio = None
            for decoder in decoders:
                old = state.get((job["arm"], job["source_id"], decoder))
                if old and old["status"] == "complete" and old["input_sha256"] == job["input_sha256"]:
                    continue
                row = dict({k: job[k] for k in ("arm", "source_id", "parent_audio_sha256", "input_path", "input_sha256")},
                           decoder=decoder, status="failed", text="", failure_reason="")
                start = time.perf_counter()
                try:
                    audio = audio or read_mono(job["path"])
                    row.update(text=recognize(audio[0], audio[1], decoder), status="complete")
                except Exception as exc:  # recorded per clip; the report counts failures
                    row["failure_reason"] = f"{type(exc).__name__}: {exc}"[:300]
                row["seconds"] = f"{time.perf_counter() - start:.3f}"
                state[(job["arm"], job["source_id"], decoder)] = row
                processed += 1
                write_csv(target, [state[k] for k in keys if k in state], TRANSCRIPT_COLUMNS)
        rows = [state[k] for k in keys if k in state]
        write_csv(target, rows, TRANSCRIPT_COLUMNS)
        counts = dict(Counter(r["status"] for r in rows))
        _attempt(paths["run"] / "asr.attempts.json", dict(
            started_utc=started, ended_utc=now(), processed=processed,
            seconds=round(time.monotonic() - clock, 3), status_counts=counts, **stats()))
        return dict(inputs_by_arm=dict(Counter(j["arm"] for j in jobs)), rows=len(rows), status_counts=counts,
                    processed_this_run=processed, transcripts=target.relative_to(paths["repo"]).as_posix(),
                    recipe_sha256=recipe)


def normalize_text(text):
    """NFC; bracketed tags, punctuation and symbols removed; Latin lower-cased; letters, marks, digits kept."""
    text = TAGS.sub(" ", unicodedata.normalize("NFC", text))
    # Format characters (ZWJ/ZWNJ) sit inside Devanagari words, so they are dropped, not split on.
    text = "".join(ch if unicodedata.category(ch)[0] in "LMN" else "" if unicodedata.category(ch) == "Cf" else " "
                   for ch in text)
    return " ".join(text.lower().split())


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def char_distance(a, b):
    """Symmetric 0..1 character disagreement between two hypotheses; not an accuracy measure."""
    return edit_distance(a, b) / max(len(a), len(b), 1)


def reserved_hashes(paths, config, items):
    """The v2 training-exclusion ledger; it must cover every given development clip."""
    ledger = paths["manifests"] / config["reservation_ledger"]
    summary = json.loads(ledger.with_suffix(".summary.json").read_text(encoding="utf-8"))
    listed = {r["audio_sha256"] for r in read_csv(ledger)}
    if listed != set(summary["reserved_audio_hashes"]):
        raise ValueError("Exclusion ledger and its summary disagree; preserve both and investigate")
    if not {i["audio_sha256"] for i in items} <= listed:
        raise ValueError("Development audio is missing from the exclusion ledger; wrong development version")
    return listed


def lm_corpus(paths, config, items):
    """Unique-audio nonempty source transcripts outside the exclusion ledger, split train/held-out."""
    reserved = reserved_hashes(paths, config, items)
    inventory = paths["manifests"] / "source_inventory.csv"
    summary = json.loads((paths["manifests"] / "source_summary.json").read_text(encoding="utf-8"))
    if summary["inventory_sha256"] != sha256_file(inventory):
        raise ValueError("Source inventory differs from its summary hash")
    texts, skipped = {}, Counter()
    for row in read_csv(inventory):
        if row["audio_status"] != "validated_pcm_wav" or row["transcript_group"] != "nonempty_original":
            skipped["no_usable_transcript"] += 1
        elif row["audio_sha256"] in reserved:
            skipped["reserved_development_audio"] += 1
        elif row["audio_sha256"] in texts:
            skipped["duplicate_audio"] += 1
        elif not normalize_text(row["original_transcript"]):
            skipped["empty_after_normalization"] += 1
        else:
            texts[row["audio_sha256"]] = normalize_text(row["original_transcript"])
    train, heldout = [], []
    for audio in sorted(texts):
        share = int(_rank(config["seed"], "lm-heldout", audio), 16) / 16 ** 64
        (heldout if share < config["kenlm"]["heldout_fraction"] else train).append(texts[audio])
    if not train or not heldout:
        raise ValueError("Too little training-eligible text for a KenLM model and a held-out threshold")
    return train, heldout, dict(training_lines=len(train), heldout_lines=len(heldout),
                                skipped_rows=dict(skipped), reserved_audio_hashes=len(reserved))


def _load_kenlm(binary):
    import kenlm
    return kenlm.Model(str(binary))


def perplexity_scorer(model):
    """Sentence perplexity with sentence boundaries, and the out-of-vocabulary word count."""
    def perplexity(text):
        words = text.split()
        return 10 ** (-model.score(text, bos=True, eos=True) / (len(words) + 1)), sum(w not in model for w in words)
    return perplexity


def keep_threshold(perplexity, heldout, quantile):
    """The held-out quantile of training-eligible source text: the KenLM keep cut."""
    reference = sorted(perplexity(line)[0] for line in heldout)
    return reference[max(0, math.ceil(quantile * len(reference)) - 1)]


def score_transcripts(transcripts, perplexity, threshold):
    """One KenLM row per transcript; failed and empty outputs are labelled, never kept."""
    rows = []
    for row in transcripts:
        text = normalize_text(row["text"]) if row["status"] == "complete" else ""
        score = dict(arm=row["arm"], source_id=row["source_id"], decoder=row["decoder"],
                     input_sha256=row["input_sha256"], normalized_text=text, words=len(text.split()),
                     oov_words="", perplexity="", kenlm_keep="false")
        if row["status"] != "complete":
            score["lm_status"] = "asr_failed"
        elif not text:
            score["lm_status"] = "empty_hypothesis"
        else:
            value, oov = perplexity(text)
            score.update(lm_status="scored", oov_words=oov, perplexity=f"{value:.3f}",
                         kenlm_keep=str(value <= threshold).lower())
        rows.append(score)
    return rows


def language_model(repo, config, *, run=subprocess.run, load=_load_kenlm):
    """Build KenLM from training-eligible text (lmplz/build_binary), then score every ASR output."""
    paths = locations(repo, config)
    settings = config["kenlm"]
    lm_dir = paths["run"] / "lm"
    with single_writer(paths["run"]):
        items = calibration_items(paths)
        transcripts = read_csv(paths["run"] / "asr/transcripts.csv")
        train, heldout, corpus = lm_corpus(paths, config, items)
        texts = dict(train="".join(line + "\n" for line in train), heldout="".join(line + "\n" for line in heldout))
        recipe = _bind(paths["run"] / "lm.json", dict(
            stage="kenlm", settings=settings, code=code_identity(), corpus=corpus,
            text_sha256={k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in texts.items()}))
        for name, text in texts.items():
            with atomic_stream(lm_dir / f"{name}.txt") as stream:
                stream.write(text)
        binary, record = lm_dir / f"maithili_{settings['order']}gram.binary", lm_dir / "build.json"
        if record.exists():
            if not binary.is_file() or sha256_file(binary) != json.loads(record.read_text(encoding="utf-8"))["binary_sha256"]:
                raise ValueError("KenLM binary changed after its build record; preserve it and investigate")
        else:
            tools, arpa, partial = paths["repo"] / settings["bin_dir"], lm_dir / "model.arpa", lm_dir / ".model.binary.partial"
            with (lm_dir / "train.txt").open("rb") as source, atomic_stream(arpa, binary=True) as sink:
                # Small corpora lack some count-of-counts; --discount_fallback is KenLM's documented remedy.
                run([str(tools / "lmplz"), "-o", str(settings["order"]), "--discount_fallback", "-S", "1G",
                     "-T", str(lm_dir)], stdin=source, stdout=sink, check=True)
            run([str(tools / "build_binary"), str(arpa), str(partial)], check=True)
            os.replace(partial, binary)
            write_json(record, dict(arpa_sha256=sha256_file(arpa), binary_sha256=sha256_file(binary),
                                    kenlm_commit=settings["commit"], built_utc=now()))
        perplexity = perplexity_scorer(load(binary))
        threshold = keep_threshold(perplexity, heldout, settings["keep_quantile"])
        rows = score_transcripts(transcripts, perplexity, threshold)
        write_csv(lm_dir / "scores.csv", rows, SCORE_COLUMNS)
        report = dict(corpus=corpus, keep_quantile=settings["keep_quantile"], perplexity_threshold=round(threshold, 3),
                      scored_rows=len(rows), recipe_sha256=recipe,
                      note="Threshold is the held-out quantile of training-eligible source text, not a native-calibrated cut.")
        write_json(lm_dir / "summary.json", report)
        return report


def _mean(values):
    values = list(values)
    return round(statistics.fmean(values), 4) if values else None


def compare(repo, config):
    """Label-free summary per arm and decoder. Evidence for the gate, not a gate decision."""
    paths = locations(repo, config)
    decoders = config["asr"]["decoders"]
    with single_writer(paths["run"]):
        items = calibration_items(paths)
        ids = [i["source_id"] for i in items]
        report = dict(calibration_items=len(ids), arms={}, asr={}, kenlm={})
        for arm in ARMS:
            manifest = paths["output"] / arm / "derived_manifest.csv"
            rows = {r["source_id"]: r for r in read_csv(manifest)} if manifest.exists() else {}
            done = [rows[i] for i in ids if i in rows and rows[i]["status"] == "complete"]
            entry = dict(status_counts=dict(Counter(rows[i]["status"] if i in rows else "missing" for i in ids)),
                         clipped_items=sum(int(r["clipped_samples"]) > 0 for r in done),
                         seconds_total=round(sum(float(rows[i]["seconds"]) for i in ids if i in rows), 3))
            if arm in LENGTH_PRESERVING and done:
                entry["max_abs_lag_ms"] = max(abs(int(r["lag_samples"])) * 1000 / int(r["sample_rate"]) for r in done)
            if arm == "vad" and done:
                trimmed = [float(r["trim_start_seconds"]) + float(r["trim_end_seconds"]) for r in done]
                entry["trimmed_seconds"] = dict(median=statistics.median(trimmed), maximum=max(trimmed))
            attempts = paths["run"] / f"derive_{arm}.attempts.json"
            if attempts.exists():
                entry["last_attempt"] = json.loads(attempts.read_text(encoding="utf-8"))[-1]
            report["arms"][arm] = entry
        transcripts = paths["run"] / "asr/transcripts.csv"
        rows = read_csv(transcripts) if transcripts.exists() else []
        text = {(r["arm"], r["source_id"], r["decoder"]): normalize_text(r["text"]) for r in rows if r["status"] == "complete"}
        for arm in ("original",) + ARMS:
            for decoder in decoders:
                hyps = {i: text[(arm, i, decoder)] for i in ids if (arm, i, decoder) in text}
                entry = dict(transcribed=len(hyps), empty=sum(not h for h in hyps.values()),
                             failed=sum(r["status"] == "failed" for r in rows if r["arm"] == arm and r["decoder"] == decoder),
                             mean_characters=_mean(len(h) for h in hyps.values()))
                if arm != "original":
                    entry["mean_char_distance_vs_original"] = _mean(
                        char_distance(text[("original", i, decoder)], h) for i, h in hyps.items()
                        if ("original", i, decoder) in text)
                report["asr"][f"{arm}/{decoder}"] = entry
            if len(decoders) == 2:
                report["asr"][f"{arm}/decoder_disagreement"] = _mean(
                    char_distance(text[(arm, i, decoders[0])], text[(arm, i, decoders[1])]) for i in ids
                    if (arm, i, decoders[0]) in text and (arm, i, decoders[1]) in text)
        scores_path = paths["run"] / "lm/scores.csv"
        scores = read_csv(scores_path) if scores_path.exists() else []
        for arm in ("original",) + ARMS:
            for decoder in decoders:
                subset = [s for s in scores if s["arm"] == arm and s["decoder"] == decoder]
                scored = [s for s in subset if s["lm_status"] == "scored"]
                if subset:
                    report["kenlm"][f"{arm}/{decoder}"] = dict(
                        scored=len(scored), kept=sum(s["kenlm_keep"] == "true" for s in subset),
                        kept_share_of_calibration=round(sum(s["kenlm_keep"] == "true" for s in subset) / len(ids), 4),
                        median_perplexity=round(statistics.median(float(s["perplexity"]) for s in scored), 3) if scored else None,
                        oov_word_rate=round(sum(int(s["oov_words"]) for s in scored) / max(1, sum(int(s["words"]) for s in scored)), 4))
        report.update(
            routes=dict(denoise="Compare dfn/* with resample/* (rate-only control) and original/*.",
                        vad_kenlm="Compare vad/* with original/*, then kenlm kept counts per arm."),
            note="Label-free evidence only; no gate decision. Fewer empty outputs, decoder agreement or lower "
                 "perplexity do not prove correct Maithili words: the gate needs native-gold CER/WER and the "
                 "blinded listening pack. The sealed audit half was not read.")
        write_json(paths["run"] / "comparison.json", report)
        return report


def listening_pack(repo, config):
    """Blinded pairs of the resample-only control and DeepFilterNet (same rate/format); mapping kept private."""
    paths = locations(repo, config)
    target = paths["listening"]
    with single_writer(paths["run"]), single_writer(target.parent / ("." + target.name + ".lock")):
        if target.exists():
            raise FileExistsError("Listening pack already exists; preserve its judgments and use a new version")
        items = calibration_items(paths)
        arms = {arm: {r["source_id"]: r for r in read_csv(paths["output"] / arm / "derived_manifest.csv")}
                for arm in ("resample", "dfn")}
        pairs, missing = [], []
        for item in sorted(items, key=lambda i: _rank(config["seed"], "pair-order", i["source_id"])):
            rows = [arms[arm].get(item["source_id"]) for arm in ("resample", "dfn")]
            if any(row is None or _check_derived(paths, row, item) is None for row in rows):
                missing.append(item["source_id"])
                continue
            if int(_rank(config["seed"], "pair-side", item["source_id"]), 16) % 2:
                rows.reverse()
            pairs.append((f"pair_{len(pairs) + 1:03d}", item, rows))
        if not pairs:
            raise ValueError("No calibration clip has both resample-only and DeepFilterNet audio")
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", suffix=".partial", dir=target.parent))
        sheet, mapping = [], []
        for pair_id, item, rows in pairs:
            names = [f"audio/{pair_id}_{side}.wav" for side in (1, 2)]
            for name, row in zip(names, rows):
                preserve_bytes(staging / name, (paths["repo"] / row["derived_path"]).read_bytes(), row["derived_sha256"])
            sheet.append(dict(pair_id=pair_id, audio_1=names[0], audio_2=names[1]))
            mapping.append(dict(pair_id=pair_id, source_id=item["source_id"], parent_audio_sha256=item["audio_sha256"],
                                audio_1_arm=rows[0]["arm"], audio_1_sha256=rows[0]["derived_sha256"],
                                audio_2_arm=rows[1]["arm"], audio_2_sha256=rows[1]["derived_sha256"]))
        write_csv(staging / "listening_sheet.csv", sheet, LISTENING_COLUMNS)
        (staging / "README.txt").write_text(
            "Each pair is the same Maithili recording processed two ways. Listen to both, then fill one row.\n"
            "same_words: yes/no/unsure | changed_or_missing_words: write them | consonant_damage: yes/no/unsure\n"
            "artifacts_in: none/1/2/both | clearer: 1/2/same | speaker_changed: yes/no/unsure\n"
            "reviewer_name, native_maithili: yes/no. Do not compare notes with other reviewers.\n", encoding="utf-8")
        mapping_path = paths["run"] / "listening_mapping_private.csv"
        write_csv(mapping_path, mapping, MAPPING_COLUMNS)
        # Publish a complete pack together; interrupted staging folders are never reviewed.
        os.rename(staging, target)
        return dict(pairs=len(pairs), missing_pairs=missing, pack=target.relative_to(paths["repo"]).as_posix(),
                    private_mapping=mapping_path.relative_to(paths["repo"]).as_posix(),
                    note="Reference side is the resample-only control, so only enhancement differs. Keep the mapping private.")


TABLE_DEFINITIONS = dict(
    only_conformer="IndicConformer on the original clip audio (its own 16 kHz input conversion only): "
                   "no DeepFilterNet, no KenLM.",
    full_pipeline="Original clip -> 48 kHz -> DeepFilterNet3 -> original rate -> IndicConformer -> KenLM "
                  "perplexity and keep flag (held-out-quantile cut, not native-calibrated). A clip whose "
                  "DeepFilterNet audio failed keeps its row with status no_dfn_audio.")


def table_columns(decoders):
    only = ["source_id", "audio_sha256"] + [f"{d}_{k}" for d in decoders for k in ("status", "text")]
    full = ["source_id", "audio_sha256", "dfn_status", "dfn_audio_sha256"] + [
        f"{d}_{k}" for d in decoders for k in ("status", "text", "lm_status", "perplexity", "kenlm_keep")]
    return only, full


def _sheet_bytes(rows, columns):
    """UTF-8 with a byte-order mark, so spreadsheet programs show Devanagari correctly."""
    import io
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return ("﻿" + buffer.getvalue()).encode("utf-8")


def export_tables(repo, config, *, split="calibration"):
    """Two per-clip CSVs for one half: only_conformer and full_pipeline (see TABLE_DEFINITIONS).

    Every clip gets exactly one row and failures stay visible. Transcripts must belong to the clip's
    original audio or its DeepFilterNet file, and KenLM rows to those transcripts. An identical
    re-export is reused; a different one is refused, so earlier tables are never overwritten.
    """
    paths = locations(repo, config)
    decoders = config["asr"]["decoders"]
    target = paths["run"] / "tables"
    with single_writer(paths["run"]):
        items = split_items(paths, split)
        by_id = {i["source_id"]: i for i in items}
        sources = {"asr/transcripts.csv": paths["run"] / "asr/transcripts.csv",
                   "lm/scores.csv": paths["run"] / "lm/scores.csv",
                   "dfn/derived_manifest.csv": paths["output"] / "dfn/derived_manifest.csv"}
        missing = [name for name, path in sources.items() if not path.is_file()]
        if missing:
            raise ValueError(f"Run the earlier stages first; missing {', '.join(missing)}")
        derived = {}
        for row in read_csv(sources["dfn/derived_manifest.csv"]):
            if row["source_id"] not in by_id:
                raise ValueError(f"DeepFilterNet audio outside this clip list: {row['source_id']}")
            _check_derived(paths, row, by_id[row["source_id"]])
            derived[row["source_id"]] = row
        transcripts, scores = {}, {}
        for row in read_csv(sources["asr/transcripts.csv"]):
            item = by_id.get(row["source_id"])
            if item is None or row["parent_audio_sha256"] != item["audio_sha256"]:
                raise ValueError(f"Transcript does not belong to this clip list: {row['source_id']}")
            transcripts[(row["arm"], row["source_id"], row["decoder"])] = row
        for row in read_csv(sources["lm/scores.csv"]):
            scores[(row["arm"], row["source_id"], row["decoder"])] = row
        only_rows, full_rows = [], []
        for item in items:
            source = item["source_id"]
            dfn = derived.get(source)
            if dfn is None:
                raise ValueError(f"DeepFilterNet has no row for {source}; run derive --arm dfn first")
            only = dict(source_id=source, audio_sha256=item["audio_sha256"])
            full = dict(source_id=source, audio_sha256=item["audio_sha256"], dfn_status=dfn["status"],
                        dfn_audio_sha256=dfn["derived_sha256"])
            for decoder in decoders:
                asr = transcripts.get(("original", source, decoder))
                if asr is None or asr["input_sha256"] != item["audio_sha256"]:
                    raise ValueError(f"No original-audio {decoder} transcript for {source}; run asr first")
                only.update({f"{decoder}_status": asr["status"], f"{decoder}_text": asr["text"]})
                if dfn["status"] != "complete":
                    full.update({f"{decoder}_status": "no_dfn_audio", f"{decoder}_text": "", f"{decoder}_lm_status": "",
                                 f"{decoder}_perplexity": "", f"{decoder}_kenlm_keep": "false"})
                    continue
                asr = transcripts.get(("dfn", source, decoder))
                if asr is None or asr["input_sha256"] != dfn["derived_sha256"]:
                    raise ValueError(f"No DeepFilterNet {decoder} transcript for {source}; run asr first")
                lm = scores.get(("dfn", source, decoder))
                expected = normalize_text(asr["text"]) if asr["status"] == "complete" else ""
                if lm is None or lm["input_sha256"] != asr["input_sha256"] or lm["normalized_text"] != expected:
                    raise ValueError(f"KenLM scores are missing or older than the {decoder} transcript of {source}; run lm")
                full.update({f"{decoder}_status": asr["status"], f"{decoder}_text": asr["text"],
                             f"{decoder}_lm_status": lm["lm_status"], f"{decoder}_perplexity": lm["perplexity"],
                             f"{decoder}_kenlm_keep": lm["kenlm_keep"]})
            only_rows.append(only)
            full_rows.append(full)
        only_columns, full_columns = table_columns(decoders)
        blobs = {"only_conformer.csv": _sheet_bytes(only_rows, only_columns),
                 "full_pipeline.csv": _sheet_bytes(full_rows, full_columns)}
        receipt = dict(split=split, rows=len(items), decoders=decoders, definitions=TABLE_DEFINITIONS,
                       tables={name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()},
                       sources={name: sha256_file(path) for name, path in sources.items()},
                       dfn_status_counts=dict(Counter(r["dfn_status"] for r in full_rows)))
        blobs["tables.json"] = (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        conflicts = [name for name, blob in blobs.items()
                     if (target / name).exists() and sha256_file(target / name) != hashlib.sha256(blob).hexdigest()]
        if conflicts:
            raise ValueError(f"{target.relative_to(paths['repo']).as_posix()} already holds a different export "
                             f"({', '.join(conflicts)}); its sources changed. Preserve it and use a new run version")
        for name, blob in blobs.items():
            preserve_bytes(target / name, blob)
        return dict(receipt, folder=target.relative_to(paths["repo"]).as_posix())
