"""P1-04 pilot runner: the v1.4 Part 1 recipe on a fixed list of pool clips.

First target: the clips of the frozen 10,031-pair baseline manifest (they already have Vaani transcripts),
to measure stage throughput and outcomes before the full pool. Stages run one at a time, each in its own
environment, and each is resumable (append-only journal; a torn last line is ignored):

  items      any env      baseline manifest + verified source inventory -> items.csv; dev-reserved audio refused
  vad-fetch  p1-vad       download the pinned pyannote segmentation model (HF_TOKEN set for this shell only)
  dfn        p1-denoise   original -> 48 kHz -> DeepFilterNet3 -> original rate; a failure never falls back
  vad        p1-vad       pyannote VAD on the DFN audio: gate + trim, one segment per clip (source_id#seg_0)
  asr        p1-asr       IndicConformer RNNT on the segment; no CTC fallback
  lm         p1-asr       the verified calibration KenLM: perplexity and keep flag
  export     any env      deterministic parsing, candidates.csv and a timing/coverage summary

Outputs are candidates, not the training manifest: language-aware selection (Hindi/unknown-language
rejection) is not implemented yet. Stages return counts only, never transcript text.

Compute (spec 5.4): every stage process writes one record under compute/, started before models load and
rewritten at each heartbeat, so failed and killed jobs keep their GPU time. The dfn/vad/asr recipes are
locked to the code, the models, the settings and the exact installed-package set (environment lock).
"""
from collections import Counter, defaultdict
import contextlib
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
import unicodedata

from rime.common.artifacts import (active_path, atomic_stream, json_hash, sha256_file, single_writer, write_csv,
                                   write_json)
from rime.part1_data import denoise


SCHEMA = "rime-p1-batch-v1"
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
VAD_FILES = ("pytorch_model.bin", "config.yaml")
ITEM_COLUMNS = ["source_id", "audio_sha256", "audio_path", "duration_seconds", "inventory_rows_with_hash",
                "manifest_rows_with_hash"]
EXCLUDED_COLUMNS = ["audio_sha256", "reason", "source_ids", "manifest_rows_with_hash"]
DFN_COLUMNS = denoise.DERIVED_COLUMNS + ["row_end"]
VAD_COLUMNS = ["source_id", "segment_id", "parent_audio_sha256", "input_path", "input_sha256", "status",
               "failure_reason", "sample_rate", "input_samples", "start_ms", "end_ms", "speech_seconds",
               "speech_regions", "segment_path", "segment_sha256", "segment_samples", "seconds", "row_end"]
ASR_COLUMNS = ["segment_id", "source_id", "decoder", "input_path", "input_sha256", "status", "text",
               "failure_reason", "seconds", "row_end"]
LM_COLUMNS = ["segment_id", "source_id", "input_sha256", "normalized_text", "words", "oov_words", "perplexity",
              "lm_status", "kenlm_keep", "kenlm_text_role"]
CANDIDATE_COLUMNS = ["source_id", "segment_id", "audio_sha256", "dfn_status", "dfn_audio_sha256", "vad_status",
                     "start_ms", "end_ms", "speech_seconds", "segment_path", "segment_sha256", "asr_status", "asr_text",
                     "lm_status", "perplexity", "kenlm_keep", "kenlm_text_role", "parsed_text",
                     "vaani_char_distance", "candidate", "reason"]
TIMED_STAGES = ("dfn", "vad", "asr")
GPU_STAGES = dict(dfn=1, vad=1, asr=1)
PARENTS = dict(items="", dfn="items", vad="dfn", asr="vad", lm="asr", export="lm")
PRECISION = dict(dfn="float32", vad="float32", asr="onnx_model_default")
ARTIFACTS = dict(items="items.csv", dfn="dfn.csv", vad="vad.csv", asr="asr.csv", lm="lm.csv", export="candidates.csv")
HEARTBEAT_SECONDS = 60
LEDGER_COLUMNS = ["run_id", "part", "purpose", "gpu_type", "gpu_count", "start", "end", "elapsed_hours", "gpu_hours",
                  "status", "parent_run", "data_hash", "model_hash", "precision", "trainable_params", "peak_vram",
                  "quality_artifact", "stage", "cpu_hours", "heartbeat_utc", "host", "pid", "environment_sha256",
                  "code_sha256", "error"]
NOTE = ("Candidates only: language-aware selection (Hindi/unknown-language rejection) is not implemented yet, "
        "so this is not a training manifest.")

# Deterministic parsing (spec v1.4): text cleanup only.
ANNOTATIONS = re.compile(r"\[[^\]]*\]|<[^>]*>|\([^)]*\)|\{[^}]*\}")
INVISIBLE = {ord(ch): None for ch in "​⁠﻿­"}  # ZWJ/ZWNJ stay: they shape Devanagari
PUNCTUATION = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-",
                             "—": "-", "…": "..."})
DEVANAGARI_DIGITS = "०१२३४५६७८९"
DIGITS = dict(ascii=str.maketrans(DEVANAGARI_DIGITS, "0123456789"),
              devanagari=str.maketrans("0123456789", DEVANAGARI_DIGITS), keep={})
SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([,.!?;:।॥])")


def load_config(path, repo):
    """(batch config, denoising config): models, pins, ledger and KenLM come from the denoising config."""
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    keys = {"schema_version", "denoising_config", "selection", "run_dir", "output_dir", "dfn", "vad", "asr",
            "parsing", "checkpoint_every"}
    if not isinstance(config, dict) or set(config) != keys or config["schema_version"] != SCHEMA:
        raise ValueError("Configuration keys do not match the batch-run contract")
    selection, dfn, vad, asr, parsing = (config[key] for key in ("selection", "dfn", "vad", "asr", "parsing"))
    vad_keys = {"package", "model_repo", "revision", "model_dir", "device", "min_duration_on", "min_duration_off",
                "pad_seconds"}
    if (not all(isinstance(part, dict) for part in (selection, dfn, vad, asr, parsing))
            or set(selection) != {"kind", "manifest_sha256"} or selection["kind"] != "baseline_manifest"
            or not HEX64.fullmatch(str(selection["manifest_sha256"]))
            or set(dfn) != {"enabled", "decision"} or type(dfn["enabled"]) is not bool
            or not str(dfn["decision"]).strip()
            or set(vad) != vad_keys or not HEX40.fullmatch(str(vad["revision"])) or vad["device"] != "cuda"
            or any(type(vad[key]) not in (int, float) or vad[key] < 0
                   for key in ("min_duration_on", "min_duration_off", "pad_seconds"))
            or asr != {"decoder": "rnnt"} or set(parsing) != {"digits"} or parsing["digits"] not in DIGITS
            or type(config["checkpoint_every"]) is not int or config["checkpoint_every"] < 1):
        raise ValueError("Invalid selection, DFN, VAD, ASR (RNNT only), parsing or checkpoint settings")
    denoising = denoise.load_config(active_path(repo, config["denoising_config"], "configs"))
    return config, denoising


def locations(repo, config, denoising):
    repo = Path(repo).resolve()
    base = denoise.locations(repo, denoising)
    paths = dict(repo=repo, manifests=base["manifests"], calibration_run=base["run"],
                 run=active_path(repo, config["run_dir"], "runs/part1_data"),
                 output=active_path(repo, config["output_dir"], "data/processed"))
    for mine in (paths["run"], paths["output"]):
        for theirs in (base["run"], base["output"], base["dev"], base["listening"]):
            if mine.is_relative_to(theirs) or theirs.is_relative_to(mine):
                raise ValueError("The batch run must not share calibration, development or listening folders")
    return paths


def code_identity():
    root = Path(__file__).resolve().parents[3]
    names = ("src/rime/common/artifacts.py", "src/rime/part1_data/denoise.py", "src/rime/part1_data/batch.py",
             "scripts/data/part1_batch.py")
    return {name: sha256_file(root / name) for name in names if (root / name).is_file()}


def asr_config(config, denoising):
    """The pinned denoising ASR settings with the decoder restricted to this run's single decoder."""
    return dict(denoising, asr=dict(denoising["asr"], decoders=[config["asr"]["decoder"]]))


def installed_packages():
    found = {}
    for dist in importlib.metadata.distributions():
        name = (dist.metadata["Name"] or "").strip()
        if name:
            found[re.sub(r"[-_.]+", "-", name).lower()] = dist.version
    return sorted(found.items())


def environment_fingerprint():
    """Python version plus a hash of every installed distribution: any pip change alters the lock."""
    packages = installed_packages()
    return dict(python=sys.version.split()[0], packages_sha256=json_hash(packages), package_count=len(packages))


def _nvidia_smi(arguments, run=subprocess.run):
    try:
        return run(["nvidia-smi", *arguments], capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def gpu_inventory(query=_nvidia_smi):
    """Visible NVIDIA GPUs (index, name, driver, total MiB) in CUDA order; [] without nvidia-smi."""
    gpus = []
    for line in query(["--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader,nounits"]).splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 4:
            gpus.append(dict(index=parts[0], name=parts[1], driver=parts[2], memory_total_mib=parts[3]))
    visible = [value.strip() for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if value.strip()]
    if visible and all(value.isdigit() for value in visible):
        order = {index: rank for rank, index in enumerate(visible)}
        gpus = sorted((gpu for gpu in gpus if gpu["index"] in order), key=lambda gpu: order[gpu["index"]])
    return gpus


def process_vram_mib(pid, query=_nvidia_smi):
    """GPU memory (MiB) that nvidia-smi reports for one process; 0 when unknown."""
    used = 0
    for line in query(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2 and parts[0] == str(pid) and parts[1].isdigit():
            used += int(parts[1])
    return used


class ComputeRecord:
    """One compute-ledger record per stage process (spec 5.4), rewritten at every heartbeat.

    The clock starts before any model loads. A failed job is recorded as failed; a killed job leaves its
    last heartbeat, so at most one heartbeat interval of its time goes unrecorded. GPU hours are the
    process wall time multiplied by the GPUs the stage uses (one for dfn/vad/asr, none otherwise).
    """

    def __init__(self, folder, stage, gpu_count, *, heartbeat_seconds=HEARTBEAT_SECONDS, gpus=gpu_inventory,
                 vram=process_vram_mib):
        self.folder, self.stage, self.gpu_count, self.heartbeat = Path(folder), stage, gpu_count, heartbeat_seconds
        self._gpus, self._vram = gpus, vram
        self._lock, self._stop, self.peak_vram_mib = threading.Lock(), threading.Event(), 0

    def __enter__(self):
        self.start, self._clock, self.pid, self.host = denoise.now(), time.monotonic(), os.getpid(), platform.node()
        self.path = self.folder / f"{self.stage}_{re.sub(r'[^0-9]', '', self.start)[:14]}_{self.pid}.json"
        found = self._gpus() if self.gpu_count else []
        self.gpu = found[0] if found else {}
        self.environment = environment_fingerprint()
        packages = self.folder / "environments" / f"{self.environment['packages_sha256']}.txt"
        if not packages.exists():
            with atomic_stream(packages) as stream:
                stream.write("".join(f"{name}=={version}\n" for name, version in installed_packages()))
        self.code_sha256 = json_hash(code_identity())
        self._write("running")
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()
        return self

    def _beat(self):
        while not self._stop.wait(self.heartbeat):
            self._write("running")

    def _write(self, status, error=""):
        with self._lock:
            if self.gpu_count:
                self.peak_vram_mib = max(self.peak_vram_mib, self._vram(self.pid))
            elapsed, now = time.monotonic() - self._clock, denoise.now()
            write_json(self.path, dict(
                stage=self.stage, status=status, error=error, start=self.start, end="" if status == "running" else now,
                heartbeat_utc=now, heartbeat_seconds=self.heartbeat, elapsed_seconds=round(elapsed, 1),
                elapsed_hours=round(elapsed / 3600, 5), gpu_count=self.gpu_count,
                gpu_hours=round(elapsed / 3600 * self.gpu_count, 5),
                cpu_hours=0.0 if self.gpu_count else round(elapsed / 3600, 5),
                gpu_type=self.gpu.get("name", "unknown" if self.gpu_count else "none"),
                gpu_driver=self.gpu.get("driver", ""), gpu_memory_total_mib=self.gpu.get("memory_total_mib", ""),
                peak_vram_mib_sampled=self.peak_vram_mib, host=self.host, pid=self.pid,
                python=self.environment["python"], environment_sha256=self.environment["packages_sha256"],
                package_count=self.environment["package_count"], code_sha256=self.code_sha256))

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        self._thread.join()
        self._write("complete" if exc_type is None else "failed",
                    "" if exc_type is None else f"{exc_type.__name__}: {exc}"[:300])
        return False


def compute_record(repo, config, denoising, stage, **kwargs):
    """The compute record for one CLI stage process; the model download (vad-fetch) is not compute."""
    if stage == "vad-fetch":
        return contextlib.nullcontext()
    folder = locations(repo, config, denoising)["run"] / "compute"
    return ComputeRecord(folder, stage, GPU_STAGES.get(stage, 0), **kwargs)


def parse_text(text, digits="ascii"):
    """Annotations and brackets removed, NFC, invisible characters dropped, punctuation and digits canonical."""
    text = unicodedata.normalize("NFC", text)
    text = ANNOTATIONS.sub(" ", text).translate(INVISIBLE).translate(PUNCTUATION).translate(DIGITS[digits])
    return unicodedata.normalize("NFC", SPACE_BEFORE_PUNCTUATION.sub(r"\1", " ".join(text.split())))


class Journal:
    """Append-only per-row progress file: the last complete row per key wins; a torn last line is ignored."""

    def __init__(self, path, columns, key, sync_every):
        self.path, self.columns, self.key, self.sync_every = Path(path), columns, key, sync_every
        self.stream = self.writer = None
        self.unsynced = 0

    def load(self):
        rows = {}
        if not self.path.exists() or self.path.stat().st_size == 0:
            return rows
        with self.path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != self.columns:
                raise ValueError(f"{self.path.name} has other columns; use new run/output versions")
            for row in reader:
                if None not in row and None not in row.values() and row["row_end"] == "1":
                    rows[row[self.key]] = row
        return rows

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fresh = not self.path.exists() or self.path.stat().st_size == 0
        if not fresh:
            with self.path.open("rb") as stream:
                stream.seek(-1, os.SEEK_END)
                torn = stream.read(1) != b"\n"
        self.stream = self.path.open("a", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.stream, fieldnames=self.columns, lineterminator="\n", extrasaction="raise")
        if fresh:
            self.writer.writeheader()
        elif torn:
            self.stream.write("\n")  # isolate a line torn by a crash, so it is never merged with a new row
        return self

    def write(self, row):
        self.writer.writerow(dict(row, row_end="1"))
        self.stream.flush()
        self.unsynced += 1
        if self.unsynced >= self.sync_every:
            os.fsync(self.stream.fileno())
            self.unsynced = 0

    def __exit__(self, *exc):
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        return False


def _run_jobs(paths, stage, jobs, columns, key, done, work, sync_every, limit, stats=dict):
    """Process every job not yet done (at most `limit` this run), journal each row, then publish <stage>.csv."""
    if limit is not None and limit < 1:
        raise ValueError("--limit must be a positive number of clips")
    journal = Journal(paths["run"] / f"{stage}.journal.csv", columns, key, sync_every)
    state = journal.load()
    started, clock, processed, skipped, pending = denoise.now(), time.monotonic(), 0, 0, 0
    with journal:
        for job in jobs:
            old = state.get(job[key])
            if old is not None and done(old, job):
                skipped += 1
            elif limit is not None and processed >= limit:
                pending += 1
            else:
                row = work(job)
                journal.write(row)
                state[job[key]] = dict(row, row_end="1")
                processed += 1
    rows = [state[job[key]] for job in jobs if job[key] in state]
    write_csv(paths["run"] / f"{stage}.csv", rows, columns)
    counts = dict(Counter(row["status"] for row in rows))
    denoise._attempt(paths["run"] / f"{stage}.attempts.json", dict(
        started_utc=started, ended_utc=denoise.now(), processed=processed, seconds=round(time.monotonic() - clock, 3),
        status_counts=counts, **stats()))
    return dict(stage=stage, jobs=len(jobs), processed_this_run=processed, already_done=skipped,
                pending_after_limit=pending, status_counts=counts)


def _inventory(paths):
    inventory = paths["manifests"] / "source_inventory.csv"
    summary = json.loads((paths["manifests"] / "source_summary.json").read_text(encoding="utf-8"))
    digest = sha256_file(inventory)
    if summary["inventory_sha256"] != digest:
        raise ValueError("Source inventory differs from its summary hash")
    return denoise.read_csv(inventory), digest


def build_items(repo, config, denoising, baseline_manifest):
    """One item per unique baseline-manifest audio hash; dev-reserved, missing or invalid audio is excluded."""
    paths = locations(repo, config, denoising)
    with single_writer(paths["run"]):
        manifest = Path(baseline_manifest)
        digest = sha256_file(manifest)
        if digest != config["selection"]["manifest_sha256"]:
            raise ValueError("Baseline manifest hash differs from the configured frozen manifest")
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if "audio_sha256" not in (reader.fieldnames or []):
                raise ValueError("Baseline manifest has no audio_sha256 column")
            manifest_rows = Counter(row["audio_sha256"] for row in reader)
        rows, inventory_sha256 = _inventory(paths)
        reserved = denoise.reserved_hashes(paths, denoising, [])
        by_hash = defaultdict(list)
        for row in rows:
            by_hash[row["audio_sha256"]].append(row)
        items, excluded = [], []
        for audio in sorted(manifest_rows):
            found = by_hash.get(audio, [])
            usable = sorted((r for r in found if r["extraction_status"] == "complete"
                             and r["audio_status"] == "validated_pcm_wav"), key=lambda r: r["source_id"])
            reason = ("reserved_development_audio" if audio in reserved else "not_in_source_inventory" if not found
                      else "no_validated_extracted_audio" if not usable else "")
            if reason:
                excluded.append(dict(audio_sha256=audio, reason=reason,
                                     source_ids=";".join(sorted(r["source_id"] for r in found)),
                                     manifest_rows_with_hash=manifest_rows[audio]))
                continue
            chosen = usable[0]
            active_path(paths["repo"], chosen["audio_path"], "data/raw")
            items.append(dict(source_id=chosen["source_id"], audio_sha256=audio, audio_path=chosen["audio_path"],
                              duration_seconds=chosen["duration_seconds"], inventory_rows_with_hash=len(found),
                              manifest_rows_with_hash=manifest_rows[audio]))
        items.sort(key=lambda item: item["source_id"])
        recipe = denoise._bind(paths["run"] / "items.json", dict(
            stage="items", manifest_sha256=digest, inventory_sha256=inventory_sha256,
            ledger_sha256=json_hash(sorted(reserved)), code=code_identity()))
        write_csv(paths["run"] / "items.csv", items, ITEM_COLUMNS)
        write_csv(paths["run"] / "excluded.csv", excluded, EXCLUDED_COLUMNS)
        counts = dict(Counter(row["reason"] for row in excluded))
        write_json(paths["run"] / "items.record.json", dict(
            items_sha256=sha256_file(paths["run"] / "items.csv"), items=len(items), excluded=counts,
            recipe_sha256=recipe))
        return dict(items=len(items), excluded=counts, manifest_rows=sum(manifest_rows.values()),
                    manifest_unique_audio=len(manifest_rows),
                    extra_inventory_rows_sharing_audio=sum(i["inventory_rows_with_hash"] - 1 for i in items),
                    recipe_sha256=recipe)


def _items(paths):
    record_path, table = paths["run"] / "items.record.json", paths["run"] / "items.csv"
    if not record_path.exists() or not table.exists():
        raise ValueError("No item list yet; run the items stage first")
    digest = sha256_file(table)
    if digest != json.loads(record_path.read_text(encoding="utf-8"))["items_sha256"]:
        raise ValueError("items.csv changed after the items stage; preserve it and investigate")
    items = [dict(row, path=active_path(paths["repo"], row["audio_path"], "data/raw"))
             for row in denoise.read_csv(table)]
    return items, digest


def dfn_stage(repo, config, denoising, transform, *, limit=None):
    """DeepFilterNet3 on every item's original audio (rate round trip inside the transform)."""
    if not config["dfn"]["enabled"]:
        raise ValueError("DeepFilterNet is disabled in this config; the vad stage reads the original audio")
    run, identity, stats = transform
    paths = locations(repo, config, denoising)
    with single_writer(paths["run"]):
        items, items_sha256 = _items(paths)
        recipe = denoise._bind(paths["run"] / "dfn.json", dict(
            stage="dfn", items_sha256=items_sha256, code=code_identity(), transform=identity,
            decision=config["dfn"]["decision"], environment=environment_fingerprint()))

        def done(old, item):
            return (old["status"] == "complete" and old["parent_audio_sha256"] == item["audio_sha256"]
                    and (paths["repo"] / old["derived_path"]).is_file())

        def work(item):
            if sha256_file(item["path"]) != item["audio_sha256"]:
                raise ValueError(f"Source audio changed: {item['source_id']}; preserve it and investigate")
            return denoise._derive_one(paths, "dfn", item, run)

        result = _run_jobs(paths, "dfn", items, DFN_COLUMNS, "source_id", done, work,
                           config["checkpoint_every"], limit, stats)
        return dict(result, recipe_sha256=recipe)


def _vad_jobs(paths, config, items):
    if not config["dfn"]["enabled"]:
        return [dict(source_id=i["source_id"], parent_audio_sha256=i["audio_sha256"], input_path=i["audio_path"],
                     input_sha256=i["audio_sha256"], path=i["path"]) for i in items]
    table = paths["run"] / "dfn.csv"
    rows = {row["source_id"]: row for row in denoise.read_csv(table)} if table.exists() else {}
    jobs = []
    for item in items:
        row = rows.get(item["source_id"])
        if row is None or row["status"] != "complete":
            continue
        if row["parent_audio_sha256"] != item["audio_sha256"]:
            raise ValueError(f"DFN row has a different parent: {item['source_id']}; preserve it and investigate")
        path = active_path(paths["repo"], row["derived_path"], "data/processed")
        if not path.is_relative_to(paths["output"]):
            raise ValueError(f"DFN audio outside this batch output: {item['source_id']}")
        jobs.append(dict(source_id=item["source_id"], parent_audio_sha256=item["audio_sha256"],
                         input_path=row["derived_path"], input_sha256=row["derived_sha256"], path=path))
    return jobs


def _vad_one(paths, job, detect, pad):
    """Gate + trim: no speech -> vad_empty; else keep first speech start to last speech end, padded."""
    source = job["source_id"]
    row = dict.fromkeys(VAD_COLUMNS, "")
    row.update(source_id=source, segment_id=f"{source}#seg_0", parent_audio_sha256=job["parent_audio_sha256"],
               input_path=job["input_path"], input_sha256=job["input_sha256"], status="failed")
    if sha256_file(job["path"]) != job["input_sha256"]:
        raise ValueError(f"VAD input changed: {source}; preserve it and investigate")
    clock = time.perf_counter()
    try:
        samples, rate, _ = denoise.read_mono(job["path"])
        row.update(sample_rate=rate, input_samples=len(samples))
        regions = sorted((float(a), float(b)) for a, b in detect(samples, rate) if float(b) > float(a))
        if not regions:
            row.update(status="vad_empty", failure_reason="no_speech_detected", speech_regions=0,
                       speech_seconds="0.000")
        else:
            start = max(0, math.floor((regions[0][0] - pad) * rate))
            end = min(len(samples), math.ceil((regions[-1][1] + pad) * rate))
            if end <= start:
                raise ValueError("empty_trim_span")
            target = paths["output"] / "segments" / f"{source}__seg_0.wav"
            digest, _ = denoise.write_pcm16(target, samples[start:end], rate)
            row.update(status="complete", start_ms=round(1000 * start / rate), end_ms=round(1000 * end / rate),
                       speech_seconds=f"{sum(b - a for a, b in regions):.3f}", speech_regions=len(regions),
                       segment_path=target.relative_to(paths["repo"]).as_posix(), segment_sha256=digest,
                       segment_samples=end - start)
    except Exception as exc:  # recorded per clip and counted; never replaced by the untrimmed audio
        row.update(status="failed", failure_reason=f"{type(exc).__name__}: {exc}"[:300])
    row["seconds"] = f"{time.perf_counter() - clock:.3f}"
    return {key: str(value) for key, value in row.items()}


def vad_stage(repo, config, denoising, detector, *, limit=None):
    detect, identity, stats = detector
    paths = locations(repo, config, denoising)
    with single_writer(paths["run"]):
        items, items_sha256 = _items(paths)
        recipe = denoise._bind(paths["run"] / "vad.json", dict(
            stage="vad", items_sha256=items_sha256, code=code_identity(), detector=identity,
            pad_seconds=config["vad"]["pad_seconds"], input="dfn" if config["dfn"]["enabled"] else "original",
            environment=environment_fingerprint()))
        jobs = _vad_jobs(paths, config, items)

        def done(old, job):
            return (old["input_sha256"] == job["input_sha256"] and old["status"] in ("complete", "vad_empty")
                    and (old["status"] == "vad_empty" or (paths["repo"] / old["segment_path"]).is_file()))

        result = _run_jobs(paths, "vad", jobs, VAD_COLUMNS, "source_id", done,
                           lambda job: _vad_one(paths, job, detect, config["vad"]["pad_seconds"]),
                           config["checkpoint_every"], limit, stats)
        return dict(result, items_without_vad_input=len(items) - len(jobs), recipe_sha256=recipe)


def _verify_vad_model(model_dir, settings):
    receipt = model_dir.parent / f"{model_dir.name}.fetch.json"
    if not receipt.exists():
        raise ValueError(f"No fetch record for {settings['model_repo']}; run the vad-fetch stage first")
    record = json.loads(receipt.read_text(encoding="utf-8"))
    files = {name: sha256_file(model_dir / name) for name in VAD_FILES}
    if (record["model_repo"], record["revision"]) != (settings["model_repo"], settings["revision"]):
        raise ValueError("The fetched VAD model is not the configured repository/revision")
    if record["files"] != files:
        raise ValueError("VAD model files changed after their fetch record; preserve them and investigate")
    return files


def fetch_vad_model(repo, config, *, download=None):
    """Download the pinned pyannote segmentation revision; the token is read from HF_TOKEN, never stored."""
    settings = config["vad"]
    model_dir = active_path(repo, settings["model_dir"], ".cache/models")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN is not set: accept the model's conditions on Hugging Face, then set the token "
                         "for this shell only (read -rsp) and unset it afterwards")
    if download is None:
        from huggingface_hub import snapshot_download as download
    download(repo_id=settings["model_repo"], revision=settings["revision"], local_dir=str(model_dir), token=token,
             allow_patterns=list(VAD_FILES) + ["LICENSE", "README.md"])
    files = {name: sha256_file(model_dir / name) for name in VAD_FILES}
    receipt = model_dir.parent / f"{model_dir.name}.fetch.json"
    if receipt.exists():
        old = json.loads(receipt.read_text(encoding="utf-8"))
        if old["revision"] != settings["revision"] or old["files"] != files:
            raise ValueError("Pinned VAD model files differ from the earlier fetch; preserve both and investigate")
    else:
        write_json(receipt, dict(model_repo=settings["model_repo"], revision=settings["revision"], files=files,
                                 fetched_utc=denoise.now()))
    return dict(model_repo=settings["model_repo"], revision=settings["revision"], files=files)


def pyannote_detector(repo, config):
    """pyannote VAD (segmentation model, powerset) from the verified local snapshot; CUDA only."""
    settings = config["vad"]
    import torch
    from pyannote.audio import Model
    from pyannote.audio.pipelines import VoiceActivityDetection
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; the VAD stage does not fall back to CPU")
    model_dir = active_path(repo, settings["model_dir"], ".cache/models")
    files = _verify_vad_model(model_dir, settings)
    model = Model.from_pretrained(str(model_dir / "pytorch_model.bin"))
    if model is None:
        raise RuntimeError("pyannote could not load the local segmentation checkpoint")
    pipeline = VoiceActivityDetection(segmentation=model)
    pipeline.instantiate(dict(min_duration_on=settings["min_duration_on"],
                              min_duration_off=settings["min_duration_off"]))
    device = torch.device(settings["device"])
    pipeline.to(device)

    def detect(samples, rate):
        annotation = pipeline({"waveform": torch.from_numpy(samples)[None], "sample_rate": rate})
        return [(segment.start, segment.end) for segment in annotation.get_timeline().support()]

    def stats():
        return dict(device=str(device), peak_gpu_bytes=torch.cuda.max_memory_allocated())

    return detect, dict(settings, model_files=files,
                        runtime=denoise.runtime("pyannote.audio", "torch", "torchaudio", "lightning")), stats


def asr_stage(repo, config, denoising, recognizer, *, limit=None):
    """IndicConformer with the single configured decoder (RNNT) on every complete VAD segment."""
    recognize, identity, stats = recognizer
    decoder = config["asr"]["decoder"]
    paths = locations(repo, config, denoising)
    with single_writer(paths["run"]):
        items, items_sha256 = _items(paths)
        recipe = denoise._bind(paths["run"] / "asr.json", dict(
            stage="asr", items_sha256=items_sha256, code=code_identity(), recognizer=identity, decoder=decoder,
            environment=environment_fingerprint()))
        known = {item["source_id"] for item in items}
        table = paths["run"] / "vad.csv"
        jobs = []
        for row in denoise.read_csv(table) if table.exists() else []:
            if row["source_id"] not in known:
                raise ValueError(f"VAD segment outside this item list: {row['source_id']}")
            if row["status"] == "complete":
                jobs.append(dict(segment_id=row["segment_id"], source_id=row["source_id"],
                                 input_path=row["segment_path"], input_sha256=row["segment_sha256"],
                                 path=active_path(paths["repo"], row["segment_path"], "data/processed")))

        def done(old, job):
            return old["status"] == "complete" and old["input_sha256"] == job["input_sha256"]

        def work(job):
            if sha256_file(job["path"]) != job["input_sha256"]:
                raise ValueError(f"Segment audio changed: {job['segment_id']}; preserve it and investigate")
            row = {key: job[key] for key in ("segment_id", "source_id", "input_path", "input_sha256")}
            row.update(decoder=decoder, status="failed", text="", failure_reason="")
            clock = time.perf_counter()
            try:
                samples, rate, _ = denoise.read_mono(job["path"])
                row.update(text=recognize(samples, rate, decoder), status="complete")
            except Exception as exc:  # recorded per segment; an empty hypothesis is not re-decoded with CTC
                row["failure_reason"] = f"{type(exc).__name__}: {exc}"[:300]
            row["seconds"] = f"{time.perf_counter() - clock:.3f}"
            return row

        result = _run_jobs(paths, "asr", jobs, ASR_COLUMNS, "segment_id", done, work,
                           config["checkpoint_every"], limit, stats)
        return dict(result, recipe_sha256=recipe)


def _calibration_kenlm(paths, denoising, load):
    """The calibration KenLM, used only after its binary, settings, ledger, held-out text and cut are verified."""
    source = paths["calibration_run"] / "lm"
    built = json.loads((paths["calibration_run"] / "lm.json").read_text(encoding="utf-8"))["identity"]
    record = json.loads((source / "build.json").read_text(encoding="utf-8"))
    binary = source / f"maithili_{denoising['kenlm']['order']}gram.binary"
    heldout = (source / "heldout.txt").read_text(encoding="utf-8")
    reserved = denoise.reserved_hashes(paths, denoising, [])
    if built["settings"] != denoising["kenlm"]:
        raise ValueError("The calibration KenLM was built with other settings")
    if built["corpus"]["reserved_audio_hashes"] != len(reserved):
        raise ValueError("The calibration KenLM excluded a different ledger; preserve both and investigate")
    if not binary.is_file() or sha256_file(binary) != record["binary_sha256"]:
        raise ValueError("Calibration KenLM binary changed after its build record; preserve it and investigate")
    if hashlib.sha256(heldout.encode("utf-8")).hexdigest() != built["text_sha256"]["heldout"]:
        raise ValueError("Calibration KenLM held-out text changed; preserve it and investigate")
    perplexity = denoise.perplexity_scorer(load(binary))
    threshold = denoise.keep_threshold(perplexity, heldout.splitlines(), denoising["kenlm"]["keep_quantile"])
    if round(threshold, 3) != json.loads((source / "summary.json").read_text(encoding="utf-8"))["perplexity_threshold"]:
        raise ValueError("Recomputed KenLM threshold differs from the calibration summary; investigate")
    return perplexity, threshold, dict(calibration_binary_sha256=record["binary_sha256"],
                                       calibration_heldout_sha256=built["text_sha256"]["heldout"],
                                       keep_quantile=denoising["kenlm"]["keep_quantile"])


def _kenlm_text_roles(paths, denoising, items):
    """Whether each item's own Vaani transcript was KenLM training text, held-out text or neither."""
    rows, _ = _inventory(paths)
    reserved = denoise.reserved_hashes(paths, denoising, [])
    texts = {}
    for row in rows:  # the same order and filters as denoise.lm_corpus
        audio = row["audio_sha256"]
        if (row["audio_status"] != "validated_pcm_wav" or row["transcript_group"] != "nonempty_original"
                or audio in reserved or audio in texts or not denoise.normalize_text(row["original_transcript"])):
            continue
        texts[audio] = True
    fraction, seed = denoising["kenlm"]["heldout_fraction"], denoising["seed"]
    return {item["source_id"]: ("not_lm_text" if item["audio_sha256"] not in texts else
                                "heldout" if int(denoise._rank(seed, "lm-heldout", item["audio_sha256"]), 16) / 16 ** 64
                                < fraction else "train") for item in items}


def lm_stage(repo, config, denoising, *, load=denoise._load_kenlm):
    paths = locations(repo, config, denoising)
    with single_writer(paths["run"]):
        items, items_sha256 = _items(paths)
        table = paths["run"] / "asr.csv"
        if not table.exists():
            raise ValueError("No transcripts yet; run the asr stage first")
        perplexity, threshold, provenance = _calibration_kenlm(paths, denoising, load)
        roles = _kenlm_text_roles(paths, denoising, items)
        transcripts = denoise.read_csv(table)
        if any(row["source_id"] not in roles for row in transcripts):
            raise ValueError("A transcript is outside this item list; preserve it and investigate")
        scored = denoise.score_transcripts([dict(row, arm="batch") for row in transcripts], perplexity, threshold)
        rows = [dict(segment_id=row["segment_id"], source_id=row["source_id"], input_sha256=row["input_sha256"],
                     kenlm_text_role=roles[row["source_id"]],
                     **{key: score[key] for key in ("normalized_text", "words", "oov_words", "perplexity",
                                                    "lm_status", "kenlm_keep")})
                for row, score in zip(transcripts, scored)]
        write_csv(paths["run"] / "lm.csv", rows, LM_COLUMNS)
        counts = dict(Counter(row["lm_status"] for row in rows))
        kept = sum(row["kenlm_keep"] == "true" for row in rows)
        report = dict(rows=len(rows), lm_status_counts=counts, kept=kept, perplexity_threshold=round(threshold, 3),
                      items_sha256=items_sha256, code=code_identity(), **provenance)
        write_json(paths["run"] / "lm.summary.json", report)
        return dict(rows=len(rows), lm_status_counts=counts, kept=kept, perplexity_threshold=round(threshold, 3),
                    calibration_binary_sha256=provenance["calibration_binary_sha256"])


def _outcome(config, dfn, vad, asr, lm, parsed):
    if config["dfn"]["enabled"]:
        if dfn is None:
            return "pending_dfn"
        if dfn["status"] != "complete":
            return "dfn_failed"
        if vad is not None and vad["input_sha256"] != dfn["derived_sha256"]:
            return "stale_vad"
    if vad is None:
        return "pending_vad"
    if vad["status"] != "complete":
        return "vad_empty" if vad["status"] == "vad_empty" else "vad_failed"
    if asr is None:
        return "pending_asr"
    if asr["input_sha256"] != vad["segment_sha256"]:
        return "stale_asr"
    if asr["status"] != "complete":
        return "asr_failed"
    if lm is None or lm["input_sha256"] != asr["input_sha256"]:
        return "pending_lm"
    if lm["lm_status"] != "scored":
        return lm["lm_status"]
    if not parsed:
        return "empty_after_parsing"
    return "candidate" if lm["kenlm_keep"] == "true" else "kenlm_drop"


def _timing(paths, pool):
    report = {}
    for stage in TIMED_STAGES:
        table, attempts = paths["run"] / f"{stage}.csv", paths["run"] / f"{stage}.attempts.json"
        seconds = [float(row["seconds"]) for row in denoise.read_csv(table) if row["seconds"]] if table.exists() else []
        runs = json.loads(attempts.read_text(encoding="utf-8")) if attempts.exists() else []
        processed, wall = sum(run["processed"] for run in runs), sum(run["seconds"] for run in runs)
        per_wall = wall / processed if processed else None
        report[stage] = dict(rows=len(seconds),
                             mean_seconds_per_row=round(statistics.fmean(seconds), 4) if seconds else None,
                             wall_seconds=round(wall, 1),
                             wall_seconds_per_processed_row=round(per_wall, 4) if per_wall else None,
                             projected_pool_hours=round(per_wall * pool / 3600, 2) if per_wall else None)
    return report


def _model_hashes(paths):
    def identity(name):
        path = paths["run"] / f"{name}.json"
        return json.loads(path.read_text(encoding="utf-8"))["identity"] if path.exists() else None
    dfn, vad, asr = identity("dfn"), identity("vad"), identity("asr")
    lm = paths["run"] / "lm.summary.json"
    recognizer = asr["recognizer"] if asr else {}
    return dict(dfn=json_hash(dfn["transform"].get("model_files")) if dfn else "",
                vad=json_hash(vad["detector"].get("model_files")) if vad else "",
                asr=f"{recognizer.get('repo', '')}@{recognizer.get('revision', '')}" if asr else "",
                lm=json.loads(lm.read_text(encoding="utf-8"))["calibration_binary_sha256"] if lm.exists() else "")


def compute_ledger(paths, items_sha256):
    """One spec-5.4 row per stage process, including failed and interrupted ones."""
    models, rows, now = _model_hashes(paths), [], datetime.now(timezone.utc)
    folder = paths["run"] / "compute"
    for path in sorted(folder.glob("*.json")) if folder.exists() else []:
        record = json.loads(path.read_text(encoding="utf-8"))
        status, stage = record["status"], record["stage"]
        if status == "running":
            if record["pid"] == os.getpid() and record["host"] == platform.node():
                status = "running_this_export"
            elif (now - datetime.fromisoformat(record["heartbeat_utc"])).total_seconds() > 3 * record["heartbeat_seconds"]:
                status = "interrupted"
        rows.append(dict(
            run_id=f"{paths['run'].name}/{path.stem}", part="P1", purpose=f"P1-04 batch pilot: {stage}",
            gpu_type=record["gpu_type"], gpu_count=record["gpu_count"], start=record["start"], end=record["end"],
            elapsed_hours=record["elapsed_hours"], gpu_hours=record["gpu_hours"], status=status,
            parent_run=PARENTS.get(stage, ""), data_hash=items_sha256, model_hash=models.get(stage, ""),
            precision=PRECISION.get(stage, ""), trainable_params=0,
            peak_vram=f"{record['peak_vram_mib_sampled']} MiB (sampled)" if record["gpu_count"] else "",
            quality_artifact=ARTIFACTS.get(stage, ""), stage=stage, cpu_hours=record["cpu_hours"],
            heartbeat_utc=record["heartbeat_utc"], host=record["host"], pid=record["pid"],
            environment_sha256=record["environment_sha256"], code_sha256=record["code_sha256"], error=record["error"]))
    return rows


def export_stage(repo, config, denoising):
    """Join every stage, parse the text and write candidates.csv plus a counts/timing summary."""
    paths = locations(repo, config, denoising)
    with single_writer(paths["run"]):
        items, items_sha256 = _items(paths)
        tables = {}
        for stage in ("dfn", "vad", "asr", "lm"):
            table = paths["run"] / f"{stage}.csv"
            tables[stage] = {row["source_id"]: row for row in denoise.read_csv(table)} if table.exists() else {}
        rows, reserved = _inventory(paths)[0], denoise.reserved_hashes(paths, denoising, [])
        vaani = {row["source_id"]: row["original_transcript"] for row in rows}
        pool = len({row["audio_sha256"] for row in rows if row["audio_status"] == "validated_pcm_wav"} - reserved)
        candidates, distances, roles = [], [], defaultdict(Counter)
        for item in items:
            source = item["source_id"]
            dfn, vad, asr, lm = (tables[stage].get(source) for stage in ("dfn", "vad", "asr", "lm"))
            text = asr["text"] if asr is not None and asr["status"] == "complete" else ""
            parsed = parse_text(text, config["parsing"]["digits"])
            reason = _outcome(config, dfn, vad, asr, lm, parsed)
            reference = denoise.normalize_text(vaani.get(source, ""))
            distance = ""
            if text and reference:
                distance = f"{denoise.char_distance(reference, denoise.normalize_text(text)):.4f}"
                distances.append(float(distance))
            if lm is not None and lm["lm_status"] == "scored":
                roles[lm["kenlm_text_role"]]["scored"] += 1
                roles[lm["kenlm_text_role"]]["kept"] += lm["kenlm_keep"] == "true"
            candidates.append(dict(
                source_id=source, segment_id=f"{source}#seg_0", audio_sha256=item["audio_sha256"],
                dfn_status=dfn["status"] if dfn else "", dfn_audio_sha256=dfn["derived_sha256"] if dfn else "",
                vad_status=vad["status"] if vad else "", start_ms=vad["start_ms"] if vad else "",
                end_ms=vad["end_ms"] if vad else "", speech_seconds=vad["speech_seconds"] if vad else "",
                segment_path=vad["segment_path"] if vad else "", segment_sha256=vad["segment_sha256"] if vad else "",
                asr_status=asr["status"] if asr else "", asr_text=text, lm_status=lm["lm_status"] if lm else "",
                perplexity=lm["perplexity"] if lm else "", kenlm_keep=lm["kenlm_keep"] if lm else "",
                kenlm_text_role=lm["kenlm_text_role"] if lm else "", parsed_text=parsed,
                vaani_char_distance=distance, candidate=str(reason == "candidate").lower(), reason=reason))
        write_csv(paths["run"] / "candidates.csv", candidates, CANDIDATE_COLUMNS)
        outcomes = dict(Counter(row["reason"] for row in candidates))
        timing = _timing(paths, pool)
        ledger = compute_ledger(paths, items_sha256)
        write_csv(paths["run"] / "compute_ledger.csv", ledger, LEDGER_COLUMNS)
        by_stage = defaultdict(float)
        for row in ledger:
            by_stage[row["stage"]] += float(row["gpu_hours"])
        compute = dict(
            gpu_hours_total=round(sum(float(row["gpu_hours"]) for row in ledger), 4),
            cpu_hours_total=round(sum(float(row["cpu_hours"]) for row in ledger), 4),
            gpu_hours_by_stage={stage: round(hours, 4) for stage, hours in sorted(by_stage.items())},
            jobs_by_status=dict(Counter(row["status"] for row in ledger)),
            gpu_types=sorted({row["gpu_type"] for row in ledger if int(row["gpu_count"])}),
            convention=("Per stage process: wall clock from process start (model loading included) x GPUs used; "
                        "failed and interrupted jobs included, interrupted ones up to their last heartbeat "
                        f"({HEARTBEAT_SECONDS} s). CPU-only stages are counted as CPU hours."))
        summary = dict(
            items=len(items), outcome_counts=outcomes, candidates=outcomes.get("candidate", 0),
            kenlm_keep_by_text_role={role: dict(counts) for role, counts in roles.items()},
            vaani_char_distance=dict(clips=len(distances),
                                     median=round(statistics.median(distances), 4) if distances else None),
            pool_clips_for_projection=pool, timing=timing, compute=compute, dfn_decision=config["dfn"]["decision"],
            items_sha256=items_sha256, candidates_sha256=sha256_file(paths["run"] / "candidates.csv"),
            code=code_identity(), note=NOTE,
            caveat=("Baseline-manifest clips have Vaani transcripts and most of them were KenLM training text, so "
                    "their keep rate is optimistic; compare the 'heldout' role. Timing excludes model loading."))
        write_json(paths["run"] / "summary.json", summary)
        return dict(items=len(items), outcome_counts=outcomes, candidates=summary["candidates"],
                    projected_pool_hours={stage: timing[stage]["projected_pool_hours"] for stage in TIMED_STAGES},
                    gpu_hours_total=compute["gpu_hours_total"], jobs_by_status=compute["jobs_by_status"],
                    files=[(paths["run"] / name).relative_to(paths["repo"]).as_posix()
                           for name in ("candidates.csv", "summary.json", "compute_ledger.csv")], note=NOTE)
