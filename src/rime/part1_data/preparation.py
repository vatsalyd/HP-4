"""P1-01 extraction and P1-02 review preparation; offline, no ASR/training.

Parquet audio bytes are copied verbatim. PCM WAV validation uses the standard
library; unsupported/corrupt audio is preserved and explicitly flagged.
"""
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
import wave

from rime.common.artifacts import (active_path, json_hash, preserve_bytes,
                                   sha256_file, single_writer, write_csv, write_json)


SOURCE_REVISION = "9e6ed4f94f7060e633cbc500480623ae7521522c"
BASELINE_MANIFEST_SHA256 = "271fdc8a630b9fd8b3a90a30622ab00ff51279d68cdee39ce5224909b6629c36"
MARKERS = re.compile(r"\[unintelligible\]|\[inaudible\]|<UNKNOWN_SEGMENT>", re.IGNORECASE)
INVENTORY_COLUMNS = [
    "source_id", "source_shard", "source_row", "original_transcript", "transcript_was_null",
    "transcript_group", "speaker_id", "source_utterance_id", "source_language", "district",
    "audio_path", "audio_sha256", "audio_bytes", "duration_seconds", "sample_rate", "channels",
    "extraction_status", "audio_status", "failure_reason",
]
REVIEW_COLUMNS = ["source_id", "audio_path", "language", "gold_transcript", "audio_usable",
                  "overlapping_speakers", "uncertain", "notes", "reviewer_name", "native_maithili"]
OPTIONAL_COLUMNS = ["speakerID", "UtteranceSequenceID", "language", "district"]


def now():
    return datetime.now(timezone.utc).isoformat()


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    required = {"schema_version", "source_repo", "source_revision", "source_prefix",
                "expected_shards", "expected_source_rows", "raw_dir", "manifest_dir", "dev_dir",
                "dev_count", "calibration_count", "dev_seed", "dev_targets"}
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError("Configuration keys do not match the preparation contract")
    if (config["schema_version"] != "rime-p1-preparation-v1"
            or config["source_repo"] != "ARTPARK-IISc/Vaani"
            or config["source_revision"] != SOURCE_REVISION
            or config["source_prefix"] != "audio/Maithili"):
        raise ValueError("Only the prescribed pinned Vaani Maithili source is supported")
    for key in ("expected_shards", "expected_source_rows", "dev_count", "calibration_count"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if any(not isinstance(config[key], str) or not config[key] for key in ("raw_dir", "manifest_dir", "dev_dir")):
        raise ValueError("Output locations must be nonempty relative paths")
    if (not isinstance(config["dev_targets"], dict)
            or type(config["dev_seed"]) is not int or config["calibration_count"] >= config["dev_count"]
            or set(config["dev_targets"]) != {"empty_original", "nonempty_original", "restricted_marker"}
            or any(type(n) is not int or n < 0 for n in config["dev_targets"].values())
            or sum(config["dev_targets"].values()) != config["dev_count"]):
        raise ValueError("Invalid development split sizes/stratum targets")
    return config


def locations(repo, config, run_dir):
    return dict(repo=Path(repo).resolve(), run=active_path(repo, run_dir, "runs/part1_data"),
                raw=active_path(repo, config["raw_dir"], "data/raw"),
                manifests=active_path(repo, config["manifest_dir"], "data/manifests"),
                dev=active_path(repo, config["dev_dir"], "evaluation/dev"))


def code_identity():
    base = Path(__file__).resolve().parents[1]
    files = [base / "common/artifacts.py", Path(__file__).resolve()]
    # The command wrapper is also part of the recipe when installed in this repository.
    wrapper = base.parents[1] / "scripts/data/prepare_part1.py"
    if wrapper.is_file():
        files.append(wrapper)
    return {str(path.relative_to(base.parents[1])).replace("\\", "/"): sha256_file(path)
            for path in files}


def runtime_identity(repo):
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        head = "unavailable"
    return dict(python=sys.version, platform=platform.platform(), hostname=platform.node(),
                pyarrow=importlib.metadata.version("pyarrow"), git_revision=head)


def transcript_group(text):
    if text is None or not text.strip():
        return "empty_original"
    return "restricted_marker" if MARKERS.search(text) else "nonempty_original"


def source_id(shard_index, row):
    return f"vaani_mai_s{shard_index:05d}_r{row:07d}"


def inspect_wav(blob):
    """Decode/check PCM frame counts without rewriting or resampling the audio."""
    with wave.open(io.BytesIO(blob), "rb") as audio:
        frames, rate, channels = audio.getnframes(), audio.getframerate(), audio.getnchannels()
        width = audio.getsampwidth()
        if frames <= 0 or rate <= 0 or channels <= 0 or audio.getcomptype() != "NONE":
            raise ValueError("empty_or_unsupported_wav")
        actual = 0
        while True:
            block = audio.readframes(65536)
            if not block:
                break
            if len(block) % (channels * width):
                raise ValueError("incomplete_pcm_frame")
            actual += len(block) // (channels * width)
        if actual != frames:
            raise ValueError("truncated_wav")
        return dict(duration_seconds=f"{frames / rate:.9f}", sample_rate=rate, channels=channels)


def _shard_metadata(path):
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as parquet:
        if not {"audio", "transcript"}.issubset(parquet.schema_arrow.names):
            raise ValueError(f"Required audio/transcript columns missing: {path.name}")
        estimate = 0
        for group in range(parquet.metadata.num_row_groups):
            metadata = parquet.metadata.row_group(group)
            for index in range(metadata.num_columns):
                column = metadata.column(index)
                if column.path_in_schema == "audio.bytes":
                    estimate += column.total_uncompressed_size
        return parquet.metadata.num_rows, estimate


def _iter_records(path):
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as parquet:
        columns = ["audio", "transcript"] + [c for c in OPTIONAL_COLUMNS if c in parquet.schema_arrow.names]
        for batch in parquet.iter_batches(batch_size=16, columns=columns, use_threads=False):
            yield from batch.to_pylist()


def preflight(repo, config, shards_dir, run_dir):
    paths = locations(repo, config, run_dir)
    shards_dir = Path(shards_dir).absolute()
    if tuple(shards_dir.parts[-4:]) != ("snapshots", SOURCE_REVISION, "audio", "Maithili"):
        raise ValueError("Use the original pinned HF snapshots/<revision>/audio/Maithili directory")
    count = config["expected_shards"]
    names = [f"train-{i:05d}-of-{count:05d}.parquet" for i in range(count)]
    actual = sorted(p.name for p in shards_dir.glob("*.parquet"))
    if actual != names:
        raise ValueError(f"Missing/unexpected source shards: expected {count}, found {len(actual)}")
    with single_writer(paths["run"]), single_writer(paths["raw"]), single_writer(paths["manifests"]):
        shards = []
        for index, name in enumerate(names):
            path = shards_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"Unreadable or broken shard link: {name}")
            rows, estimate = _shard_metadata(path)
            shards.append(dict(filename=name, rows=rows, bytes=path.stat().st_size,
                               sha256=sha256_file(path), audio_bytes_estimate=estimate))
            print(f"Verified source shard {index + 1}/{count}: {name}", flush=True)
        if sum(s["rows"] for s in shards) != config["expected_source_rows"]:
            raise ValueError("Source row total differs from expected pool; refusing a partial source")
        identity = dict(config=config, shards_dir=str(shards_dir), shards=shards, code=code_identity(),
                        runtime=runtime_identity(paths["repo"]))
        # Git metadata is provenance, not a reason to invalidate identical component code.
        compatible = {**identity, "runtime": {k: v for k, v in identity["runtime"].items()
                                               if k != "git_revision"}}
        recipe_hash = json_hash(compatible)
        target = paths["run"] / "run.json"
        if target.exists():
            previous = json.loads(target.read_text(encoding="utf-8"))
            if previous["recipe_sha256"] != recipe_hash:
                raise ValueError("Incompatible preflight/resume identity; use a new configuration/output version")
        owner = dict(run_dir=str(paths["run"]), recipe_sha256=recipe_hash)
        for destination in (paths["raw"], paths["manifests"]):
            owner_path = destination / "owner.json"
            if owner_path.exists():
                if json.loads(owner_path.read_text(encoding="utf-8")) != owner:
                    raise FileExistsError(f"Output is owned by another run: {destination}")
            else:
                if any(p.name != ".writer.lock" for p in destination.iterdir()):
                    raise FileExistsError(f"Fresh output required: {destination}")
                write_json(owner_path, owner)
        if not target.exists():
            write_json(target, dict(stage="source_preparation", created_utc=now(),
                                    recipe_sha256=recipe_hash, identity=identity,
                                    note="Offline source hashes; no ASR or human labels generated"))
        estimate = sum(s["audio_bytes_estimate"] for s in shards)
        existing_parent = paths["raw"]
        while not existing_parent.exists():
            existing_parent = existing_parent.parent
        report = dict(source_rows=sum(s["rows"] for s in shards), shards=count,
                      source_parquet_bytes=sum(s["bytes"] for s in shards),
                      audio_column_uncompressed_bytes_estimate=estimate,
                      estimate_note="Parquet audio-column estimate, not a guaranteed extracted size; allow filesystem/ledger overhead",
                      output_filesystem_free_bytes=shutil.disk_usage(existing_parent).free,
                      recipe_sha256=recipe_hash)
        write_json(paths["run"] / "preflight.json", report)
        return report


def _load_receipt(paths, config, shards_dir):
    receipt = json.loads((paths["run"] / "run.json").read_text(encoding="utf-8"))
    identity = receipt["identity"]
    compatible = {**identity, "runtime": {k: v for k, v in identity["runtime"].items()
                                           if k != "git_revision"}}
    if json_hash(compatible) != receipt["recipe_sha256"]:
        raise ValueError("Run receipt identity/hash changed; preserve it and investigate")
    for destination in (paths["raw"], paths["manifests"]):
        owner = json.loads((destination / "owner.json").read_text(encoding="utf-8"))
        if owner != dict(run_dir=str(paths["run"]), recipe_sha256=receipt["recipe_sha256"]):
            raise ValueError("Output ownership differs; do not mix runs")
    current_runtime = runtime_identity(paths["repo"])
    if (identity["config"] != config or identity["shards_dir"] != str(Path(shards_dir).absolute())
            or identity["code"] != code_identity()
            or any(identity["runtime"][k] != value for k, value in current_runtime.items() if k != "git_revision")):
        raise ValueError("Incompatible input/code/environment; preserve old outputs and use a new version")
    return receipt


def _database(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    definitions = ",".join(f"{c} TEXT NOT NULL" for c in INVENTORY_COLUMNS)
    db.execute(f"CREATE TABLE IF NOT EXISTS clips ({definitions}, PRIMARY KEY(source_id), UNIQUE(source_shard, source_row))")
    db.execute("CREATE TABLE IF NOT EXISTS shards (filename TEXT PRIMARY KEY, sha256 TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS attempts (started TEXT, ended TEXT, status TEXT, seconds REAL)")
    db.commit()
    return db


def _extract_record(paths, record, shard, index, row_index):
    row = {name: "" for name in INVENTORY_COLUMNS}
    def metadata(key):
        return "" if record.get(key) is None else str(record[key])
    row.update(source_id=source_id(index, row_index), source_shard=shard, source_row=str(row_index),
               speaker_id=metadata("speakerID"), source_utterance_id=metadata("UtteranceSequenceID"),
               source_language=metadata("language"), district=metadata("district"),
               extraction_status="failed", audio_status="not_validated")
    original = record.get("transcript")
    if original is not None and not isinstance(original, str):
        raise ValueError(f"Unexpected transcript type at {row['source_id']}; inspect source schema")
    row.update(original_transcript=original or "", transcript_was_null=str(original is None).lower(),
               transcript_group=transcript_group(original))
    audio = record.get("audio")
    blob = audio.get("bytes") if isinstance(audio, dict) else None
    if not isinstance(blob, (bytes, bytearray, memoryview)) or not blob:
        row["failure_reason"] = "embedded_audio_bytes_missing_or_empty"
        return row
    blob = bytes(blob)
    digest = hashlib.sha256(blob).hexdigest()
    extension = ".wav" if blob[:4] in (b"RIFF", b"RF64") else ".bin"
    target = paths["raw"] / "audio" / f"shard_{index:05d}" / (row["source_id"] + extension)
    preserve_bytes(target, blob, digest)
    row.update(audio_path=target.relative_to(paths["repo"]).as_posix(), audio_sha256=digest,
               audio_bytes=str(len(blob)), extraction_status="complete")
    try:
        row.update(inspect_wav(blob), audio_status="validated_pcm_wav")
    except (ValueError, wave.Error, EOFError, OSError):
        row.update(audio_status="failed_validation", failure_reason="unsupported_or_corrupt_pcm_wav_preserved")
    return {key: str(value) for key, value in row.items()}


def _verify_extracted(paths, row):
    if row["extraction_status"] != "complete":
        return False
    path = active_path(paths["repo"], row["audio_path"], "data/raw")
    if not path.is_relative_to(paths["raw"]):
        raise ValueError("Inventory audio escapes this raw workspace")
    if not path.exists():
        return False
    if sha256_file(path) != row["audio_sha256"]:
        raise ValueError(f"Extracted audio changed: {row['source_id']}; refusing silent replacement")
    return True


def _export_inventory(paths, config, db, recipe):
    count = db.execute("SELECT COUNT(*) FROM clips").fetchone()[0]
    if count != config["expected_source_rows"]:
        raise ValueError("Cannot publish a complete inventory with missing source IDs")
    inventory = paths["manifests"] / "source_inventory.csv"
    write_csv(inventory, (dict(r) for r in db.execute("SELECT * FROM clips ORDER BY source_id")), INVENTORY_COLUMNS)
    eligible_count = db.execute("SELECT COUNT(*) FROM clips WHERE audio_status='validated_pcm_wav'").fetchone()[0]
    failed_count = count - eligible_count
    job = paths["manifests"] / "asr_job_manifest.csv"
    write_csv(job, (dict(row, processing_status="not_processed") for row in db.execute(
        "SELECT * FROM clips WHERE audio_status='validated_pcm_wav' ORDER BY source_id")),
        INVENTORY_COLUMNS + ["processing_status"])
    write_csv(paths["manifests"] / "source_failures.csv", (dict(row) for row in db.execute(
        "SELECT * FROM clips WHERE audio_status!='validated_pcm_wav' ORDER BY source_id")), INVENTORY_COLUMNS)
    report = dict(complete_pool_inventory=True, source_rows=count,
                  extracted_originals=db.execute("SELECT COUNT(*) FROM clips WHERE extraction_status='complete'").fetchone()[0],
                  validated_pcm_wav=eligible_count, failed_or_unsupported=failed_count,
                  unique_audio_hashes=db.execute("SELECT COUNT(DISTINCT audio_sha256) FROM clips WHERE audio_sha256!=''").fetchone()[0],
                  transcript_groups=dict(db.execute("SELECT transcript_group,COUNT(*) FROM clips GROUP BY transcript_group")),
                  inventory_sha256=sha256_file(inventory), asr_job_manifest_sha256=sha256_file(job),
                  recipe_sha256=recipe, status="complete" if not failed_count else "complete_with_source_failures",
                  note="All source rows accounted for. Validation failures are not language/quality rejections. No ASR run yet.")
    write_json(paths["manifests"] / "source_summary.json", report)
    return report


def extract(repo, config, shards_dir, run_dir, *, max_shards=None):
    if max_shards is not None and max_shards <= 0:
        raise ValueError("max_shards must be positive")
    paths = locations(repo, config, run_dir)
    with single_writer(paths["run"]), single_writer(paths["raw"]), single_writer(paths["manifests"]):
        receipt = _load_receipt(paths, config, shards_dir)
        db = _database(paths["run"] / "progress.sqlite3")
        started, start, status = now(), time.monotonic(), "failed"
        write_json(paths["run"] / "extraction_status.json", dict(status="running", started_utc=started))
        try:
            processed = 0
            for index, shard in enumerate(receipt["identity"]["shards"]):
                path = Path(shards_dir) / shard["filename"]
                if sha256_file(path) != shard["sha256"]:
                    raise ValueError(f"Source shard hash changed: {shard['filename']}")
                previous = list(db.execute("SELECT * FROM clips WHERE source_shard=? ORDER BY CAST(source_row AS INTEGER)",
                                           (shard["filename"],)))
                complete = db.execute("SELECT sha256 FROM shards WHERE filename=?", (shard["filename"],)).fetchone()
                if complete and complete["sha256"] != shard["sha256"]:
                    raise ValueError("Progress source hash differs from frozen recipe")
                if previous and any(r["source_id"] != source_id(index, int(r["source_row"])) for r in previous):
                    raise ValueError("Progress source ID mapping differs from the frozen source order")
                if complete and [int(r["source_row"]) for r in previous] != list(range(shard["rows"])):
                    raise ValueError("Completed-shard progress does not cover exactly its source rows")
                if complete and len(previous) == shard["rows"] and all(_verify_extracted(paths, r) for r in previous):
                    print(f"Verified completed shard {index + 1}/{len(receipt['identity']['shards'])}", flush=True)
                    continue
                if max_shards is not None and processed >= max_shards:
                    break
                print(f"Extracting shard {index + 1}/{len(receipt['identity']['shards'])}: {shard['filename']}", flush=True)
                seen = 0
                for row_index, record in enumerate(_iter_records(path)):
                    old = db.execute("SELECT * FROM clips WHERE source_id=?", (source_id(index, row_index),)).fetchone()
                    if old is None or not _verify_extracted(paths, old):
                        row = _extract_record(paths, record, shard["filename"], index, row_index)
                        placeholders = ",".join("?" for _ in INVENTORY_COLUMNS)
                        db.execute(f"INSERT OR REPLACE INTO clips VALUES ({placeholders})",
                                   [row[name] for name in INVENTORY_COLUMNS])
                    seen += 1
                    if seen % 100 == 0:
                        db.commit()
                if seen != shard["rows"]:
                    raise ValueError(f"Read count differs from source metadata: {shard['filename']}")
                db.execute("INSERT OR REPLACE INTO shards VALUES (?,?)", (shard["filename"], shard["sha256"]))
                db.commit()
                processed += 1
            status = "incomplete"
            if db.execute("SELECT COUNT(*) FROM shards").fetchone()[0] == config["expected_shards"]:
                report = _export_inventory(paths, config, db, receipt["recipe_sha256"])
                status = report["status"]
            else:
                report = dict(status=status, complete_pool_inventory=False,
                              inventoried_rows=db.execute("SELECT COUNT(*) FROM clips").fetchone()[0],
                              expected_source_rows=config["expected_source_rows"],
                              note="Diagnostic limit/interruption; rerun without max-shards. No complete manifests published.")
            write_json(paths["run"] / "extraction_status.json", report)
            return report
        finally:
            db.commit()
            db.execute("INSERT INTO attempts VALUES (?,?,?,?)", (started, now(), status, time.monotonic() - start))
            db.commit()
            write_json(paths["run"] / "attempts.json", [dict(row) for row in db.execute("SELECT * FROM attempts")])
            db.close()
            if status == "failed":
                write_json(paths["run"] / "extraction_status.json",
                           dict(status="failed", complete_pool_inventory=False,
                                note="Inspect the command error and attempt ledger; preserve outputs and resume the same compatible job."))


def _rank(seed, salt, value):
    return hashlib.sha256(f"{seed}|{salt}|{value}".encode("utf-8")).hexdigest()


def _coverage(rows):
    durations = [float(r["duration_seconds"]) for r in rows]
    return dict(known_speakers=len({r["speaker_id"] for r in rows if r["speaker_id"]}),
                unknown_speaker_items=sum(not r["speaker_id"] for r in rows),
                source_shards=len({r["source_shard"] for r in rows}),
                districts=dict(Counter(r["district"] or "unknown" for r in rows)),
                duration_seconds=dict(minimum=min(durations), median=statistics.median(durations), maximum=max(durations)))


def choose_dev(rows, config):
    """Speaker-group assignment, unique audio and reproducible stratified draws."""
    usable = [dict(r) for r in rows if r["audio_status"] == "validated_pcm_wav"]
    # Identical audio must not cross groups even when speaker metadata conflicts.
    speakers_by_hash = {}
    for row in usable:
        speakers_by_hash.setdefault(row["audio_sha256"], set()).add(row["speaker_id"])
    candidates = [r for r in usable if len(speakers_by_hash[r["audio_sha256"]]) == 1]
    seed = config["dev_seed"]
    pools = {"calibration": [], "audit": []}
    for row in candidates:
        group = "speaker:" + row["speaker_id"] if row["speaker_id"] else "audio:" + row["audio_sha256"]
        split = "calibration" if int(_rank(seed, "speaker-split", group), 16) % 2 == 0 else "audit"
        pools[split].append(row)
    chosen, used = [], set()
    targets = {}
    for split, size in (("calibration", config["calibration_count"]),
                        ("audit", config["dev_count"] - config["calibration_count"])):
        targets[split] = {group: int(target * size / config["dev_count"])
                          for group, target in config["dev_targets"].items()}
        ordered = sorted(pools[split], key=lambda r: (_rank(seed, "selection", r["source_id"]), r["source_id"]))
        subset = []
        for group, wanted in targets[split].items():
            for row in ordered:
                if len([r for r in subset if r["transcript_group"] == group]) >= wanted:
                    break
                if row["transcript_group"] == group and row["audio_sha256"] not in used:
                    subset.append(row)
                    used.add(row["audio_sha256"])
        # Shortfalls/rounding fill from the same speaker-isolated split, never by copying an item.
        for row in ordered:
            if len(subset) == size:
                break
            if row["audio_sha256"] not in used:
                subset.append(row)
                used.add(row["audio_sha256"])
        if len(subset) != size:
            raise ValueError(f"Insufficient unique audio in speaker-isolated {split}; do not silently relax the split")
        chosen.extend(dict(row, split=split) for row in subset)
    known_cal = {r["speaker_id"] for r in chosen if r["split"] == "calibration" and r["speaker_id"]}
    known_audit = {r["speaker_id"] for r in chosen if r["split"] == "audit" and r["speaker_id"]}
    if known_cal & known_audit or len(used) != config["dev_count"]:
        raise ValueError("Development split leakage")
    return sorted(chosen, key=lambda r: (r["split"], r["source_id"])), targets


def select_dev(repo, config, run_dir, *, baseline_manifest=None):
    paths = locations(repo, config, run_dir)
    with single_writer(paths["run"]), single_writer(paths["manifests"]), single_writer(paths["dev"].parent / ("." + paths["dev"].name + ".lock")):
        if paths["dev"].exists():
            raise FileExistsError("Development folder already exists; preserve native reviews and use a new version")
        summary = json.loads((paths["manifests"] / "source_summary.json").read_text(encoding="utf-8"))
        receipt = json.loads((paths["run"] / "run.json").read_text(encoding="utf-8"))
        _load_receipt(paths, config, receipt["identity"]["shards_dir"])
        status = json.loads((paths["run"] / "extraction_status.json").read_text(encoding="utf-8"))
        inventory = paths["manifests"] / "source_inventory.csv"
        if (status["status"] not in ("complete", "complete_with_source_failures")
                or not summary["complete_pool_inventory"] or summary["source_rows"] != config["expected_source_rows"]
                or summary["inventory_sha256"] != sha256_file(inventory)
                or summary["recipe_sha256"] != receipt["recipe_sha256"]
                or receipt["identity"]["config"] != config or receipt["identity"]["code"] != code_identity()):
            raise ValueError("Incomplete or incompatible source inventory")
        with inventory.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        selected, targets = choose_dev(rows, config)
        baseline_overlap = dict(status="not_checked", note="No baseline manifest provided; prior exposure is unknown")
        if baseline_manifest is not None:
            if sha256_file(baseline_manifest) != BASELINE_MANIFEST_SHA256:
                raise ValueError("Baseline manifest hash differs from our frozen 10,031-pair manifest")
            with Path(baseline_manifest).open(encoding="utf-8-sig", newline="") as stream:
                baseline_hashes = {r["audio_sha256"] for r in csv.DictReader(stream)}
            baseline_overlap = dict(status="checked", manifest_sha256=BASELINE_MANIFEST_SHA256,
                                    selected_clips_in_frozen_baseline=sum(r["audio_sha256"] in baseline_hashes for r in selected),
                                    note="Baseline training exposure; this is not an unseen-TTS voice test")
        # Validate every selected file before creating any human-work directory.
        for row in selected:
            if not _verify_extracted(paths, row):
                raise ValueError(f"Missing selected audio: {row['source_id']}")
        paths["dev"].parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{paths['dev'].name}.", suffix=".partial", dir=paths["dev"].parent))
        for split in ("calibration", "audit"):
            subset = [r for r in selected if r["split"] == split]
            root = staging / split
            mapping = []
            for row in subset:
                relative = "audio/" + row["source_id"] + ".wav"
                preserve_bytes(root / relative, (paths["repo"] / row["audio_path"]).read_bytes(), row["audio_sha256"])
                mapping.append(dict(source_id=row["source_id"], audio_path=relative,
                                    audio_sha256=row["audio_sha256"]))
            write_csv(root / "clips.csv", mapping, ["source_id", "audio_path", "audio_sha256"])
            blanks = [dict(source_id=r["source_id"], audio_path="audio/" + r["source_id"] + ".wav") for r in subset]
            for reviewer in ("A", "B"):
                write_csv(root / f"reviewer_{reviewer}.csv", blanks, REVIEW_COLUMNS)
            write_csv(root / "adjudication.csv", blanks, REVIEW_COLUMNS)
        write_csv(staging / "selection_private.csv", selected, INVENTORY_COLUMNS + ["split"])
        # Exclude identical-audio copies too, not just these 200 source IDs.
        reserved_hashes = {row["audio_sha256"] for row in selected}
        reservation = [dict(row, reservation="development_only") for row in rows
                       if row["audio_sha256"] in reserved_hashes]
        write_csv(paths["manifests"] / "dev_reserved.csv", reservation, INVENTORY_COLUMNS + ["reservation"])
        counts = {split: dict(Counter(r["transcript_group"] for r in selected if r["split"] == split))
                  for split in ("calibration", "audit")}
        report = dict(items=len(selected), calibration=config["calibration_count"],
                      audit=config["dev_count"] - config["calibration_count"], seed=config["dev_seed"],
                      target_counts_by_split=targets, actual_counts_by_split=counts,
                      coverage_by_split={split: _coverage([r for r in selected if r["split"] == split])
                                         for split in ("calibration", "audit")},
                      known_speakers_overlap=0, unknown_speaker_items=sum(not r["speaker_id"] for r in selected),
                      source_inventory_sha256=summary["inventory_sha256"],
                      selection_sha256=sha256_file(staging / "selection_private.csv"),
                      reserved_source_rows=len(reservation),
                      frozen_baseline_overlap=baseline_overlap,
                      note="Stratified ASR/filter dev, not unbiased corpus precision or official held-out sentences. No human labels filled. Keep audit private; reserve all matching audio hashes from future training. Frozen baseline is unchanged; prior training exposure must be disclosed.")
        write_json(staging / "selection.json", report)
        write_json(paths["manifests"] / "dev_reserved.summary.json",
                   dict(selection_sha256=report["selection_sha256"], reserved_audio_hashes=sorted(reserved_hashes)))
        # Publish a complete review pack together; interrupted staging folders are never reviewed.
        os.rename(staging, paths["dev"])
        return report
