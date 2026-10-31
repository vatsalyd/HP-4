"""P1-02: versioned development reselection without changing extraction identity.

Only speaker grouping is normalized. Source metadata and original audio stay
unchanged. This prepares blank reviews; it does not supply labels or run models.
"""
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from rime.common.artifacts import (active_path, preserve_bytes, sha256_file,
                                   single_writer, write_csv, write_json)
from rime.part1_data import preparation as prep


UNKNOWN_SPEAKER_VALUES = frozenset({"", "na", "n/a", "nan", "none", "null", "unknown",
                                     "not available", "not_available", "<na>", "-"})
EXTRA_COLUMNS = ["normalized_speaker_id", "speaker_id_status", "selection_group", "split"]
DEFAULT_DEV = "evaluation/dev/part1_maithili_200_v2"


def normalize_speaker(value):
    """Explicit placeholders only; numeric IDs such as '0' remain known."""
    text = "" if value is None else str(value).strip()
    return "" if text.casefold() in UNKNOWN_SPEAKER_VALUES else text


def read_csv(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if (not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames)
                or not set(required).issubset(reader.fieldnames)):
            raise ValueError(f"Missing/duplicate CSV columns: {path}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Malformed CSV row: {path}")
    return rows


def group_for(row):
    speaker = normalize_speaker(row["speaker_id"])
    return "speaker:" + speaker if speaker else "audio:" + row["audio_sha256"]


def split_for(row, config):
    return ("calibration" if int(prep._rank(config["dev_seed"], "speaker-split", group_for(row)), 16) % 2 == 0
            else "audit")


def choose_reselection(rows, config, previous_rows, prior_use):
    if prior_use not in {"unknown", "used", "unused"}:
        raise ValueError("prior_use must be unknown, used or unused")
    lookup = {row["source_id"]: row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate source IDs in inventory")
    for row in previous_rows:
        current = lookup.get(row["source_id"])
        if current is None or current["audio_sha256"] != row["audio_sha256"]:
            raise ValueError("Previous selection does not match this source inventory")
    blocked_hashes = {r["audio_sha256"] for r in previous_rows} if prior_use != "unused" else set()
    blocked_speakers = {normalize_speaker(r["speaker_id"]) for r in previous_rows
                        if normalize_speaker(r["speaker_id"])} if prior_use != "unused" else set()
    eligible, withheld = [], []
    for row in rows:
        if row["audio_status"] != "validated_pcm_wav":
            continue
        speaker = normalize_speaker(row["speaker_id"])
        if (split_for(row, config) == "audit"
                and (row["audio_sha256"] in blocked_hashes or speaker in blocked_speakers)):
            withheld.append(row)
        else:
            eligible.append(dict(row, speaker_id=speaker))
    selected, targets = prep.choose_dev(eligible, config)
    # Restore raw metadata after grouping. Extra fields make the normalization explicit.
    restored = [dict(lookup[r["source_id"]], normalized_speaker_id=r["speaker_id"],
                     speaker_id_status="known" if r["speaker_id"] else "unknown",
                     selection_group=group_for(r), split=r["split"]) for r in selected]
    return restored, targets, dict(
        prior_use=prior_use, audit_candidates_withheld=len(withheld),
        prior_audio_hashes_protected=len(blocked_hashes),
        prior_known_speakers_protected=len(blocked_speakers),
        policy="Unless explicitly declared unused, all previous selections and their known speakers are withheld from the new audit. Unknown identities cannot be separated by speaker.")


def _validate_inventory(rows, config):
    if len(rows) != config["expected_source_rows"]:
        raise ValueError("Inventory does not cover the complete expected source population")
    coordinates = set()
    for row in rows:
        match = re.fullmatch(r"train-(\d{5})-of-(\d{5})\.parquet", row["source_shard"])
        if not match or int(match[2]) != config["expected_shards"]:
            raise ValueError("Unexpected source shard coordinate")
        shard, index = int(match[1]), int(row["source_row"])
        coordinate = (shard, index)
        if (shard >= config["expected_shards"] or index < 0 or coordinate in coordinates
                or row["source_id"] != prep.source_id(shard, index)):
            raise ValueError("Duplicate or incompatible source coordinates/IDs")
        coordinates.add(coordinate)
        if row["audio_status"] == "validated_pcm_wav":
            duration = float(row["duration_seconds"])
            if (not re.fullmatch("[0-9a-f]{64}", row["audio_sha256"])
                    or not math.isfinite(duration) or duration <= 0 or int(row["audio_bytes"]) <= 0
                    or row["transcript_group"] not in config["dev_targets"]):
                raise ValueError("Invalid validated-audio metadata")


def _previous_selection(repo, path, inventory_hash, lookup):
    directory = active_path(repo, path, "evaluation/dev")
    report_path, private_path = directory / "selection.json", directory / "selection_private.csv"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (report.get("source_inventory_sha256") != inventory_hash
            or report.get("selection_sha256") != sha256_file(private_path)):
        raise ValueError("Previous selection provenance/hash differs")
    rows = read_csv(private_path, prep.INVENTORY_COLUMNS + ["split"])
    if (len(rows) != report.get("items") or len({r["source_id"] for r in rows}) != len(rows)
            or Counter(r["split"] for r in rows) != {"calibration": report.get("calibration"),
                                                       "audit": report.get("audit")}):
        raise ValueError("Previous selection coverage differs")
    for row in rows:
        current = lookup.get(row["source_id"])
        if current is None or any(row[key] != current[key] for key in prep.INVENTORY_COLUMNS):
            raise ValueError("Previous selection metadata differs from original inventory")
    return rows, dict(path=Path(path).as_posix(), selection_sha256=sha256_file(private_path),
                     report_sha256=sha256_file(report_path))


def _coverage(rows):
    normalized = [dict(r, speaker_id=normalize_speaker(r["speaker_id"])) for r in rows]
    result = prep._coverage(normalized)
    result["unknown_speaker_fraction"] = result["unknown_speaker_items"] / len(rows)
    return result


def reselect_dev(repo, config, run_dir="runs/part1_data/source_v1", *, dev_dir=DEFAULT_DEV,
                 previous_devs=None, prior_use="unknown", baseline_manifest=None):
    paths = prep.locations(repo, config, run_dir)
    destination = active_path(repo, dev_dir, "evaluation/dev")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", destination.name):
        raise ValueError("Use a simple versioned development folder name")
    previous_devs = [config["dev_dir"]] if previous_devs is None else list(previous_devs)
    if len(set(previous_devs)) != len(previous_devs):
        raise ValueError("Duplicate previous development directories")
    for previous in previous_devs:
        old = active_path(repo, previous, "evaluation/dev")
        if destination.is_relative_to(old) or old.is_relative_to(destination):
            raise ValueError("New development output must be separate from previous selections")
    reservation_path = paths["manifests"] / f"dev_reserved_{destination.name}.csv"
    for path in (paths["run"], paths["raw"], paths["manifests"]):
        if not path.is_dir():
            raise FileNotFoundError("Complete source extraction is required before reselection")
    with single_writer(paths["run"]), single_writer(paths["manifests"]), single_writer(destination.parent / ("." + destination.name + ".lock")):
        if destination.exists():
            raise FileExistsError("Development output exists; never overwrite reviews; use a new version")
        receipt_path = paths["run"] / "run.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        prep._load_receipt(paths, config, receipt["identity"]["shards_dir"])
        summary_path, status_path = paths["manifests"] / "source_summary.json", paths["run"] / "extraction_status.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        status = json.loads(status_path.read_text(encoding="utf-8"))
        inventory_path = paths["manifests"] / "source_inventory.csv"
        inventory_hash = sha256_file(inventory_path)
        if (status.get("status") not in {"complete", "complete_with_source_failures"}
                or not summary.get("complete_pool_inventory")
                or summary.get("source_rows") != config["expected_source_rows"]
                or summary.get("inventory_sha256") != inventory_hash
                or summary.get("recipe_sha256") != receipt["recipe_sha256"]):
            raise ValueError("Incomplete or incompatible source inventory")
        rows = read_csv(inventory_path, prep.INVENTORY_COLUMNS)
        _validate_inventory(rows, config)
        lookup = {row["source_id"]: row for row in rows}
        previous_rows, history = [], []
        for previous in previous_devs:
            old_rows, old_receipt = _previous_selection(repo, previous, inventory_hash, lookup)
            previous_rows.extend(old_rows)
            history.append(old_receipt)
        selected, targets, exposure = choose_reselection(rows, config, previous_rows, prior_use)
        for row in selected:
            source_path = active_path(repo, row["audio_path"], "data/raw")
            if not source_path.is_relative_to(paths["raw"]) or not prep._verify_extracted(paths, row):
                raise ValueError(f"Missing/changed selected audio: {row['source_id']}")
        overlap = dict(status="not_checked", note="Prior baseline exposure is unknown; this is not an unseen voice test")
        if baseline_manifest is not None:
            if sha256_file(baseline_manifest) != prep.BASELINE_MANIFEST_SHA256:
                raise ValueError("Baseline manifest differs from the frozen 10,031-pair manifest")
            baseline_hashes = {r["audio_sha256"] for r in read_csv(baseline_manifest, ["audio_sha256"])}
            overlap = dict(status="checked", manifest_sha256=prep.BASELINE_MANIFEST_SHA256,
                           selected_clips_in_frozen_baseline=sum(r["audio_sha256"] in baseline_hashes for r in selected))
        staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", suffix=".partial", dir=destination.parent))
        for split in ("calibration", "audit"):
            subset = [r for r in selected if r["split"] == split]
            root = staging / split
            mapping = []
            for row in subset:
                relative = "audio/" + row["source_id"] + ".wav"
                blob = (paths["repo"] / row["audio_path"]).read_bytes()
                if hashlib.sha256(blob).hexdigest() != row["audio_sha256"]:
                    raise ValueError(f"Selected audio changed during export: {row['source_id']}")
                preserve_bytes(root / relative, blob, row["audio_sha256"])
                mapping.append(dict(source_id=row["source_id"], audio_path=relative, audio_sha256=row["audio_sha256"]))
            write_csv(root / "clips.csv", mapping, ["source_id", "audio_path", "audio_sha256"])
            blanks = [dict(source_id=r["source_id"], audio_path="audio/" + r["source_id"] + ".wav") for r in subset]
            for name in ("reviewer_A.csv", "reviewer_B.csv", "adjudication.csv"):
                write_csv(root / name, blanks, prep.REVIEW_COLUMNS)
        private = staging / "selection_private.csv"
        write_csv(private, selected, prep.INVENTORY_COLUMNS + EXTRA_COLUMNS)
        # Keep previous reservations conservatively, even when previous use was declared unused.
        reserved_hashes = {r["audio_sha256"] for r in previous_rows + selected}
        reservations = [dict(row, reservation="development_only") for row in rows if row["audio_sha256"] in reserved_hashes]
        packaged_reservation = staging / reservation_path.name
        write_csv(packaged_reservation, reservations, prep.INVENTORY_COLUMNS + ["reservation"])
        wrapper = Path(__file__).resolve().parents[3] / "scripts/data/reselect_dev.py"
        code = {**prep.code_identity(), "src/rime/part1_data/dev_reselect.py": sha256_file(__file__),
                "scripts/data/reselect_dev.py": sha256_file(wrapper)}
        usable = [r for r in rows if r["audio_status"] == "validated_pcm_wav"]
        report = dict(
            schema_version="rime-p1-dev-reselection-v1", created_utc=prep.now(),
            items=len(selected), calibration=config["calibration_count"],
            audit=config["dev_count"] - config["calibration_count"], seed=config["dev_seed"],
            target_counts_by_split=targets,
            actual_counts_by_split={split: dict(Counter(r["transcript_group"] for r in selected if r["split"] == split))
                                    for split in ("calibration", "audit")},
            coverage_by_split={split: _coverage([r for r in selected if r["split"] == split])
                               for split in ("calibration", "audit")},
            known_speakers_overlap=0, audio_hashes_overlap=0,
            unknown_speaker_items=sum(r["speaker_id_status"] == "unknown" for r in selected),
            speaker_policy=dict(casefolded_placeholders=sorted(UNKNOWN_SPEAKER_VALUES),
                                known_ids="Trim surrounding whitespace; preserve case and numeric IDs",
                                unknown_group="audio SHA-256; identical audio cannot cross splits",
                                raw_metadata_preserved=True,
                                warning="Known speakers are separated; speaker separation cannot be guaranteed for unknown identities."),
            pool_speaker_metadata=dict(validated_audio_items=len(usable),
                unknown_items=sum(not normalize_speaker(r["speaker_id"]) for r in usable),
                unknown_raw_values=dict(Counter(r["speaker_id"] for r in usable if not normalize_speaker(r["speaker_id"])))),
            previous_selections=history, prior_exposure=exposure,
            source_rows=len(rows), source_status=summary["status"],
            source_validation_failures=summary["failed_or_unsupported"],
            source_inventory_sha256=inventory_hash, source_recipe_sha256=receipt["recipe_sha256"],
            source_receipt_sha256=sha256_file(receipt_path), source_summary_sha256=sha256_file(summary_path),
            selection_sha256=sha256_file(private), code_sha256=code, runtime=prep.runtime_identity(paths["repo"]),
            reservation_manifest=reservation_path.relative_to(paths["repo"]).as_posix(),
            reservation_sha256=sha256_file(packaged_reservation), reserved_source_rows=len(reservations),
            reserved_audio_hashes=sorted(reserved_hashes), frozen_baseline_overlap=overlap,
            training_exclusion_policy="Union of this selection and all supplied prior selections, including identical copies and derived descendants; exclude from ASR fitting/improved TTS only. The mandated complete baseline control remains unchanged.",
            note="Stratified ASR/filter development only, not unbiased output precision or unseen voice evaluation. Blank labels; audit stays sealed. Inspect coverage; no exact unknown-speaker balance is promised.")
        write_json(staging / "selection.json", report)
        # Same-byte reuse recovers interruption between ledger publication and pack publication.
        # A different pre-existing ledger is an error, never overwritten.
        preserve_bytes(reservation_path, packaged_reservation.read_bytes(), report["reservation_sha256"])
        os.rename(staging, destination)
        return report
