"""Small, testable helpers for the two Part 1 development notebooks.

No model inference or audio synthesis is used to create the baseline manifest.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

VAANI_REPO = "ARTPARK-IISc/Vaani"
VAANI_REVISION = "9e6ed4f94f7060e633cbc500480623ae7521522c"
VAANI_PREFIX = "audio/Maithili/"
MODEL_REPO = "ai4bharat/indic-parler-tts-pretrained"
MODEL_REVISION = "faa38664b5cd23884dfa2a80ecd36a8c10f606e1"
PARLER_COMMIT = "d108732cd57788ec86bc857d99a6cabd66663d68"
MANIFEST_COLUMNS = ["pair_id", "transcript", "audio_path", "audio_sha256",
                    "speaker_id", "duration_seconds", "sample_rate", "channels",
                    "source_row", "source_utterance_id", "source_language"]
BAD_MARKERS = re.compile(r"\[unintelligible\]|\[inaudible\]|<unknown_segment>", re.I)
TAGS = re.compile(r"<[^<>]*>|\[[^\[\]]*\]")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows, columns):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def clean_baseline_transcript(value):
    """Implement the clarified PS's seven-step baseline, without ASR/normalization.

    Unbalanced curly braces stop the run for inspection instead of silently
    inventing a repair or excluding a potentially eligible clip.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return "", "empty_original"
    if not isinstance(value, str):
        raise TypeError(f"Expected transcript string/None; got {type(value).__name__}")
    if BAD_MARKERS.search(value):
        return "", "restricted_marker"
    value = TAGS.sub("", value)
    kept, depth = [], 0
    for char in value:
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced curly brace: inspect the source annotation")
        elif depth == 0:
            kept.append(char)
    if depth:
        raise ValueError("Unbalanced curly brace: inspect the source annotation")
    text = " ".join("".join(kept).replace("--", "").split())
    return (text, "kept") if text else ("", "empty_after_cleaning")


def _audio_bytes(audio):
    if not isinstance(audio, dict):
        raise TypeError("Cast the audio column to datasets.Audio(decode=False) first")
    if audio.get("bytes") is not None:
        return bytes(audio["bytes"])
    path = audio.get("path")
    if path and Path(path).is_file():
        return Path(path).read_bytes()
    raise ValueError("Audio bytes unavailable; do not substitute decoded/re-encoded audio")


def build_manifest(records, root, *, expected_source_rows, source_files=None):
    """Consume the complete pinned pool in source order, with no pair-count cap.

    Original audio bytes are preserved. Failures abort rather than adding an
    unauthorized quality/length/language filter to the prescribed baseline.
    """
    import soundfile as sf

    if not isinstance(expected_source_rows, int) or expected_source_rows <= 0:
        raise ValueError("The pinned source row count is required for a complete baseline")
    root = Path(root).resolve()
    name = "baseline_pipeline_manifest.csv"
    path = root / name
    if path.exists():
        raise FileExistsError(f"{path} exists. Reuse it or choose a NEW output folder.")
    root.mkdir(parents=True, exist_ok=True)
    audio_dir = root / "audio" / "original"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows, by_hash, counts = [], {}, Counter()
    scanned = 0
    audit_tmp = root / (name + ".audit.csv.partial")
    with audit_tmp.open("w", newline="", encoding="utf-8") as f:
        audit = csv.DictWriter(f, fieldnames=["source_row", "decision", "pair_id"], lineterminator="\n")
        audit.writeheader()
        for index, record in enumerate(records):
            scanned += 1
            try:
                text, decision = clean_baseline_transcript(record["transcript"])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Source row {index}: {exc}") from exc
            pair_id = ""
            if decision == "kept":
                blob = _audio_bytes(record["audio"])
                digest = hashlib.sha256(blob).hexdigest()
                pair_id = "mai_" + digest
                if digest in by_hash:
                    if by_hash[digest] != text:
                        raise ValueError(f"Source row {index}: identical audio has conflicting transcripts. Inspect before proceeding.")
                    decision = "duplicate_audio"
                else:
                    # Read metadata only. Never resave source audio through soundfile.
                    info = sf.info(io.BytesIO(blob))
                    if info.frames <= 0:
                        raise ValueError(f"Source row {index}: zero-frame audio; inspect source")
                    extension = {"WAV": ".wav", "FLAC": ".flac", "OGG": ".ogg"}.get(info.format)
                    if extension is None:
                        raise ValueError(f"Unexpected source audio format {info.format}: inspect before proceeding")
                    relative = Path("audio") / "original" / (digest + extension)
                    target = root / relative
                    if target.exists():
                        if sha256_file(target) != digest:
                            raise ValueError(f"Existing audio hash mismatch: {target}")
                    else:
                        target.write_bytes(blob)
                    rows.append(dict(pair_id=pair_id, transcript=text,
                                     audio_path=relative.as_posix(), audio_sha256=digest,
                                     speaker_id=str(record.get("speakerID") or ""),
                                     duration_seconds=f"{info.frames / info.samplerate:.9f}",
                                     sample_rate=info.samplerate, channels=info.channels,
                                     source_row=index,
                                     source_utterance_id=str(record.get("UtteranceSequenceID", "")),
                                     source_language=str(record.get("language") or "")))
                    by_hash[digest] = text
            counts[decision] += 1
            audit.writerow(dict(source_row=index, decision=decision, pair_id=pair_id))
            if scanned % 5000 == 0:
                print(f"Scanned {scanned:,} source rows; retained {len(rows):,} unique pairs", flush=True)
    complete = scanned == expected_source_rows
    if not complete:
        raise ValueError(f"Full scan count mismatch: {scanned} versus expected {expected_source_rows}; manifest not written")
    if not rows:
        raise ValueError("No eligible transcripts found; inspect source/schema/access")
    rows.sort(key=lambda row: row["pair_id"])
    write_csv(path, rows, MANIFEST_COLUMNS)
    audit_tmp.replace(root / (name + ".audit.csv"))
    summary = dict(mode="full", complete_pool_scan=complete,
                   usable_as_complete_baseline_manifest=complete,
                   selection="complete pool",
                   source_repo=VAANI_REPO, source_revision=VAANI_REVISION,
                   source_prefix=VAANI_PREFIX, ps_config_label="audio/Maithili",
                   source_files=source_files or [], expected_source_rows=expected_source_rows,
                   scanned_source_rows=scanned, retained_pairs=len(rows), decisions=dict(counts),
                   retained_hours=sum(float(r["duration_seconds"]) for r in rows) / 3600,
                   speakers=len({r["speaker_id"] for r in rows if r["speaker_id"]}),
                   manifest_sha256=sha256_file(path))
    write_json(path.with_suffix(".summary.json"), summary)
    return path, summary


def validate_manifest(path, *, verify_audio=True):
    path = Path(path).resolve()
    rows = read_csv(path)
    if not rows:
        raise ValueError("Empty manifest")
    if any(c not in rows[0] for c in MANIFEST_COLUMNS):
        raise ValueError("Missing manifest columns")
    ids = [r["pair_id"] for r in rows]
    hashes = [r["audio_sha256"] for r in rows]
    if ids != sorted(ids) or len(set(ids)) != len(ids) or len(set(hashes)) != len(hashes):
        raise ValueError("Manifest must be sorted, with unique IDs and audio hashes")
    for row in rows:
        if not row["transcript"].strip():
            raise ValueError("Empty transcript")
        audio = (path.parent / row["audio_path"]).resolve()
        if not audio.is_relative_to(path.parent):
            raise ValueError("Audio path must remain inside this data folder")
        if not audio.is_file():
            raise FileNotFoundError(audio)
        if verify_audio and sha256_file(audio) != row["audio_sha256"]:
            raise ValueError(f"Audio hash mismatch: {audio}")
    return rows


def validate_complete_baseline(path):
    path = Path(path).resolve()
    rows = validate_manifest(path)
    summary = json.loads(path.with_suffix(".summary.json").read_text(encoding="utf-8"))
    if (path.name != "baseline_pipeline_manifest.csv"
            or summary.get("mode") != "full"
            or not summary.get("complete_pool_scan")
            or not summary.get("usable_as_complete_baseline_manifest")
            or summary.get("scanned_source_rows") != summary.get("expected_source_rows")
            or summary.get("retained_pairs") != len(rows)
            or summary.get("manifest_sha256") != sha256_file(path)):
        raise ValueError("A complete, unchanged prescribed baseline manifest is required")
    return rows


def create_pair_review(manifest_path, *, count=50, seed=20261025, reviewers=2, review_dir=None):
    path = Path(manifest_path).resolve()
    rows = validate_complete_baseline(path)
    if not isinstance(count, int) or count <= 0 or reviewers not in (1, 2):
        raise ValueError("Choose a positive development sample size and one or two native reviewers")
    chosen = random.Random(seed).sample(rows, min(count, len(rows)))
    review_dir = Path(review_dir).resolve() if review_dir else path.parent / "pair_review"
    listeners = ["A", "B"][:reviewers]
    fields = ["pair_id", "transcript", "audio_path", "audio_clean", "words_match",
              "language_maithili", "notes"]
    payload = [{**{k: r[k] for k in fields[:3]}, "audio_clean": "", "words_match": "",
                "language_maithili": "", "notes": ""} for r in chosen]
    for reviewer in listeners:
        target = review_dir / f"reviewer_{reviewer}.csv"
        if target.exists():
            raise FileExistsError(f"Protecting existing listener work: {target}")
    for reviewer in listeners:
        write_csv(review_dir / f"reviewer_{reviewer}.csv", payload, fields)
    write_json(review_dir / "selection.json", dict(manifest_sha256=sha256_file(path),
               seed=seed, count=len(chosen), reviewers=listeners, pair_ids=[r["pair_id"] for r in chosen],
               purpose="internal development sample, NOT the official seeded sample"))
    return review_dir


def _binary(value):
    value = value.strip().casefold()
    if value in {"1", "yes", "y", "true"}:
        return 1
    if value in {"0", "no", "n", "false"}:
        return 0
    raise ValueError("Every judgement must be filled with 1/0 or yes/no; blanks are not failures")


def score_pair_review(manifest_path, *, review_dir=None):
    path = Path(manifest_path).resolve()
    review = Path(review_dir).resolve() if review_dir else path.parent / "pair_review"
    selection = json.loads((review / "selection.json").read_text(encoding="utf-8"))
    if selection["manifest_sha256"] != sha256_file(path):
        raise ValueError("Manifest changed after review sampling")
    original = {r["pair_id"]: r for r in validate_complete_baseline(path)}
    listener_scores = []
    listeners = selection.get("reviewers", ["A", "B"])
    if listeners not in (["A"], ["A", "B"]) or not selection["pair_ids"]:
        raise ValueError("Invalid development review selection")
    sheet_hashes = {}
    for reviewer in listeners:
        rows = read_csv(review / f"reviewer_{reviewer}.csv")
        if len(rows) != len(selection["pair_ids"]) or {r["pair_id"] for r in rows} != set(selection["pair_ids"]):
            raise ValueError("Missing, extra or duplicate reviewed pairs")
        scores = {}
        for r in rows:
            source = original[r["pair_id"]]
            if r["transcript"] != source["transcript"] or r["audio_path"] != source["audio_path"]:
                raise ValueError("Review sheet text/audio was changed")
            votes = [_binary(r[k]) for k in ("audio_clean", "words_match", "language_maithili")]
            scores[r["pair_id"]] = int(all(votes))
        listener_scores.append(scores)
        sheet_hashes[reviewer] = sha256_file(review / f"reviewer_{reviewer}.csv")
    per_pair = [sum(votes[key] for votes in listener_scores) / len(listeners) for key in selection["pair_ids"]]
    result = dict(metric="internal baseline-pair precision", precision=sum(per_pair) / len(per_pair),
                  n_pairs=len(per_pair), native_listeners=len(listeners), denominator=len(per_pair),
                  manifest_sha256=sha256_file(path),
                  selection_sha256=sha256_file(review / "selection.json"),
                  reviewer_sheet_sha256=sheet_hashes,
                  note="Internal development estimate; one reviewer is preliminary. No Week-1 review quota is specified. Official evaluation uses at least two native listeners, its seed and a fixed denominator of 200; missing positions are incorrect.")
    write_json(review / "dev_pair_precision.json", result)
    write_baseline_dev_report(path, review_dir=review)
    return result


def write_baseline_dev_report(manifest_path, *, review_dir):
    """Export automatic dataset statistics and real precision, or an explicit pending value."""
    path = Path(manifest_path).resolve()
    rows = validate_complete_baseline(path)
    summary = json.loads(path.with_suffix(".summary.json").read_text(encoding="utf-8"))
    review = Path(review_dir).resolve()
    selection_path = review / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.exists() else {}
    score_path = review / "dev_pair_precision.json"
    score = json.loads(score_path.read_text(encoding="utf-8")) if score_path.exists() else None
    if score:
        matching = (score.get("manifest_sha256") == sha256_file(path)
                    and score.get("selection_sha256") == sha256_file(selection_path))
        for reviewer in selection.get("reviewers", ["A", "B"]):
            sheet = review / f"reviewer_{reviewer}.csv"
            matching = matching and sheet.exists() and score.get("reviewer_sheet_sha256", {}).get(reviewer) == sha256_file(sheet)
        if not matching:
            score = None  # Edited labels need rescoring, never silently reuse the old result.
    n_pairs = selection.get("count", "")
    n_reviewers = len(selection.get("reviewers", ["A", "B"])) if selection else ""
    precision = score["precision"] if score else ""
    status = "measured_native_review" if score else "pending_native_review_or_rescoring"
    records = []
    for name, value, scope, note in (
        ("source_clips_scanned", summary["scanned_source_rows"], "complete pinned pool", "Dataset statistic, not PS precision"),
        ("retained_unique_pairs", len(rows), "complete baseline", "No subset cap"),
        ("retained_hours", summary["retained_hours"], "complete baseline", "Original-audio duration"),
        ("retained_speakers", summary["speakers"], "complete baseline", "Nonempty source speaker IDs"),
        ("pair_retention_fraction", len(rows) / summary["scanned_source_rows"], "complete pinned pool", "Retained unique pairs / all source clips; not a correctness score"),
    ):
        records.append(dict(metric=name, value=value, status="measured", scope=scope,
                            n_pairs="", native_reviewers="", notes=note))
    records.append(dict(metric="baseline_pair_precision", value=precision, status=status,
                        scope="own development sample", n_pairs=n_pairs, native_reviewers=n_reviewers,
                        notes="Human-judged audio cleanliness, word match and Maithili identity; not official seeded evaluation"))
    columns = ["metric", "value", "status", "scope", "n_pairs", "native_reviewers", "notes"]
    write_csv(path.parent / "baseline_dev_results.csv", records, columns)
    display_precision = f"{precision:.4f}" if score else "PENDING native judgement / rescoring"
    report = f"""# Part 1 prescribed baseline: first development results

Source: `{VAANI_REPO}` at `{VAANI_REVISION}`. Language: Maithili.
Manifest: `{path.name}`. SHA-256: `{summary['manifest_sha256']}`.

## Complete baseline dataset

| Measurement | Value |
|---|---:|
| Source clips scanned | {summary['scanned_source_rows']} |
| Retained unique pairs | {len(rows)} |
| Retained hours | {summary['retained_hours']:.4f} |
| Retained speakers | {summary['speakers']} |

The complete pinned pool was processed using only the prescribed baseline rules. Original audio is retained. No ASR transcription/correction, model training or extra quality filter was used. Dataset counts and retention are statistics, not correctness scores.

## First development precision

- Reviewed sample: {n_pairs or 'not prepared'} pairs, independent of the full training-data population.
- Native reviewers configured: {n_reviewers or 'not prepared'}.
- Precision: **{display_precision}**.
- Review directory: `{review.name}`. Development seed: `{selection.get('seed', 'not prepared')}`.

A native judgement is correct only when the audio is clean, the transcript matches the spoken words and the sentence is Maithili. Accepted spellings and Hindi/English words within otherwise valid Maithili speech are allowed. Precision averages reviewer correctness votes per pair, then averages the pairs. A one-reviewer result is preliminary.

This is a development estimate. No minimum Week-1 review sample/reviewer count is specified in the clarified document; the configured budget is our choice. The later formal evaluation uses its own seed, 200 positions and at least two native listeners. No voice score is produced by this data-only workflow. The report is not an organiser approval of the baseline.
"""
    (path.parent / "baseline_dev_report.md").write_text(report, encoding="utf-8")
    return records


DESCRIPTION = "A speaker speaks in Maithili."


def prepare_audiofolder(manifest_path, run_dir, *, seed=42, diagnostic=False):
    """Train on every pair of the complete prescribed baseline.

    In full-baseline mode, validation is a TRAINING monitor, not held-out data.
    The upstream script expects an evaluation split during codec-cache saving.
    """
    path, run_dir = Path(manifest_path).resolve(), Path(run_dir).resolve()
    rows = validate_complete_baseline(path)
    if len(rows) < 2:
        raise ValueError("Upstream preprocessing requires at least two monitor pairs")
    if diagnostic:
        # Exercise edge cases before processing the full pool. Not a baseline.
        selected = {r["pair_id"]: r for r in (
            min(rows, key=lambda r: float(r["duration_seconds"])),
            max(rows, key=lambda r: float(r["duration_seconds"])),
            max(rows, key=lambda r: len(r["transcript"])), rows[0], rows[-1])}
        train = sorted(selected.values(), key=lambda r: r["pair_id"])
        dev = list(train)
    else:
        train = rows
        dev = random.Random(seed).sample(rows, min(32, len(rows)))
    dev.sort(key=lambda row: row["pair_id"])
    dataset_dir = run_dir / "audiofolder"
    if dataset_dir.exists():
        raise FileExistsError(f"Use a new run directory: {dataset_dir}")
    for split, subset in (("train", train), ("validation", dev)):
        folder = dataset_dir / split
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "metadata.jsonl").open("w", encoding="utf-8") as f:
            for row in subset:
                original = (path.parent / row["audio_path"]).resolve()
                file_name = row["pair_id"] + original.suffix
                (folder / file_name).symlink_to(original)
                f.write(json.dumps(dict(file_name=file_name, text=row["transcript"],
                                       text_description=DESCRIPTION, id=row["pair_id"]), ensure_ascii=False) + "\n")
        write_csv(run_dir / f"{split}_population.csv", subset, MANIFEST_COLUMNS)
    summary = dict(input_manifest=str(path), input_manifest_sha256=sha256_file(path), seed=seed,
                   dev_fraction_by_speaker=None,
                   train_pairs=len(train), dev_pairs=len(dev),
                   train_speakers=len({r["speaker_id"] for r in train}),
                   dev_speakers=len({r["speaker_id"] for r in dev}),
                   description=DESCRIPTION,
                   max_duration_seconds=math.ceil(max(float(r["duration_seconds"]) for r in rows)) + 1,
                   training_population="diagnostic edge-case subset; NOT a baseline" if diagnostic else "entire prescribed baseline manifest",
                   evaluation_split="training monitor: overlaps training, NOT held-out",
                   purpose="technical smoke test; not a baseline or development score" if diagnostic else "baseline-data TTS control; use separate unseen text for listening",
                   full_baseline_data=not diagnostic,
                   diagnostic_only=diagnostic,
                   not_full_formal_voice_gain_baseline=True,
                   voice_gain_note="TTS stage only. Connect to the identical Part 2 backend/enrollment procedure for the PS voice-gain comparison.")
    write_json(run_dir / "data_recipe.json", summary)
    return dataset_dir, summary


def load_training_audiofolder(dataset_dir, *, split=None, sampling_rate=None):
    """Read our metadata explicitly and build an Audio column from original paths.

    Folder auto-discovery can select the JSON loader when audio files are symlinks.
    Avoid discovery entirely; casting an existing path column to Audio is the
    documented datasets API. This neither copies nor rewrites source recordings.
    """
    from datasets import Audio, Dataset, DatasetDict

    root = Path(dataset_dir).resolve()
    splits = ("train", "validation") if split is None else (split,)
    if any(name not in ("train", "validation") for name in splits):
        raise ValueError("Expected train or validation split")
    result = {}
    for name in splits:
        folder = root / name
        columns = {key: [] for key in ("audio", "text", "text_description", "id")}
        with (folder / "metadata.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                file_name = row["file_name"]
                if not isinstance(file_name, str) or Path(file_name).name != file_name:
                    raise ValueError("Audio metadata must reference a file in its split folder")
                audio = (folder / file_name).resolve(strict=True)
                if not audio.is_file():
                    raise ValueError(f"Missing audio file: {audio}")
                columns["audio"].append(str(audio))
                for key in ("text", "text_description", "id"):
                    if not isinstance(row[key], str) or not row[key].strip():
                        raise ValueError(f"Missing {key} in audio metadata")
                    columns[key].append(row[key])
        if not columns["id"] or len(set(columns["id"])) != len(columns["id"]):
            raise ValueError("Empty or duplicate audio metadata IDs")
        result[name] = Dataset.from_dict(columns).cast_column("audio", Audio(sampling_rate=sampling_rate))
    return DatasetDict(result) if split is None else result[split]


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def score_tts_review(run_dir):
    """Native exact-match intelligibility plus raw CER, not official CMOS/voice identity."""
    run_dir = Path(run_dir)
    key = read_csv(run_dir / "tts_review" / "private_key.csv")
    originals = {r["sample_id"]: r for r in key}
    for row in key:
        audio = run_dir / "tts_review" / row["audio_path"]
        if sha256_file(audio) != row["audio_sha256"]:
            raise ValueError("Listening audio changed after review preparation")
    reviews = []
    for listener in ("A", "B"):
        entries = read_csv(run_dir / "tts_review" / f"reviewer_{listener}.csv")
        if len(entries) != len(originals) or {r["sample_id"] for r in entries} != set(originals):
            raise ValueError("TTS review has missing, extra or duplicate samples")
        scores = {}
        for row in entries:
            if row["audio_path"] != originals[row["sample_id"]]["audio_path"]:
                raise ValueError("Review audio path was changed")
            # A listener enters exactly what they heard BEFORE seeing the reference.
            # Use [UNINTELLIGIBLE] for no recoverable words, not a blank cell.
            heard = row["heard_transcript"].strip()
            if not heard:
                raise ValueError("Fill every heard_transcript, including [UNINTELLIGIBLE] when needed")
            reference = originals[row["sample_id"]]["reference_text"]
            acoustic = [_binary(row[k]) for k in ("intelligible", "natural")]
            if heard == "[UNINTELLIGIBLE]" and acoustic[0]:
                raise ValueError("An unintelligible transcript cannot also be labelled intelligible")
            heard = "" if heard == "[UNINTELLIGIBLE]" else heard
            ref = " ".join(reference.split())
            hyp = " ".join(heard.split())
            scores[row["sample_id"]] = dict(errors=edit_distance(ref, hyp), characters=len(ref),
                                            exact=int(ref == hyp), intelligible=acoustic[0], natural=acoustic[1])
        reviews.append(scores)
    result = {}
    for system in sorted({r["system"] for r in key}):
        ids = [r["sample_id"] for r in key if r["system"] == system]
        values = [reviews[l][sample] for l in range(2) for sample in ids]
        result[system] = dict(sentences=len(ids), native_listeners=2,
                             length_capped_items=sum(str(originals[s].get("length_cap_detected", "")).lower() in ("true", "1") for s in ids),
                             raw_native_transcription_CER=sum(v["errors"] for v in values) / sum(v["characters"] for v in values),
                             exact_transcript_rate=sum(v["exact"] for v in values) / len(values),
                             intelligible_rate=sum(v["intelligible"] for v in values) / len(values),
                             natural_rate=sum(v["natural"] for v in values) / len(values))
    report = dict(results=result, note="Internal raw CER (whitespace collapsed only), plus binary native ratings. All items, including flagged capped outputs, are retained. Not official CMOS, speaker-identity or PS voice points. Spelling variants can increase raw CER.")
    write_json(run_dir / "tts_review" / "dev_tts_scores.json", report)
    return report


def prepare_generation_resume(target, settings, run_dir):
    """Resume only hash-verified outputs made with identical generation settings."""
    target, run_dir = Path(target).resolve(), Path(run_dir).resolve()
    settings_path = target / "generation_settings.json"
    if settings_path.exists():
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("Generation inputs/model/settings changed; choose a new output system")
    else:
        if target.exists() and any(target.iterdir()):
            raise ValueError("Existing generation folder has no verifiable settings; preserve it and choose a new system")
        target.mkdir(parents=True, exist_ok=True)
        write_json(settings_path, settings)
    progress = target / "progress.csv"
    records = read_csv(progress) if progress.exists() else []
    ids = [row["sentence_id"] for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sentence IDs in generation progress")
    for row in records:
        audio = (run_dir / row["audio_path"]).resolve()
        if not audio.is_relative_to(target) or sha256_file(audio) != row["audio_sha256"]:
            raise ValueError("Generated audio is missing, moved or changed; inspect before resuming")
    return records


def save_generation_progress(target, records, columns):
    target = Path(target)
    temporary = target / "progress.csv.partial"
    write_csv(temporary, records, columns)
    temporary.replace(target / "progress.csv")


def make_training_config(run_dir, dataset_dir, model_dir, description_tokenizer_dir,
                         data_recipe, *, max_steps=100, learning_rate=1e-5,
                         accumulation_steps=8, seed=42, dtype="bfloat16"):
    """Arguments accepted by the pinned upstream Parler-TTS training script."""
    run_dir = Path(run_dir).resolve()
    return dict(
        model_name_or_path=str(Path(model_dir).resolve()),
        feature_extractor_name=str(Path(model_dir).resolve()),
        prompt_tokenizer_name=str(Path(model_dir).resolve()),
        description_tokenizer_name=str(Path(description_tokenizer_dir).resolve()),
        # Native Transformers DAC selects quantizers, not EnCodec bandwidth.
        bandwidth=None,
        train_dataset_name=str(Path(dataset_dir).resolve()),
        train_dataset_config_name="default", train_split_name="train",
        eval_dataset_name=str(Path(dataset_dir).resolve()),
        eval_dataset_config_name="default", eval_split_name="validation",
        target_audio_column_name="audio", description_column_name="text_description",
        prompt_column_name="text", id_column_name="id",
        output_dir=str(run_dir / "model"),
        save_to_disk=str(run_dir / "encoded_dataset"),
        temporary_save_to_disk=str(run_dir / "codec_cache"),
        overwrite_output_dir=False, push_to_hub=False, report_to=[],
        do_train=True, do_eval=True, predict_with_generate=False,
        compute_clap_similarity_metric=False, compute_noise_level_metric=False,
        max_duration_in_seconds=data_recipe["max_duration_seconds"],
        min_duration_in_seconds=0.0, max_text_length=1000,
        preprocessing_num_workers=1, dataloader_num_workers=0,
        eval_dataloader_num_workers=0, audio_encoder_per_device_batch_size=1,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=accumulation_steps,
        gradient_checkpointing=True, freeze_text_encoder=True,
        max_steps=max_steps, learning_rate=learning_rate,
        lr_scheduler_type="constant_with_warmup", warmup_steps=min(10, max_steps // 10),
        weight_decay=0.01, logging_steps=10, eval_steps=max_steps,
        save_steps=max_steps, save_total_limit=2, save_codec_steps=100,
        dtype=dtype, bf16=(dtype == "bfloat16"), fp16=(dtype == "float16"),
        attn_implementation="eager", seed=seed, data_seed=seed,
        group_by_length=False, torch_compile=False,
    )


def run_logged(command, log_path, *, cwd=None, extra_env=None):
    """Stream subprocess output, propagate failure, and record actual elapsed time."""
    import os
    import subprocess
    import time

    env = dict(os.environ)
    env.update(HF_HUB_DISABLE_TELEMETRY="1", WANDB_DISABLED="true", TOKENIZERS_PARALLELISM="false")
    env.update(extra_env or {})
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    # Never print the environment: it may contain HF_TOKEN.
    with log_path.open("a", encoding="utf-8") as log:
        child = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        try:
            for line in child.stdout:
                log.write(line)
                log.flush()
                print(line.rstrip(), flush=True)
            code = child.wait()
        except BaseException:
            child.terminate()
            child.wait()
            raise
    elapsed = time.perf_counter() - started
    timing_path = log_path.with_suffix(".timing.json")
    previous = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
    invocations = previous.get("invocations", [])
    invocations.append(dict(elapsed_seconds=elapsed, exit_code=code))
    total_seconds = sum(item["elapsed_seconds"] for item in invocations)
    write_json(timing_path, dict(invocations=invocations, total_elapsed_seconds=total_seconds,
               single_visible_gpu_wall_hours=total_seconds / 3600,
               note="Includes failed/retried invocations. Wall time with one visible GPU, not measured GPU busy time."))
    if code:
        raise RuntimeError(f"Command failed ({code}); inspect {log_path}")
    return elapsed


def create_tts_review(run_dir, *, seed=42, systems=None):
    """Copy pre/post outputs under random IDs; keep the answer key separate."""
    import shutil

    run_dir = Path(run_dir).resolve()
    folder = run_dir / "tts_review"
    if folder.exists():
        raise FileExistsError(f"Protecting existing listener work: {folder}")
    systems = systems or ("public_starting_checkpoint", "dev_finetuned_baseline_data")
    if not systems or len(set(systems)) != len(systems):
        raise ValueError("Provide distinct system names")
    samples = []
    for system in systems:
        samples.extend(read_csv(run_dir / "samples" / system / "samples.csv"))
    if any(str(r.get("diagnostic_only", "")).lower() in ("true", "1") for r in samples):
        raise ValueError("Diagnostic audio cannot enter development quality scoring")
    # Ensure an exactly matched sentence set, with no failed/skipped generations.
    sets = [{r["sentence_id"] for r in samples if r["system"] == system} for system in systems]
    if not sets[0] or any(s != sets[0] for s in sets[1:]):
        raise ValueError("System sample sets do not match")
    random.Random(seed).shuffle(samples)
    (folder / "audio").mkdir(parents=True)
    key, sheet = [], []
    for index, row in enumerate(samples):
        sample_id = f"sample_{index + 1:04d}"
        source = Path(row["audio_path"])
        if not source.is_absolute():
            source = run_dir / source
        relative = f"audio/{sample_id}.wav"
        shutil.copyfile(source, folder / relative)
        key.append(dict(sample_id=sample_id, system=row["system"], sentence_id=row["sentence_id"],
                        reference_text=row["reference_text"], audio_path=relative,
                        audio_sha256=sha256_file(folder / relative),
                        length_cap_detected=row.get("length_cap_detected", False)))
        sheet.append(dict(sample_id=sample_id, audio_path=relative, heard_transcript="",
                          intelligible="", natural="", notes=""))
    write_csv(folder / "private_key.csv", key,
              ["sample_id", "system", "sentence_id", "reference_text", "audio_path", "audio_sha256", "length_cap_detected"])
    for listener in ("A", "B"):
        write_csv(folder / f"reviewer_{listener}.csv", sheet,
                  ["sample_id", "audio_path", "heard_transcript", "intelligible", "natural", "notes"])
    return folder
