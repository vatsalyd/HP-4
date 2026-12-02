"""Part 4 manifest and score-file contracts.

The official scorer covers Hindi and Tamil.  ``hinglish`` is accepted as an
explicit team-directed development extension; it does not change the official
Hindi/Tamil contributed-set counts.
"""

from __future__ import annotations

import csv
import math
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


MANIFEST_FIELDS = (
    "clip_id",
    "audio_path",
    "language",
    "text",
    "reference_audio_path",
    "target_word",
    "contrast",
)
SCORE_FIELDS = ("clip_id", "criterion", "score", "predicted_word")
DIAGNOSTIC_FIELDS = ("clip_id", "criterion", "status", "detail")
CRITERIA = ("naturalness", "pronunciation", "speaker_similarity")
_LANGUAGES = {
    "hi": "hi",
    "hindi": "hi",
    "hinglish": "hinglish",
    "ta": "ta",
    "tamil": "ta",
}


@dataclass(frozen=True)
class ClipInput:
    clip_id: str
    audio_path: Path
    language: str
    text: str
    reference_audio_path: Path | None
    target_word: str
    contrast: str

    @property
    def is_minimal_pair(self) -> bool:
        return bool(self.target_word)


def _resolve_path(value: str, manifest_dir: Path, allowed_roots: Iterable[Path]) -> Path:
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = manifest_dir / candidate
    resolved = candidate.resolve(strict=False)
    roots = tuple(Path(root).resolve() for root in allowed_roots)
    if roots and not any(resolved.is_relative_to(root) for root in roots):
        raise ValueError(f"input path escapes allowed input roots: {value!r}")
    if any(part.casefold() == "answers" for part in resolved.parts):
        raise ValueError(f"answer-side data cannot be an evaluator input: {value!r}")
    if not resolved.is_file():
        raise ValueError(f"input file does not exist: {resolved}")
    return resolved


def read_manifest(
    manifest_path: str | Path,
    *,
    allowed_roots: Iterable[str | Path] | None = None,
    require_reference: bool = True,
) -> list[ClipInput]:
    """Read and validate a Part 4 manifest without opening or changing audio.

    Relative file paths are resolved from the manifest's directory. Additional
    roots can be declared for public development corpora kept outside the repo.
    """
    path = Path(manifest_path).resolve()
    if not path.is_file():
        raise ValueError(f"manifest does not exist: {path}")
    roots = tuple(Path(root) for root in (allowed_roots or (path.parent,)))
    rows: list[ClipInput] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        missing = [field for field in MANIFEST_FIELDS if field not in fields]
        if missing:
            raise ValueError(f"manifest missing columns: {', '.join(missing)}")
        for line_number, raw in enumerate(reader, start=2):
            clip_id = (raw.get("clip_id") or "").strip()
            if not clip_id:
                raise ValueError(f"row {line_number}: clip_id is empty")
            if clip_id in seen:
                raise ValueError(f"row {line_number}: duplicate clip_id {clip_id!r}")
            seen.add(clip_id)

            lang_raw = unicodedata.normalize("NFC", (raw.get("language") or "").strip()).casefold()
            language = _LANGUAGES.get(lang_raw)
            if language is None:
                raise ValueError(
                    f"row {line_number}: unsupported language {raw.get('language')!r}; "
                    "expected Hindi, Tamil, or the Hinglish development extension"
                )
            text = unicodedata.normalize("NFC", (raw.get("text") or "").strip())
            if not text:
                raise ValueError(f"row {line_number}: intended text is empty")
            audio_value = (raw.get("audio_path") or "").strip()
            if not audio_value:
                raise ValueError(f"row {line_number}: audio_path is empty")
            audio_path = _resolve_path(audio_value, path.parent, roots)

            reference_value = (raw.get("reference_audio_path") or "").strip()
            reference_path = None
            if reference_value:
                reference_path = _resolve_path(reference_value, path.parent, roots)
            elif require_reference:
                raise ValueError(f"row {line_number}: reference_audio_path is required for speaker scoring")

            target = unicodedata.normalize("NFC", (raw.get("target_word") or "").strip())
            contrast = unicodedata.normalize("NFC", (raw.get("contrast") or "").strip())
            if bool(target) != bool(contrast):
                raise ValueError(f"row {line_number}: target_word and contrast must both be set or both be empty")
            if target and target.casefold() == contrast.casefold():
                raise ValueError(f"row {line_number}: minimal-pair words must be different")
            rows.append(
                ClipInput(
                    clip_id=clip_id,
                    audio_path=audio_path,
                    language=language,
                    text=text,
                    reference_audio_path=reference_path,
                    target_word=target,
                    contrast=contrast,
                )
            )
    if not rows:
        raise ValueError("manifest contains no clips")
    return rows


def validate_score_rows(
    clips: Iterable[ClipInput], rows: Iterable[dict[str, str | float | None]]
) -> None:
    """Require three criterion rows per clip and finite scores where computable.

    Speaker similarity is unavailable when the manifest has no reference. Keep
    that row with a blank score rather than fabricating a numeric value.
    """
    expected = {clip.clip_id: clip for clip in clips}
    seen: set[tuple[str, str]] = set()
    for row in rows:
        clip_id = str(row.get("clip_id", ""))
        criterion = str(row.get("criterion", ""))
        if clip_id not in expected:
            raise ValueError(f"score row refers to unknown clip_id {clip_id!r}")
        if criterion not in CRITERIA:
            raise ValueError(f"invalid criterion {criterion!r}")
        key = (clip_id, criterion)
        if key in seen:
            raise ValueError(f"duplicate score row for {key}")
        seen.add(key)
        raw_score = row.get("score", "")
        score_missing = raw_score is None or (isinstance(raw_score, str) and not raw_score.strip())
        clip = expected[clip_id]
        if criterion == "speaker_similarity" and clip.reference_audio_path is None:
            if not score_missing:
                raise ValueError(f"speaker_similarity score must be blank without a reference for {clip_id!r}")
        else:
            try:
                score = float(raw_score)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"missing or nonnumeric score for {key}") from exc
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(f"score outside finite [0, 1] range for {key}: {score}")
        predicted = str(row.get("predicted_word", "")).strip()
        clip = expected[clip_id]
        if clip.is_minimal_pair and predicted not in (clip.target_word, clip.contrast, "unclear"):
            raise ValueError(f"invalid predicted_word for {key}: {predicted!r}")
        if not clip.is_minimal_pair and predicted:
            raise ValueError(f"predicted_word must be empty for non-minimal-pair clip {clip_id!r}")
    required = {(clip_id, criterion) for clip_id in expected for criterion in CRITERIA}
    missing = required - seen
    if missing:
        raise ValueError(f"missing score rows: {sorted(missing)}")


def write_score_csv(
    path: str | Path,
    clips: Iterable[ClipInput],
    rows: Iterable[dict[str, str | float | None]],
) -> None:
    """Write a validated official-shape score file atomically."""
    import os
    import tempfile

    row_list = list(rows)
    validate_score_rows(clips, row_list)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=SCORE_FIELDS, extrasaction="raise")
            writer.writeheader()
            for row in row_list:
                writer.writerow(
                    {
                        "clip_id": row["clip_id"],
                        "criterion": row["criterion"],
                        "score": "" if row.get("score") in (None, "") else f"{float(row['score']):.8f}",
                        "predicted_word": row.get("predicted_word", ""),
                    }
                )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            Path(tmp_name).unlink()
        except FileNotFoundError:
            pass
        raise


def write_score_diagnostics(path: str | Path, rows: Iterable[dict[str, str]]) -> None:
    """Write per-criterion availability diagnostics beside the score CSV."""
    import os
    import tempfile

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=DIAGNOSTIC_FIELDS, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            Path(tmp_name).unlink()
        except FileNotFoundError:
            pass
        raise
