"""Evaluation-only DeEAR delivery diagnostics for a Part 4 manifest.

Writes its own CSV. It never adds a criterion to, or writes over, the evaluator
score file. DeEAR did not agree with listener ratings in our check
(EXP-P4-DEEAR-03), so every row carries that validation status.

Offline only: the DeEAR code and weights are read from --deear-dir and checked
against the hashes in the config before they are loaded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from rime.part4_evaluator.contracts import ClipInput, read_manifest  # noqa: E402


DEFAULT_CONFIG = ROOT / "configs" / "part4_evaluator" / "delivery_deear.json"
SCORE_KEYS = ("deear_arousal", "deear_prosody", "deear_nature", "deear_expressive")
FIELDS = (
    "clip_id", "language", "duration_s", "truncated", *SCORE_KEYS,
    "status", "detail", "validation_status",
)
RESERVED_NAMES = ("score.csv", "scores.csv")


def check_output_path(output: Path, manifest: Path) -> None:
    """Refuse any target that is, or looks like, an input or an evaluator score file."""
    if output.name.casefold() in RESERVED_NAMES:
        raise ValueError(f"delivery results must not be written to {output.name}")
    if output.resolve() == manifest.resolve():
        raise ValueError("output must differ from the manifest")
    if output.exists():
        with output.open("r", encoding="utf-8-sig", newline="") as stream:
            header = tuple(next(csv.reader(stream), ()))
        if header != FIELDS:
            raise ValueError(f"refusing to overwrite a file that is not a delivery report: {output}")


def verify_assets(deear_dir: Path, expected: dict[str, str]) -> None:
    for relative, digest in expected.items():
        path = deear_dir / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing DeEAR file: {path}")
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                hasher.update(block)
        if hasher.hexdigest() != digest:
            raise ValueError(f"DeEAR file does not match the pinned hash: {relative}")


def score_clips(
    clips: list[ClipInput],
    scorer: Callable[[Path], dict[str, Any]],
    validation_status: str,
) -> list[dict[str, Any]]:
    """One row per clip. A failed clip keeps blank scores and records why."""
    rows = []
    for clip in clips:
        row: dict[str, Any] = {field: "" for field in FIELDS}
        row.update(clip_id=clip.clip_id, language=clip.language, validation_status=validation_status)
        try:
            result = scorer(clip.audio_path)
            values = {key: float(result[key]) for key in SCORE_KEYS}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError("non-finite DeEAR output")
            row.update(values)
            row.update(duration_s=result["duration_s"], truncated=result["truncated"], status="scored")
        except Exception as error:
            row.update(status="failed", detail=f"{type(error).__name__}: {error}"[:300])
        rows.append(row)
    return rows


def write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_name, path)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def load_deear(deear_dir: Path, device: str, max_duration_s: float) -> Callable[[Path], dict[str, Any]]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(deear_dir))
    import numpy as np
    import pandas as pd
    import soundfile as sf
    import torch
    import torchaudio
    import xgboost as xgb
    from transformers import Wav2Vec2FeatureExtractor

    import inference as deear
    from score_part4 import _load_wave

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    base = deear_dir / "models" / "DeEAR_Base"
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(base)
    model = deear.ParallelExpressivenessModel.from_pretrained(base).to(device).eval()
    booster = xgb.Booster()
    booster.load_model(str(deear_dir / "models" / "XGBoost" / "xgboost_model.json"))
    limit = int(max_duration_s * 16000)

    def scorer(path: Path) -> dict[str, Any]:
        wave = _load_wave(path, sf, np, torch, torchaudio)
        duration = wave.numel() / 16000
        batch = extractor(wave[:limit].numpy(), sampling_rate=16000, return_tensors="pt")
        mask = batch.get("attention_mask")
        with torch.inference_mode():
            out = model(
                input_values=batch["input_values"].to(device),
                attention_mask=None if mask is None else mask.to(device),
            )
        heads = [float(out[key][0]) for key in ("s_arousal", "s_prosody", "s_nature")]
        frame = pd.DataFrame([heads], columns=["score_arousal", "score_prosody", "score_nature"])
        expressive = float(booster.predict(xgb.DMatrix(frame))[0])
        return {
            **dict(zip(SCORE_KEYS, [*heads, expressive])),
            "duration_s": round(duration, 2),
            "truncated": wave.numel() > limit,
        }

    return scorer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Delivery report CSV (not the score file)")
    parser.add_argument("--deear-dir", required=True, type=Path, help="Folder holding inference.py and models/")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--allowed-root", action="append", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)

    check_output_path(args.output, args.manifest)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    clips = read_manifest(args.manifest, allowed_roots=args.allowed_root, require_reference=False)
    verify_assets(args.deear_dir.resolve(), config["sha256"])
    scorer = load_deear(args.deear_dir.resolve(), args.device, config["max_duration_s"])
    rows = score_clips(clips, scorer, config["validation_status"])
    write_report(args.output, rows)
    failed = sum(row["status"] != "scored" for row in rows)
    print(f"delivery report: {len(rows) - failed} scored, {failed} failed -> {args.output}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
