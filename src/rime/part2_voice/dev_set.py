"""Part 2 internal development set: recording sheets, validation and manifest build.

Layout expected under the audio directory:

    <audio_dir>/<speaker_id>/enrollment.wav
    <audio_dir>/<speaker_id>/<sentence_id>.wav     e.g. dev_hi/ta_01.wav

One manifest row per (speaker, reference sentence): 3 speakers x 2 languages x 10
sentences = 60 items. A build with any validation error writes nothing.
"""
from __future__ import annotations

import csv
import hashlib
import json
import wave
from dataclasses import dataclass
from pathlib import Path

MANIFEST_COLUMNS = [
    "item_id", "speaker_id", "enrollment_language", "enrollment_path", "enrollment_sha256",
    "target_language", "sentence_id", "text", "reference_path", "reference_sha256",
    "reference_seconds",
]


@dataclass(frozen=True)
class WavInfo:
    channels: int
    sample_rate: int
    bits: int
    seconds: float


def load_config(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_wav(path: Path) -> WavInfo:
    with wave.open(str(path), "rb") as w:
        frames, rate = w.getnframes(), w.getframerate()
        return WavInfo(w.getnchannels(), rate, w.getsampwidth() * 8, frames / rate if rate else 0.0)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def expected_files(config: dict) -> dict[str, list[str]]:
    """speaker_id -> expected wav file names (enrollment first)."""
    out = {}
    for spk, spec in config["speakers"].items():
        names = ["enrollment.wav"]
        for lang in spec["reference_languages"]:
            names += [f"{sid}.wav" for sid in config["sentences"][lang]]
        out[spk] = names
    return out


def recording_sheets(config: dict) -> dict[str, str]:
    """speaker_id -> plain-text sheet to read during recording."""
    sheets = {}
    spec_audio = config["audio_spec"]
    lo, hi = spec_audio["enrollment_seconds"]
    for spk, spec in config["speakers"].items():
        lines = [
            f"Part 2 dev set {config['version']} — speaker {spk}",
            f"Record mono WAV, {spec_audio['min_sample_rate']} Hz or higher, {spec_audio['min_bits_per_sample']}-bit or higher.",
            "Quiet room, no music or other voices, one speaker. Save each file under the exact name shown.",
            "",
            f"[enrollment.wav] {lo:g}-{hi:g} seconds of natural speech in '{spec['enrollment_language']}'. "
            "Read this text or speak freely on the same topic:",
            config["enrollment_scripts"][spec["enrollment_language"]],
            "",
        ]
        for lang in spec["reference_languages"]:
            lines.append(f"Reference sentences in '{lang}':")
            for sid, text in config["sentences"][lang].items():
                lines.append(f"[{sid}.wav] {text}")
            lines.append("")
        sheets[spk] = "\n".join(lines)
    return sheets


def validate(config: dict, audio_dir: Path) -> tuple[list[str], dict[str, WavInfo]]:
    """Return (errors, info by relative path). Empty errors means the set is complete."""
    audio_dir = Path(audio_dir)
    spec = config["audio_spec"]
    errors: list[str] = []
    infos: dict[str, WavInfo] = {}
    for spk, names in expected_files(config).items():
        spk_dir = audio_dir / spk
        if not spk_dir.is_dir():
            errors.append(f"{spk}: speaker folder missing")
            continue
        present = {p.name for p in spk_dir.glob("*.wav")}
        for extra in sorted(present - set(names)):
            errors.append(f"{spk}/{extra}: unexpected file (check the name)")
        for name in names:
            rel = f"{spk}/{name}"
            path = spk_dir / name
            if not path.exists():
                errors.append(f"{rel}: missing")
                continue
            try:
                info = read_wav(path)
            except (wave.Error, EOFError) as exc:
                errors.append(f"{rel}: not a readable PCM WAV ({exc})")
                continue
            infos[rel] = info
            if info.channels != spec["channels"]:
                errors.append(f"{rel}: {info.channels} channels, needs mono")
            if info.sample_rate < spec["min_sample_rate"]:
                errors.append(f"{rel}: {info.sample_rate} Hz, needs >= {spec['min_sample_rate']}")
            if info.bits < spec["min_bits_per_sample"]:
                errors.append(f"{rel}: {info.bits}-bit, needs >= {spec['min_bits_per_sample']}")
            lo, hi = spec["enrollment_seconds"] if name == "enrollment.wav" else spec["reference_seconds"]
            if not lo <= info.seconds <= hi:
                errors.append(f"{rel}: {info.seconds:.2f} s, needs {lo:g}-{hi:g} s")
    return errors, infos


def build_manifest(config: dict, audio_dir: Path) -> list[dict]:
    """Validate, then return manifest rows sorted by item_id. Raises ValueError on any error."""
    audio_dir = Path(audio_dir)
    errors, infos = validate(config, audio_dir)
    if errors:
        raise ValueError("dev set incomplete:\n" + "\n".join(errors))
    rows = []
    for spk, spec in config["speakers"].items():
        enr_rel = f"{spk}/enrollment.wav"
        enr_hash = sha256(audio_dir / enr_rel)
        for lang in spec["reference_languages"]:
            for sid, text in config["sentences"][lang].items():
                ref_rel = f"{spk}/{sid}.wav"
                rows.append({
                    "item_id": f"{spk}/{sid}",
                    "speaker_id": spk,
                    "enrollment_language": spec["enrollment_language"],
                    "enrollment_path": enr_rel,
                    "enrollment_sha256": enr_hash,
                    "target_language": lang,
                    "sentence_id": sid,
                    "text": text,
                    "reference_path": ref_rel,
                    "reference_sha256": sha256(audio_dir / ref_rel),
                    "reference_seconds": f"{infos[ref_rel].seconds:.3f}",
                })
    return sorted(rows, key=lambda r: r["item_id"])


def write_manifest(rows: list[dict], out_dir: Path, config: dict, audio_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    report = {
        "version": config["version"],
        "items": len(rows),
        "speakers": sorted({r["speaker_id"] for r in rows}),
        "items_per_target_language": {
            lang: sum(r["target_language"] == lang for r in rows) for lang in ("hi", "ta", "en")
        },
        "manifest_sha256": sha256(manifest),
        "audio_dir_name": Path(audio_dir).name,
    }
    (out_dir / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
