"""Part 2 development set from open (ungated) Hugging Face datasets.

Sources are Parquet files with WAV bytes embedded. Three steps keep downloads
small and the result deterministic:

  1. scan   : read only the cheap columns (text, speaker, audio.path) of every file;
  2. fetch  : choose candidate speakers + pool clips by hash order, read only the
              row groups that contain them, decode WAV with the standard library;
  3. build  : plan speakers / enrollment / held-out / reference pool on the
              fetched rows and write everything atomically.

`plan`, `build`, `choose_fetch`, `rows_from_columns` and `decode_wav` are pure and
tested offline. `scan_source`, `fetch_rows` and `resolve_revision` touch the network.

Metadata row: {"row_id", "source", "file", "group", "speaker", "gender", "text",
               "pool_only", "seconds" (after fetch)}
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import wave
from math import gcd
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

LANGS = ("hi", "ta", "en")
AudioLoader = Callable[[str, set[str]], dict[str, np.ndarray]]


def load_config(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def n_speakers(config: dict, lang: str) -> int:
    n = config["speakers_per_language"]
    return int(n[lang] if isinstance(n, dict) else n)


def rank_key(seed: int, *parts: str) -> int:
    """Deterministic order without a random library (Appendix A style)."""
    return int(hashlib.sha256("|".join([str(seed), *parts]).encode("utf-8")).hexdigest(), 16)


def norm_gender(value) -> str:
    v = str(value or "").strip().lower()
    return "f" if v.startswith("f") else "m" if v.startswith("m") else "u"


def to_mono(audio) -> np.ndarray:
    a = np.asarray(audio, dtype=np.float32)
    return a.mean(axis=1) if a.ndim == 2 else a


# ---------------------------------------------------------------- source parsing (pure)
def speaker_of(src: dict, path: str, values: dict, file_idx: int, row_index: int,
               file_name: str = "") -> str | None:
    """Namespaced speaker id, or None when the row should be skipped."""
    rule = src["speaker"]
    if rule["from"] == "path":
        m = re.match(rule["regex"], path or "")
        return f"{src['key']}:{m.group(1)}" if m else None
    if rule["from"] == "column":
        v = values.get(rule["column"])
        if v in (None, ""):
            return None
        folder = file_name.split("/", 1)[0] + "/" if rule.get("with_folder") and "/" in file_name else ""
        return f"{src['key']}:{folder}{v}"
    if rule["from"] == "row":  # no speaker labels: every row is its own (pool-only) speaker
        return f"{src['key']}:row{file_idx}.{row_index}"
    raise ValueError(f"unknown speaker rule {rule!r}")


def gender_of(src: dict, speaker: str, file_name: str, values: dict) -> str:
    rule = src.get("gender", {"from": "none"})
    if rule["from"] == "speaker_suffix":
        token = speaker.split(":", 1)[1]
        return "f" if token.endswith("female") else "m" if token.endswith("male") else "u"
    if rule["from"] == "file_prefix":
        return next((g for prefix, g in rule["map"].items() if file_name.startswith(prefix)), "u")
    if rule["from"] == "column":
        return norm_gender(rule.get("map", {}).get(str(values.get(rule["column"])), values.get(rule["column"])))
    return "u"


def rows_from_columns(src: dict, file_idx: int, file_name: str, columns: dict[str, list],
                      group_sizes: list[int]) -> list[dict]:
    """Metadata rows for one Parquet file from its cheap columns (audio.path included)."""
    paths = columns["audio.path"]
    group_of = [g for g, size in enumerate(group_sizes) for _ in range(size)]
    out = []
    for i, path in enumerate(paths):
        values = {k: v[i] for k, v in columns.items()}
        spk = speaker_of(src, path, values, file_idx, i, file_name)
        text = str(values.get(src["text_column"]) or "").strip()
        if spk is None or not text:
            continue
        out.append({"row_id": f"{src['key']}:{file_idx}:{i}", "source": src["repo"], "file": file_name,
                    "group": group_of[i], "index": i, "speaker": spk,
                    "gender": gender_of(src, spk, file_name, values), "text": text,
                    "pool_only": bool(src.get("pool_only"))})
    return out


def _parse_riff(data: bytes) -> tuple[int, int, int, int, bytes]:
    """(format tag, channels, rate, bytes per sample, raw frames). Handles PCM (1),
    IEEE float (3) and WAVE_FORMAT_EXTENSIBLE (0xFFFE) wrapping either."""
    import struct  # noqa: PLC0415

    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    pos, fmt, raw = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            tag, ch, rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE and len(body) >= 26:
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = (tag, ch, rate, bits // 8)
        elif cid == b"data":
            raw = body
        pos += 8 + size + (size & 1)
    if fmt is None or raw is None:
        raise ValueError("WAV without fmt or data chunk")
    if fmt[0] not in (1, 3):
        raise ValueError(f"unsupported WAV format tag {fmt[0]}")
    return (*fmt, raw)


def decode_wav(data: bytes, sample_rate: int) -> tuple[np.ndarray, float]:
    """PCM or IEEE-float WAV bytes -> (mono float32 at sample_rate, native duration in seconds)."""
    fmt, ch, rate, width, raw = _parse_riff(data)
    n = len(raw) // (width * ch)
    raw = raw[:n * width * ch]
    if fmt == 3:
        if width not in (4, 8):
            raise ValueError(f"unsupported float WAV width {width}")
        a = np.frombuffer(raw, dtype="<f4" if width == 4 else "<f8").astype(np.float32)
    elif width == 1:
        a = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        a = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        a = ((b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
             << 8 >> 8).astype(np.float32) / 8388608.0
    else:
        raise ValueError(f"unsupported WAV sample width {width}")
    a = a.reshape(-1, ch).mean(axis=1) if ch > 1 else a
    if rate != sample_rate:
        from scipy.signal import resample_poly  # noqa: PLC0415
        g = gcd(rate, sample_rate)
        a = resample_poly(a, sample_rate // g, rate // g).astype(np.float32)
    return a, n / rate


def choose_fetch(rows: list[dict], config: dict, lang: str) -> set[str]:
    """Row ids worth downloading for one language: the first rows (file order) of the
    top hash-ranked candidate speakers per gender, plus enough pool clips."""
    seed, fetch = config["seed"], config["fetch"]
    by_spk: dict[str, list[dict]] = {}
    for r in sorted(rows, key=lambda r: (r["row_id"].rsplit(":", 2)[0], r["file"], r["index"])):
        by_spk.setdefault(r["speaker"], []).append(r)
    min_rows = config["held_out_clips_per_speaker"] + 3
    speakers = sorted((s for s, rs in by_spk.items() if not rs[0]["pool_only"] and len(rs) >= min_rows),
                      key=lambda s: rank_key(seed, lang, s))
    per_gender = n_speakers(config, lang) + fetch["spare_candidates_per_gender"]
    candidates: list[str] = []
    for g in ("f", "m", "u"):
        candidates += [s for s in speakers if by_spk[s][0]["gender"] == g][:per_gender]
    wanted = {r["row_id"] for s in candidates for r in by_spk[s][:fetch["rows_per_candidate"]]}
    need = int(config["reference_pool_per_language"] * fetch["pool_overfetch"])
    others = sorted((s for s in by_spk if s not in candidates), key=lambda s: rank_key(seed, lang, "pool", s))
    got = 0
    for s in others:
        if got >= need:
            break
        take = by_spk[s][:fetch["pool_rows_per_speaker"]]
        wanted |= {r["row_id"] for r in take}
        got += len(take)
    return wanted


# ---------------------------------------------------------------- planning (pure)
def group_by_speaker(meta: Iterable[dict], clip_seconds: tuple[float, float],
                     min_rms: float = 0.0) -> dict[str, list[dict]]:
    """Usable clips per speaker: has speaker + text, length in range, not near-silent
    (rows without an "rms" field are not level-checked)."""
    lo, hi = clip_seconds
    groups: dict[str, list[dict]] = {}
    for c in meta:
        if c["speaker"] and c["text"].strip() and lo <= c["seconds"] <= hi and c.get("rms", 1.0) >= min_rms:
            groups.setdefault(c["speaker"], []).append(c)
    return groups


def plan_enrollment(clips: list[dict], seconds: tuple[float, float], gap: float) -> list[str] | None:
    """Row ids (in order) whose joined length, with gaps, is >= min and <= max."""
    lo, hi = seconds
    used, total = [], 0.0
    for c in clips:
        add = c["seconds"] + (gap if used else 0.0)
        if total + add > hi:
            continue
        used.append(c["row_id"])
        total += add
        if total >= lo:
            return used
    return None


def select_speakers(groups: dict[str, list[dict]], config: dict, ns: str, n: int) -> list[dict]:
    """Pick n speakers in hash order, alternating gender; each must fill an
    enrollment clip and the held-out clips. Pool-only rows never qualify."""
    seed, need_held = config["seed"], config["held_out_clips_per_speaker"]
    eligible = []
    for spk, clips in groups.items():
        clips = [c for c in clips if not c.get("pool_only")]
        ordered = sorted(clips, key=lambda c: rank_key(seed, ns, spk, c["row_id"]))
        used = plan_enrollment(ordered, tuple(config["enrollment_seconds"]), config["enrollment_gap_seconds"])
        if used is None:
            continue
        held = [c for c in ordered if c["row_id"] not in used][:need_held]
        if len(held) < need_held:
            continue
        by_id = {c["row_id"]: c for c in ordered}
        eligible.append({"speaker": spk, "gender": norm_gender(clips[0]["gender"]),
                         "enrollment": [by_id[r] for r in used], "held_out": held})
    eligible.sort(key=lambda s: rank_key(seed, ns, s["speaker"]))
    pools = {g: [s for s in eligible if s["gender"] == g] for g in ("f", "m", "u")}
    picked = []
    while len(picked) < n and any(pools.values()):
        for g in ("f", "m", "u"):
            if pools[g] and len(picked) < n and (g != "u" or not (pools["f"] or pools["m"])):
                picked.append(pools[g].pop(0))
    return picked


def reference_pool(groups: dict[str, list[dict]], exclude: set[str], config: dict, ns: str) -> list[dict]:
    """Real recordings in this language from speakers NOT selected; one clip per speaker per round."""
    seed, n = config["seed"], config["reference_pool_per_language"]
    speakers = sorted((s for s in groups if s not in exclude), key=lambda s: rank_key(seed, ns, "pool", s))
    ordered = {s: sorted(groups[s], key=lambda c: rank_key(seed, ns, "pool", s, c["row_id"])) for s in speakers}
    pool, rnd = [], 0
    while len(pool) < n and any(rnd < len(v) for v in ordered.values()):
        for s in speakers:
            if rnd < len(ordered[s]) and len(pool) < n:
                pool.append(ordered[s][rnd])
        rnd += 1
    return pool


def plan(config: dict, meta_by_lang: dict[str, list[dict]]) -> dict[str, dict]:
    """lang -> {"speakers": [...], "pool": [...]}. Raises ValueError if short of speakers or pool clips."""
    out, used_speakers = {}, set()
    for lang in LANGS:
        groups = group_by_speaker(meta_by_lang[lang], tuple(config["clip_seconds"]), config.get("min_rms", 0.0))
        n = n_speakers(config, lang)
        picked = select_speakers({s: c for s, c in groups.items() if s not in used_speakers}, config, lang, n)
        if len(picked) < n:
            raise ValueError(f"{lang}: only {len(picked)} eligible speakers (need {n}); "
                             "raise fetch.rows_per_candidate or check the source rules")
        used_speakers |= {s["speaker"] for s in picked}
        pool = reference_pool(groups, used_speakers, config, lang)
        if len(pool) < config["reference_pool_per_language"]:
            raise ValueError(f"{lang}: only {len(pool)} reference-pool clips "
                             f"(need {config['reference_pool_per_language']}); raise fetch.pool_overfetch")
        out[lang] = {"speakers": picked, "pool": pool}
    return out


# ---------------------------------------------------------------- writing (pure)
def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(to_mono(audio), -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _source_report(config: dict, lang: str, revisions: dict[str, str] | None) -> list[dict]:
    return [{"key": s["key"], "repo": s["repo"], "files": s["files"], "licence": s["licence"],
             "pool_only": bool(s.get("pool_only")),
             "revision": (revisions or {}).get(s["key"], s.get("revision", "main"))}
            for s in config["sources"][lang]]


LIMITATIONS = [
    "Each speaker exists in one language only: no same-speaker recording in the target language.",
    "Speaker-similarity reference value approximated by the speaker's own held-out clips (own_clips.csv).",
    "Intelligibility reference value approximated by real recordings of other speakers in the target "
    "language (reference_pool.csv).",
    "Enrollment clips are several utterances of one speaker joined with short silences.",
    "Hindi has two speakers only (one female, one male, IndicTTS studio recordings); its reference pool "
    "comes from FLEURS read speech without speaker labels.",
]


def build(config: dict, sentences: dict, meta_by_lang: dict[str, list[dict]], load: AudioLoader,
          out_dir: Path, revisions: dict[str, str] | None = None) -> dict:
    """Plan, load only the needed audio, write everything into out_dir atomically."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise ValueError(f"{out_dir} already exists; choose a new output folder")
    plans = plan(config, meta_by_lang)
    sr, gap = config["sample_rate"], config["enrollment_gap_seconds"]
    tmp = out_dir.with_name(out_dir.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        speakers_rows, items, held_rows, pool_rows = [], [], [], []
        for lang in LANGS:
            p = plans[lang]
            wanted = {c["row_id"] for s in p["speakers"] for c in s["enrollment"] + s["held_out"]}
            wanted |= {c["row_id"] for c in p["pool"]}
            audio = load(lang, wanted)
            missing = wanted - set(audio)
            if missing:
                raise ValueError(f"{lang}: audio loader did not return {len(missing)} planned clips")
            silence = np.zeros(int(gap * sr), dtype=np.float32)
            for i, s in enumerate(p["speakers"], 1):
                sid = f"open_{lang}_{i}"
                parts = []
                for c in s["enrollment"]:
                    parts += ([silence] if parts else []) + [to_mono(audio[c["row_id"]])]
                enrollment = np.concatenate(parts)
                enr_rel = f"{sid}/enrollment.wav"
                enr_hash = write_wav(tmp / enr_rel, enrollment, sr)
                speakers_rows.append({
                    "speaker_id": sid, "language": lang, "gender": s["gender"],
                    "source_dataset": s["enrollment"][0].get("source", ""), "source_speaker": s["speaker"],
                    "enrollment_path": enr_rel, "enrollment_sha256": enr_hash,
                    "enrollment_seconds": f"{len(enrollment) / sr:.3f}",
                    "enrollment_source_rows": ";".join(c["row_id"] for c in s["enrollment"]),
                })
                for j, c in enumerate(s["held_out"], 1):
                    rel = f"{sid}/own_{j:02d}.wav"
                    held_rows.append({"speaker_id": sid, "language": lang, "path": rel,
                                      "sha256": write_wav(tmp / rel, audio[c["row_id"]], sr),
                                      "text": c["text"], "source_row": c["row_id"]})
                for tgt in LANGS:
                    if tgt != lang:
                        for sent_id, text in sentences[tgt].items():
                            items.append({"item_id": f"{sid}/{sent_id}", "speaker_id": sid,
                                          "enrollment_language": lang, "enrollment_path": enr_rel,
                                          "enrollment_sha256": enr_hash, "target_language": tgt,
                                          "sentence_id": sent_id, "text": text})
            for k, c in enumerate(p["pool"], 1):
                rel = f"reference_pool/{lang}/{lang}_{k:02d}.wav"
                pool_rows.append({"language": lang, "path": rel, "sha256": write_wav(tmp / rel, audio[c["row_id"]], sr),
                                  "text": c["text"], "source_dataset": c.get("source", ""),
                                  "source_speaker": c["speaker"], "source_row": c["row_id"]})

        items.sort(key=lambda r: r["item_id"])
        for name, rows in (("manifest.csv", items), ("speakers.csv", speakers_rows),
                           ("own_clips.csv", held_rows), ("reference_pool.csv", pool_rows)):
            _write_csv(tmp / name, rows)
        report = {
            "version": config["version"],
            "items": len(items),
            "speakers": len(speakers_rows),
            "speakers_per_language": {l: n_speakers(config, l) for l in LANGS},
            "items_per_target_language": {l: sum(r["target_language"] == l for r in items) for l in LANGS},
            "reference_pool_per_language": {l: sum(r["language"] == l for r in pool_rows) for l in LANGS},
            "sample_rate": sr,
            "sources": {l: _source_report(config, l, revisions) for l in LANGS},
            "manifest_sha256": hashlib.sha256((tmp / "manifest.csv").read_bytes()).hexdigest(),
            "limitations": LIMITATIONS,
        }
        (tmp / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.rename(out_dir)
        return report
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


# ---------------------------------------------------------------- network helpers
def _fs(token: str | None):
    from huggingface_hub import HfFileSystem  # noqa: PLC0415
    return HfFileSystem(token=token)


def resolve_revision(src: dict, token: str | None = None) -> str:
    from huggingface_hub import HfApi  # noqa: PLC0415
    return HfApi(token=token).dataset_info(src["repo"], revision=src.get("revision", "main")).sha


def list_files(src: dict, revision: str, token: str | None = None) -> list[str]:
    from huggingface_hub import HfApi  # noqa: PLC0415
    files = HfApi(token=token).list_repo_files(src["repo"], repo_type="dataset", revision=revision)
    return sorted(f for f in files if f.endswith(".parquet") and f.startswith(src["files"]))


def _open(src: dict, revision: str, name: str, token: str | None):
    return _fs(token).open(f"datasets/{src['repo']}@{revision}/{name}", "rb", block_size=1 << 22)


def scan_source(src: dict, revision: str, token: str | None = None) -> list[dict]:
    """Cheap pass: text / speaker / gender columns and audio.path only."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    rows = []
    for file_idx, name in enumerate(list_files(src, revision, token)):
        with _open(src, revision, name, token) as f:
            pf = pq.ParquetFile(f)
            names = set(pf.schema_arrow.names)
            wanted = [c for c in {src["text_column"], src["speaker"].get("column"),
                                  src.get("gender", {}).get("column")} if c and c in names]
            table = pf.read(columns=wanted + ["audio.path"])
            columns = {c: table.column(c).to_pylist() for c in wanted}
            columns["audio.path"] = table.column("audio").combine_chunks().field("path").to_pylist()
            sizes = [pf.metadata.row_group(g).num_rows for g in range(pf.metadata.num_row_groups)]
        rows += rows_from_columns(src, file_idx, name, columns, sizes)
    return rows


def fetch_rows(src: dict, revision: str, rows: list[dict], sample_rate: int,
               token: str | None = None) -> dict[str, tuple[np.ndarray, float]]:
    """Read only the row groups holding `rows`; return row_id -> (audio, native seconds)."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    by_file: dict[str, dict[int, list[dict]]] = {}
    for r in rows:
        by_file.setdefault(r["file"], {}).setdefault(r["group"], []).append(r)
    out = {}
    for name, groups in sorted(by_file.items()):
        with _open(src, revision, name, token) as f:
            pf = pq.ParquetFile(f)
            starts = np.cumsum([0] + [pf.metadata.row_group(g).num_rows for g in range(pf.metadata.num_row_groups)])
            for g, wanted in sorted(groups.items()):
                audio = pf.read_row_group(g, columns=["audio"]).column("audio").to_pylist()
                for r in wanted:
                    out[r["row_id"]] = decode_wav(audio[r["index"] - starts[g]]["bytes"], sample_rate)
    return out
