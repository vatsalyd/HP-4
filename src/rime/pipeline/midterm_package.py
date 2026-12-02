"""Assemble and check the Track 1 mid-term submission package.

Rules implemented (docs/references/rime-midterm-submission-guidelines.pdf):

  <team_code>_midterm.zip
    report.pdf            at most 6 pages plus references, no appendix
    results.csv           track,part,language,system,measure,value,n_items
    test_set.zip
      part1/inputs/sentences.csv        100 sentences, 5-20 words
      part2/inputs/sentences.csv, inputs/enrollment_clips/, answers/reference_recordings/<speaker>/
                                        3 speakers, 10-30 s enrollment,
                                        10 references in each other language
      part3/inputs/replies_<lang>.csv, answers/accepted_readings_<lang>.jsonl, answers/name_recordings/
                                        50 + 50 replies, readings, name WAVs
      part4/inputs/  part4/answers/clip_metadata.csv
                                        100-150 clips per language, <= 20 s

`stage` copies only the submission-facing files into that layout as plain
folders (`test_set/` instead of `test_set.zip`; zipping is a separate,
deliberate step). Everything else that came with the test sets goes to a
sibling `extra_files/` folder, because extra files in the submission are
penalised. `validate` checks the staged tree and returns findings: FAIL breaks
a rule, PENDING is work still owed, OK is a passed check. Nothing under
`contributed/` (or the Part 4 source folder) is modified.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import struct
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

FAIL, PENDING, OK = "FAIL", "PENDING", "OK"
LANG_CODE = {"Hindi": "hi", "Tamil": "ta", "English": "en"}
STRAY_NAMES = {".gitkeep", "README.md", ".DS_Store", "Thumbs.db", "desktop.ini", "__MACOSX"}
TEXT_SUFFIXES = {".csv", ".jsonl", ".txt", ".json"}
# The institute, internal identifiers and team-member names must never ship.
# The registered team code is allowed (guidelines section 3).
FORBIDDEN = re.compile(
    r"iit|iitm150|bhilai|madras|bombay|kanpur|kharagpur|roorkee|guwahati"
    r"|anthropic|claude|vatsal|shlok|siddhesh|divyam|lakshya|kushal|ashwin|viveka|vignesh",
    re.IGNORECASE,
)
RESULTS_HEADER = ["track", "part", "language", "system", "measure", "value", "n_items"]
PART4_MANIFEST_COLUMNS = ["clip_id", "audio_path", "language", "text",
                          "reference_audio_path", "target_word", "contrast"]
PART4_METADATA_COLUMNS = ["clip_id", "system_id", "text_id"]
# Mid-term deliverable sources (report.tex, report.pdf, results.csv), relative to the repo.
# The test sets themselves stay under contributed/part_*.
MIDTERM_SOURCE = Path("submission") / "midterm" / "source"
# Submitted folder names (the source folders under contributed/ keep their own names).
P2_ENROLL_DIR = "enrollment_clips"          # part2/inputs/<this>/
P2_REFERENCE_DIR = "reference_recordings"   # part2/answers/<this>/<speaker>/
P3_SOURCE_NAMES = "names"                   # contributed/part_3/answers/<this>/
P3_NAME_DIR = "name_recordings"             # part3/answers/<this>/
PART2_SENTENCE_COLUMNS = ["speaker_id", "enrollment_language", "enrollment_audio_path",
                          "language", "sentence_id", "text", "reference_audio_path"]


@dataclass(frozen=True)
class Finding:
    level: str
    where: str
    message: str


# --------------------------------------------------------------------- helpers
def _wav_chunks(path: Path) -> list[tuple[bytes, bytes]]:
    with path.open("rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:] != b"WAVE":
            raise ValueError(f"not a RIFF/WAVE file: {path.name}")
        chunks = []
        while True:
            head = f.read(8)
            if len(head) < 8:
                break
            cid, size = struct.unpack("<4sI", head)
            chunks.append((cid, f.read(size + (size & 1))[:size]))
    return chunks


def wav_info(path: Path) -> dict:
    """Format facts of a RIFF/WAVE file, read chunk by chunk (stdlib only)."""
    chunks = _wav_chunks(path)
    fmt = next((body for cid, body in chunks if cid == b"fmt "), None)
    if fmt is None or len(fmt) < 16:
        raise ValueError(f"no fmt chunk: {path.name}")
    tag, channels, rate, _, block, bits = struct.unpack("<HHIIHH", fmt[:16])
    data_bytes = sum(len(body) for cid, body in chunks if cid == b"data")
    extra = [(cid.decode("latin1"), body.decode("latin1", "replace"))
             for cid, body in chunks if cid not in (b"fmt ", b"data")]
    return {"pcm": tag in (1, 3, 0xFFFE), "channels": channels, "rate": rate, "bits": bits,
            "seconds": data_bytes / block / rate if block and rate else 0.0, "extra_chunks": extra}


def write_plain_wav(src: Path, dst: Path) -> None:
    """Copy a WAV keeping only its `fmt ` and `data` chunks: samples are
    untouched, encoder tags and any other embedded metadata are dropped."""
    kept = [(cid, body) for cid, body in _wav_chunks(src) if cid in (b"fmt ", b"data")]
    payload = b"".join(cid + struct.pack("<I", len(body)) + body + (b"\x00" if len(body) & 1 else b"")
                       for cid, body in kept)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(b"RIFF" + struct.pack("<I", 4 + len(payload)) + b"WAVE" + payload)


def word_count(text: str) -> int:
    return len(text.split())


def parse_speaker_text(path: Path) -> dict:
    """Split a Part 2 `SpeakerN.txt` into its enrollment script and numbered references."""
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n").lstrip("\ufeff")
    blocks = re.split(r"\n(?=(?:Tamil|Hindi|English) (?:Enrollment Script|Reference Sentences))", "\n" + text)
    out: dict = {"enrollment": None, "references": {}}
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        head, _, body = block.partition("\n")
        lang = LANG_CODE[head.split()[0]]
        if "Enrollment" in head:
            out["enrollment"] = (lang, " ".join(body.split()))
        else:
            items = [(int(n), t) for n, t in re.findall(r"^\s*(\d+)\.\s*(.+?)\s*$", body, re.M)]
            if [n for n, _ in items] != list(range(1, len(items) + 1)):
                raise ValueError(f"{path.name}: {lang} sentences are not numbered 1..N")
            out["references"][lang] = [t for _, t in items]
    if out["enrollment"] is None:
        raise ValueError(f"{path.name}: no enrollment script")
    return out


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        return header, [dict(zip(header, row)) for row in reader]


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


# ----------------------------------------------------------------------- stage
def _stage_part4(source: Path, part4: Path, extra: Path) -> None:
    """Part 4 is rewritten, not copied: the delivered manifest names the source
    system in clip IDs and folder names, and the rules keep that in answers/ only.

    Clips get opaque IDs in a hash order, one flat `clips/` folder, `hi`/`ta`
    language codes and paths relative to `inputs/`. Rows are joined to
    clip_metadata.csv by clip ID, never by position. Files the manifest does not
    use go to `extra`, with the old-to-new ID map.
    """
    manifests = sorted((source / "inputs").glob("*.csv")) if (source / "inputs").exists() else []
    metadata_path = source / "answers" / "clip_metadata.csv"
    if len(manifests) != 1 or not metadata_path.exists():
        return
    _, clips = _read_csv(manifests[0])
    _, meta = _read_csv(metadata_path)
    by_id = {m["clip_id"]: m for m in meta}

    def resolve(rel: str) -> Path | None:
        for base in (source / "inputs", source):
            if rel and (base / rel).is_file():
                return base / rel
        return None

    lang_of = {c["clip_id"]: LANG_CODE.get(c["language"], c["language"]) for c in clips}
    order = sorted(clips, key=lambda c: (lang_of[c["clip_id"]],
                                         hashlib.sha256(("part4|" + c["clip_id"]).encode("utf-8")).hexdigest()))
    counters: dict[str, int] = {}
    new_id: dict[str, str] = {}
    for c in order:
        lang = lang_of[c["clip_id"]]
        counters[lang] = counters.get(lang, 0) + 1
        new_id[c["clip_id"]] = f"{lang}_{counters[lang]:04d}"

    used: set[Path] = {manifests[0], metadata_path}
    ref_name: dict[str, str] = {}
    manifest_rows, meta_rows, map_rows = [], [], []
    for c in order:
        cid = new_id[c["clip_id"]]
        audio = resolve(c["audio_path"])
        if audio is not None:
            used.add(audio)
            write_plain_wav(audio, part4 / "inputs" / "clips" / f"{cid}.wav")
        ref_rel = ""
        ref = resolve(c["reference_audio_path"])
        if ref is not None:
            used.add(ref)
            if c["reference_audio_path"] not in ref_name:
                ref_name[c["reference_audio_path"]] = f"references/{ref.stem.lower()}.wav"
                write_plain_wav(ref, part4 / "inputs" / ref_name[c["reference_audio_path"]])
            ref_rel = ref_name[c["reference_audio_path"]]
        elif c["reference_audio_path"]:
            ref_rel = "references/" + Path(c["reference_audio_path"]).name.lower()
        manifest_rows.append([cid, f"clips/{cid}.wav", lang_of[c["clip_id"]], c["text"], ref_rel,
                              c["target_word"], c["contrast"]])
        m = by_id.get(c["clip_id"])
        if m is not None:
            meta_rows.append([cid, m["system_id"], m["text_id"]])
        map_rows.append([c["clip_id"], cid, c["audio_path"]])
    _write_csv(part4 / "inputs" / "manifest.csv", PART4_MANIFEST_COLUMNS, manifest_rows)
    _write_csv(part4 / "answers" / "clip_metadata.csv", PART4_METADATA_COLUMNS, meta_rows)
    _write_csv(extra / "part4" / "clip_id_map.csv", ["delivered_clip_id", "submitted_clip_id", "delivered_audio_path"], map_rows)
    for f in sorted(source.rglob("*")):
        if f.is_file() and f not in used and f.name not in STRAY_NAMES:
            _copy(f, extra / "part4" / "not_in_manifest" / f.relative_to(source))


def stage(repo: Path, out: Path, team_code: str | None, part4_source: Path | None = None) -> Path:
    """Build `<out>/<team_code>_midterm/` and `<out>/extra_files/`. Returns the package dir."""
    contributed = repo / "contributed"
    package = out / f"{team_code or 'TEAMCODE'}_midterm"
    extra = out / "extra_files"
    marker = extra / "BUILD_INFO.json"
    existing = [p for p in list(out.glob("*_midterm")) + [extra] if p.exists()]
    if existing and not marker.exists():
        raise RuntimeError(f"{existing[0]} exists but was not created by this tool; refusing to replace it")
    for old in existing:
        shutil.rmtree(old)
    test_set = package / "test_set"
    test_set.mkdir(parents=True)
    extra.mkdir(parents=True)
    marker.write_text("{}", encoding="utf-8")

    source = repo / MIDTERM_SOURCE
    _copy(source / "results.csv", package / "results.csv")
    if (source / "report.pdf").exists():
        _copy(source / "report.pdf", package / "report.pdf")

    for n in (1, 2, 3, 4):
        readme = contributed / f"part_{n}" / "README.md"
        if readme.exists():
            _copy(readme, extra / f"part{n}" / "README.md")

    # Part 1
    src = contributed / "part_1" / "inputs" / "sentences.csv"
    if src.exists():
        _copy(src, test_set / "part1" / "inputs" / "sentences.csv")

    # Part 2: audio keeps its names (minus a leading underscore); the sentence
    # text files become two machine-readable CSVs and move to extra_files.
    p2 = contributed / "part_2"
    # Enrollment clips go to inputs/enrollment/; sentences.csv names each
    # speaker's enrollment clip, so no separate enrollment table is needed.
    sentence_rows = []
    for text_file in sorted((p2 / "inputs").glob("Speaker*.txt")):
        speaker = "Speaker_" + re.sub(r"\D", "", text_file.stem)
        parsed = parse_speaker_text(text_file)
        _copy(text_file, extra / "part2" / text_file.name)
        lang, _script = parsed["enrollment"]
        enroll_lang_name = next(k for k, v in LANG_CODE.items() if v == lang)
        wavs = sorted((p2 / "inputs" / speaker).glob("*.wav"))
        enroll_rel = ""
        for k, wav in enumerate(wavs):
            suffix = "" if k == 0 else f"_{k + 1}"
            enroll_rel = enroll_rel or f"{P2_ENROLL_DIR}/{speaker}_{enroll_lang_name}{suffix}.wav"
            _copy(wav, test_set / "part2" / "inputs" / P2_ENROLL_DIR / f"{speaker}_{enroll_lang_name}{suffix}.wav")
        for ref_lang, sentences in parsed["references"].items():
            lang_name = next(k for k, v in LANG_CODE.items() if v == ref_lang)
            for i, sentence in enumerate(sentences, 1):
                rel = f"{P2_REFERENCE_DIR}/{speaker}/{lang_name}_reference_{i}.wav"
                sentence_rows.append([speaker, lang, enroll_rel, ref_lang, f"{speaker}_{ref_lang}_{i:02d}", sentence, rel])
        # Every delivered recording is staged, so one without sentence text is
        # reported by validate_part2 instead of being dropped silently.
        for ref in sorted((p2 / "answers" / speaker).glob("*.wav")) if (p2 / "answers" / speaker).exists() else []:
            _copy(ref, test_set / "part2" / "answers" / P2_REFERENCE_DIR / speaker / ref.name)
    if sentence_rows:
        _write_csv(test_set / "part2" / "inputs" / "sentences.csv", PART2_SENTENCE_COLUMNS, sentence_rows)

    # Part 3
    p3 = contributed / "part_3"
    for name in ("replies_hi.csv", "replies_ta.csv"):
        if (p3 / "inputs" / name).exists():
            _copy(p3 / "inputs" / name, test_set / "part3" / "inputs" / name)
    # Submitted names: readings_<lang>.jsonl -> accepted_readings_<lang>.jsonl and
    # names/ -> name_recordings/. Only the path prefix inside each name entity is
    # rewritten; every other byte of the readings files is kept.
    for lang in ("hi", "ta"):
        src = p3 / "answers" / f"readings_{lang}.jsonl"
        if src.exists():
            text = src.read_text(encoding="utf-8").replace(
                f'"name_recording_path": "{P3_SOURCE_NAMES}/', f'"name_recording_path": "{P3_NAME_DIR}/')
            dst = test_set / "part3" / "answers" / f"accepted_readings_{lang}.jsonl"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(text.encode("utf-8"))
    names_src = p3 / "answers" / P3_SOURCE_NAMES
    for wav in sorted(names_src.glob("*.wav")) if names_src.exists() else []:
        _copy(wav, test_set / "part3" / "answers" / P3_NAME_DIR / wav.name)
    for f in sorted((p3 / "internal").rglob("*")) if (p3 / "internal").exists() else []:
        if f.is_file() and f.name not in STRAY_NAMES:
            _copy(f, extra / "part3" / "internal" / f.relative_to(p3 / "internal"))

    # Part 4
    _stage_part4(part4_source or contributed / "part_4", test_set / "part4", extra)
    return package


# -------------------------------------------------------------------- validate
def _check_wav(path: Path, where: str, findings: list[Finding], lo: float | None = None, hi: float | None = None,
               plain: bool = False) -> float:
    try:
        info = wav_info(path)
    except (ValueError, struct.error, OSError) as exc:
        findings.append(Finding(FAIL, where, f"unreadable WAV: {exc}"))
        return 0.0
    if not info["pcm"] or info["channels"] != 1 or info["rate"] < 16000 or info["bits"] < 16:
        findings.append(Finding(FAIL, where, f"must be mono WAV, >= 16 kHz, >= 16-bit; got "
                                             f"{info['channels']} ch, {info['rate']} Hz, {info['bits']}-bit"))
    if lo is not None and not (lo <= info["seconds"] <= hi):
        findings.append(Finding(FAIL, where, f"duration {info['seconds']:.2f} s outside {lo:g}-{hi:g} s"))
    for cid, body in info["extra_chunks"]:
        encoder_tag = cid == "LIST" and re.fullmatch(r"INFOISFT.{4}Lavf[\d.]+\x00*", body, re.S)
        if plain or not encoder_tag or FORBIDDEN.search(body):
            findings.append(Finding(FAIL, where, f"unexpected WAV metadata chunk {cid!r}: {body[:60]!r}"))
    return info["seconds"]


def validate_results(path: Path) -> list[Finding]:
    f: list[Finding] = []
    where = "results.csv"
    if not path.exists():
        return [Finding(FAIL, where, "missing")]
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        f.append(Finding(FAIL, where, "has a UTF-8 BOM"))
    header, rows = _read_csv(path)
    if header != RESULTS_HEADER:
        f.append(Finding(FAIL, where, f"header must be {','.join(RESULTS_HEADER)}"))
        return f
    langs = {"1": {"bho", "hne", "mag", "mai"}, "2": {"hi", "ta", "en"}, "3": {"hi-en", "ta-en"}, "4": {"hi", "ta"}}
    for r in rows:
        key = ",".join(r[c] for c in RESULTS_HEADER[:5])
        if r["track"] != "1" or r["part"] not in langs or r["language"] not in langs.get(r["part"], ()) \
                or r["system"] not in ("baseline", "current"):
            f.append(Finding(FAIL, where, f"invalid identifiers: {key}"))
        if (r["value"] == "") != (r["n_items"] == ""):
            f.append(Finding(FAIL, where, f"value and n_items must be filled together: {key}"))
        elif r["value"] == "":
            f.append(Finding(PENDING, where, f"awaited value: {key}"))
        else:
            try:
                float(r["value"])
                if int(r["n_items"]) <= 0:
                    raise ValueError
            except ValueError:
                f.append(Finding(FAIL, where, f"not a number / positive count: {key}"))
    for part in langs:
        for system in ("baseline", "current"):
            if not any(r["part"] == part and r["system"] == system and r["value"] for r in rows):
                f.append(Finding(FAIL, where, f"Part {part} has no {system} number"))
    if not f:
        f.append(Finding(OK, where, f"{len(rows)} rows, every part has baseline and current numbers"))
    return f


def validate_part1(root: Path) -> list[Finding]:
    f: list[Finding] = []
    path = root / "inputs" / "sentences.csv"
    where = "part1/inputs/sentences.csv"
    if not path.exists():
        return [Finding(FAIL, where, "missing")]
    header, rows = _read_csv(path)
    if header != ["sentence_id", "text"]:
        f.append(Finding(FAIL, where, "columns must be sentence_id,text"))
        return f
    if len(rows) != 100:
        f.append(Finding(FAIL, where, f"needs exactly 100 sentences, has {len(rows)}"))
    if len({r["sentence_id"] for r in rows}) != len(rows):
        f.append(Finding(FAIL, where, "sentence_id values are not unique"))
    for r in rows:
        if not 5 <= word_count(r["text"]) <= 20:
            f.append(Finding(FAIL, where, f"{r['sentence_id']}: {word_count(r['text'])} words (rule: 5-20)"))
        if not re.search(r"[\u0900-\u097F]", r["text"]):
            f.append(Finding(FAIL, where, f"{r['sentence_id']}: no Devanagari"))
    if not f:
        f.append(Finding(OK, where, "100 sentences, 5-20 words each, Devanagari, unique IDs"))
    return f


def validate_part2(root: Path) -> list[Finding]:
    f: list[Finding] = []
    sent_csv = root / "inputs" / "sentences.csv"
    if not sent_csv.exists():
        return [Finding(FAIL, "part2/inputs", "sentences.csv missing")]
    header, sentences = _read_csv(sent_csv)
    if header != PART2_SENTENCE_COLUMNS:
        return [Finding(FAIL, "part2/inputs/sentences.csv", f"columns must be {','.join(PART2_SENTENCE_COLUMNS)}")]
    by_speaker: dict[str, set] = {}
    for s in sentences:
        by_speaker.setdefault(s["speaker_id"], set()).add((s["enrollment_language"], s["enrollment_audio_path"]))
    enroll = []
    for speaker, pairs in sorted(by_speaker.items()):
        if len(pairs) != 1:
            f.append(Finding(FAIL, f"part2 {speaker}", f"rows disagree on the enrollment clip: {sorted(pairs)}"))
        lang, path = sorted(pairs)[0]
        enroll.append({"speaker_id": speaker, "language": lang, "enrollment_audio_path": path})
    if len(enroll) != 3 or sorted(r["language"] for r in enroll) != ["en", "hi", "ta"]:
        f.append(Finding(FAIL, "part2/inputs/sentences.csv",
                         "needs three speakers with Hindi, Tamil and English enrollment respectively"))
    listed_enroll = {r["enrollment_audio_path"] for r in enroll}
    on_disk_enroll = {p.relative_to(root / "inputs").as_posix() for p in (root / "inputs").rglob("*.wav")}
    for orphan in sorted(on_disk_enroll - listed_enroll):
        f.append(Finding(FAIL, f"part2/inputs/{orphan}", "audio in inputs/ is not any speaker's enrollment clip"))
    for r in enroll:
        where = f"part2/inputs/{r['enrollment_audio_path']}"
        wav = root / "inputs" / r["enrollment_audio_path"]
        if not wav.exists():
            f.append(Finding(FAIL, where, "enrollment clip missing"))
            continue
        _check_wav(wav, where, f, 10.0, 30.0)
        others = sorted({"hi", "ta", "en"} - {r["language"]})
        for lang in others:
            mine = [s for s in sentences if s["speaker_id"] == r["speaker_id"] and s["language"] == lang]
            if len(mine) < 10:
                f.append(Finding(FAIL, f"part2 {r['speaker_id']}", f"{len(mine)} {lang} reference sentences (rule: 10)"))
        extra = {s["language"] for s in sentences if s["speaker_id"] == r["speaker_id"]} - set(others)
        if extra:
            f.append(Finding(FAIL, f"part2 {r['speaker_id']}", f"references in unexpected languages: {sorted(extra)}"))
    listed = set()
    for s in sentences:
        where = f"part2/answers/{s['reference_audio_path']}"
        listed.add(s["reference_audio_path"])
        if not 5 <= word_count(s["text"]) <= 20:
            f.append(Finding(FAIL, f"part2 {s['sentence_id']}", f"{word_count(s['text'])} words (rule: 5-20)"))
        wav = root / "answers" / s["reference_audio_path"]
        if not wav.exists():
            f.append(Finding(FAIL, where, "reference recording missing"))
        else:
            _check_wav(wav, where, f)
    on_disk = {p.relative_to(root / "answers").as_posix() for p in (root / "answers").rglob("*.wav")} \
        if (root / "answers").exists() else set()
    for orphan in sorted(on_disk - listed):
        f.append(Finding(FAIL, f"part2/answers/{orphan}", "recording has no sentence text"))
    if not f:
        f.append(Finding(OK, "part2", f"3 speakers, {len(sentences)} reference sentences with recordings, "
                                      "enrollment 10-30 s, mono 16-bit WAV"))
    return f


def validate_part3(root: Path) -> list[Finding]:
    f: list[Finding] = []
    for lang, code in (("hi", "hi-en"), ("ta", "ta-en")):
        replies_path = root / "inputs" / f"replies_{lang}.csv"
        readings_path = root / "answers" / f"accepted_readings_{lang}.jsonl"
        if not replies_path.exists() or not readings_path.exists():
            f.append(Finding(FAIL, f"part3 {code}", "replies or readings file missing"))
            continue
        _, replies = _read_csv(replies_path)
        readings = [json.loads(line) for line in readings_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(replies) != 50:
            f.append(Finding(FAIL, f"part3/inputs/replies_{lang}.csv", f"needs 50 replies, has {len(replies)}"))
        if {r["reply_id"] for r in replies} != {r["reply_id"] for r in readings}:
            f.append(Finding(FAIL, f"part3 {code}", "replies and readings do not cover the same reply IDs"))
        for r in replies:
            if word_count(r["text"]) > 40:
                f.append(Finding(FAIL, f"part3 {r['reply_id']}", f"{word_count(r['text'])} words (rule: at most 40)"))
            if lang == "hi" and re.search(r"[\u0900-\u097F\u0B80-\u0BFF]", r["text"]):
                f.append(Finding(FAIL, f"part3 {r['reply_id']}", "Hindi-English replies must be in Latin script"))
            if lang == "ta" and not re.search(r"[\u0B80-\u0BFF]", r["text"]):
                f.append(Finding(FAIL, f"part3 {r['reply_id']}", "Tamil-English replies must contain Tamil script"))
        for row in readings:
            if not row["entities"]:
                f.append(Finding(FAIL, f"part3 {row['reply_id']}", "no amount, date, time, ID or name"))
            for e in row["entities"]:
                where = f"part3 {row['reply_id']}/{e['entity_id']}"
                if "needs_recording" in e:
                    f.append(Finding(FAIL, where, "internal needs_recording flag must not ship"))
                if e["type"] == "name":
                    wav = root / "answers" / e["name_recording_path"]
                    if not e["name_recording_path"].startswith(P3_NAME_DIR + "/"):
                        f.append(Finding(FAIL, where, f"name recording must be under {P3_NAME_DIR}/: "
                                                      f"{e['name_recording_path']}"))
                    elif not wav.exists():
                        f.append(Finding(FAIL, where, f"name recording missing: {e['name_recording_path']}"))
                elif not e.get("accepted_readings"):
                    f.append(Finding(FAIL, where, "no accepted readings"))
                elif any(re.search(r"[0-9\u0966-\u096F\u0BE6-\u0BEF]", r) for r in e["accepted_readings"]):
                    f.append(Finding(FAIL, where, "an accepted reading contains a digit"))
    names = root / "answers" / P3_NAME_DIR
    for wav in sorted(names.glob("*.wav")) if names.exists() else []:
        _check_wav(wav, f"part3/answers/{P3_NAME_DIR}/{wav.name}", f)
    if not f:
        f.append(Finding(OK, "part3", "50 + 50 replies, readings for every reply, every name has a recording"))
    return f


def validate_part4(root: Path) -> list[Finding]:
    f: list[Finding] = []
    inputs, metadata_path = root / "inputs", root / "answers" / "clip_metadata.csv"
    manifests = sorted(inputs.glob("*.csv")) if inputs.exists() else []
    if not manifests or not metadata_path.exists():
        return [Finding(PENDING, "part4", "Part 4 test set not delivered yet (manifest CSV, clips, references, "
                                          "answers/clip_metadata.csv)")]
    if len(manifests) != 1:
        return [Finding(FAIL, "part4/inputs", f"expected one manifest CSV, found {[m.name for m in manifests]}")]
    header, clips = _read_csv(manifests[0])
    meta_header, meta = _read_csv(metadata_path)
    if header != PART4_MANIFEST_COLUMNS:
        f.append(Finding(FAIL, f"part4/inputs/{manifests[0].name}", f"columns must be {','.join(PART4_MANIFEST_COLUMNS)}"))
        return f
    if meta_header != PART4_METADATA_COLUMNS:
        f.append(Finding(FAIL, "part4/answers/clip_metadata.csv", f"columns must be {','.join(PART4_METADATA_COLUMNS)}"))
        return f
    if len({c["clip_id"] for c in clips}) != len(clips):
        f.append(Finding(FAIL, "part4 manifest", "clip_id values are not unique"))
    if {c["clip_id"] for c in clips} != {m["clip_id"] for m in meta}:
        f.append(Finding(FAIL, "part4", "manifest and clip_metadata.csv do not list the same clip IDs"))
    by_id = {m["clip_id"]: m for m in meta}
    systems_all = {m["system_id"].lower() for m in meta if m["system_id"]}
    leaks = [c["clip_id"] for c in clips
             if any(s in (c["clip_id"] + "|" + c["audio_path"]).lower() for s in systems_all)]
    if leaks:
        f.append(Finding(FAIL, "part4 manifest", f"{len(leaks)} clip IDs or audio paths name the source system; "
                                                 "that belongs in answers/ only"))
    for lang in ("hi", "ta"):
        mine = [c for c in clips if c["language"] == lang]
        if not 100 <= len(mine) <= 150:
            f.append(Finding(FAIL, f"part4 {lang}", f"{len(mine)} clips (rule: 100 to 150)"))
        pairs = [c for c in mine if c["target_word"] and c["contrast"]]
        if len(pairs) < 20:
            f.append(Finding(FAIL, f"part4 {lang}", f"{len(pairs)} minimal-pair items (rule: at least 20)"))
        systems = {by_id[c["clip_id"]]["system_id"] for c in mine if c["clip_id"] in by_id}
        tts = {s for s in systems if "human" not in s.lower()}
        if len(tts) < 3 or len(systems) == len(tts):
            f.append(Finding(FAIL, f"part4 {lang}", f"needs at least three TTS systems plus human recordings; got {sorted(systems)}"))
        by_text: dict[str, set[str]] = {}
        refs_by_text: dict[str, set[str]] = {}
        for c in mine:
            if c["clip_id"] in by_id:
                by_text.setdefault(by_id[c["clip_id"]]["text_id"], set()).add(by_id[c["clip_id"]]["system_id"])
                refs_by_text.setdefault(by_id[c["clip_id"]]["text_id"], set()).add(c["reference_audio_path"])
        if not any(len(s) > 1 for s in by_text.values()):
            f.append(Finding(FAIL, f"part4 {lang}", "no text is rendered by more than one system"))
        if any(len(r) > 1 for r in refs_by_text.values()):
            f.append(Finding(FAIL, f"part4 {lang}", "clips of one text use different speaker references"))
    for c in clips:
        where = f"part4 {c['clip_id']}"
        if c["language"] not in ("hi", "ta"):
            f.append(Finding(FAIL, where, f"language must be hi or ta, got {c['language']!r}"))
        if not c["text"]:
            f.append(Finding(FAIL, where, "text (what the clip was meant to say) is empty"))
        clip = inputs / c["audio_path"]
        if not c["audio_path"] or not clip.is_file():
            f.append(Finding(FAIL, where, f"clip missing: {c['audio_path']}"))
        else:
            _check_wav(clip, where, f, 0.2, 20.0, plain=True)
        if not c["reference_audio_path"]:
            f.append(Finding(FAIL, where, "no reference_audio_path (every clip needs a speaker reference)"))
        elif not (inputs / c["reference_audio_path"]).is_file():
            f.append(Finding(FAIL, where, f"speaker reference missing: {c['reference_audio_path']}"))
        if bool(c["target_word"]) != bool(c["contrast"]):
            f.append(Finding(FAIL, where, "target_word and contrast must be filled together"))
    listed = {c["audio_path"] for c in clips} | {c["reference_audio_path"] for c in clips} | {manifests[0].name}
    for p in sorted(inputs.rglob("*")):
        if p.is_file() and p.relative_to(inputs).as_posix() not in listed:
            f.append(Finding(FAIL, f"part4/inputs/{p.relative_to(inputs).as_posix()}", "file is not used by the manifest"))
    if not f:
        per_lang = {lang: sum(c["language"] == lang for c in clips) for lang in ("hi", "ta")}
        f.append(Finding(OK, "part4", f"{per_lang['hi']} Hindi and {per_lang['ta']} Tamil clips; format, coverage "
                                      "and source-anonymity rules met"))
    return f


def validate_tree(package: Path) -> list[Finding]:
    """Layout, stray files and anonymity across the whole package."""
    f: list[Finding] = []
    allowed = {"report.pdf", "results.csv", "test_set"}
    top = {p.name for p in package.iterdir()}
    if top - allowed:
        f.append(Finding(FAIL, "package", f"extra files are penalised: {sorted(top - allowed)}"))
    test_set = package / "test_set"
    parts = {p.name for p in test_set.iterdir()} if test_set.exists() else set()
    if parts - {"part1", "part2", "part3", "part4"}:
        f.append(Finding(FAIL, "test_set", f"unexpected folders: {sorted(parts - {'part1', 'part2', 'part3', 'part4'})}"))
    for missing in sorted({"part1", "part2", "part3"} - parts):
        f.append(Finding(FAIL, "test_set", f"{missing}/ is missing"))
    for p in sorted(package.rglob("*")):
        rel = p.relative_to(package).as_posix()
        if p.name in STRAY_NAMES or p.name.startswith("."):
            f.append(Finding(FAIL, rel, "stray file must not ship"))
        if FORBIDDEN.search(rel):
            f.append(Finding(FAIL, rel, "file name may reveal the institute or a person"))
        if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES:
            hit = FORBIDDEN.search(p.read_text(encoding="utf-8", errors="replace"))
            if hit:
                f.append(Finding(FAIL, rel, f"contains an identifying string: {hit.group(0)!r}"))
    if not f:
        f.append(Finding(OK, "package", "layout, stray-file and anonymity checks passed"))
    return f


# ---------------------------------------------------------------------- report
def _pdf_plain(raw: bytes) -> bytes:
    """The PDF bytes plus every Flate stream inflated, so objects kept in
    object streams can be searched too."""
    out = [raw]
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        try:
            out.append(zlib.decompress(m.group(1)))
        except zlib.error:
            pass
    return b"\n".join(out)


def pdf_page_count(path: Path) -> int:
    return len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", _pdf_plain(path.read_bytes())))


def pdf_info_value(path: Path, key: str) -> str | None:
    m = re.search(rb"/" + key.encode("ascii") + rb"\s*\(([^)]*)\)", _pdf_plain(path.read_bytes()))
    return m.group(1).decode("latin1") if m else None


def tex_report_version(tex_text: str) -> str | None:
    m = re.search(r"\\newcommand\{\\reportversion\}\{([^}]*)\}", tex_text)
    return m.group(1) if m else None


def check_report(tex: Path, pdf: Path, max_pages: int = 6) -> list[Finding]:
    """Check the LaTeX source and the PDF compiled from it.

    report.tex writes two entries into the PDF information dictionary:
    `MainContentPages` (pages before the references, which start on a new
    page) and `ReportVersion`. They let this check verify the page limit and
    that the PDF was compiled from the current source.
    """
    f: list[Finding] = []
    if not tex.exists():
        return [Finding(FAIL, tex.name, "report source is missing")]
    text = tex.read_text(encoding="utf-8")
    body = "\n".join(line.split("%")[0] if not line.lstrip().startswith("%") else "" for line in text.splitlines())
    hit = FORBIDDEN.search(body)
    if hit:
        f.append(Finding(FAIL, tex.name, f"contains an identifying string: {hit.group(0)!r}"))
    for item in re.findall(r"\\pending\{([^}]*)\}", body):
        f.append(Finding(PENDING, tex.name, f"Pending: {item}"))
    version = tex_report_version(text)
    if version is None:
        f.append(Finding(FAIL, tex.name, "no \\reportversion defined"))
    where = "report.pdf"
    if not pdf.exists():
        f.append(Finding(PENDING, where, f"compile {tex.name} (pdfLaTeX) and save the PDF as {MIDTERM_SOURCE.as_posix()}/report.pdf"))
        return f
    raw = pdf.read_bytes()
    built_from = pdf_info_value(pdf, "ReportVersion")
    if built_from != version:
        f.append(Finding(FAIL, where, f"compiled from report version {built_from!r}, but {tex.name} is {version!r}; recompile"))
    main = pdf_info_value(pdf, "MainContentPages")
    total = pdf_page_count(pdf)
    if main is None or not main.isdigit():
        f.append(Finding(FAIL, where, f"cannot read the main-content page count ({total} pages in total); "
                                      "compile with pdfLaTeX"))
    elif int(main) > max_pages:
        f.append(Finding(FAIL, where, f"main content is {main} pages (limit {max_pages}, references excluded)"))
    else:
        f.append(Finding(OK, where, f"main content {main} pages (limit {max_pages}); {total} pages with references"))
    if re.search(rb"/Author\s*\((?!\))", _pdf_plain(raw)):
        f.append(Finding(FAIL, where, "PDF metadata carries an author"))
    return f


# ------------------------------------------------------------------------- run
def validate(package: Path) -> list[Finding]:
    test_set = package / "test_set"
    findings = validate_tree(package)
    findings += validate_results(package / "results.csv")
    findings += validate_part1(test_set / "part1")
    findings += validate_part2(test_set / "part2")
    findings += validate_part3(test_set / "part3")
    findings += validate_part4(test_set / "part4")
    return findings


ZIP_DATE = (2026, 11, 12, 0, 0, 0)
TOP_LEVEL = ["report.pdf", "results.csv", "test_set.zip"]


def zip_name(team_code: str, company: str = "Rime") -> str:
    """Outer ZIP name per the organisers' Discord instruction (DC-34): <teamcode>_<companyname>.zip."""
    return f"{team_code}_{company}.zip"


def test_set_zip_name(team_code: str | None) -> str:
    """Name of the test set posted alone (DC-35 repair): <teamcode>_test_set.zip, or test_set.zip."""
    return f"{team_code}_test_set.zip" if team_code else "test_set.zip"


def _zip_entry(z, arcname: str, data: bytes, compress: bool = True) -> None:
    import zipfile

    info = zipfile.ZipInfo(arcname, date_time=ZIP_DATE)
    info.compress_type = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    info.external_attr = 0o644 << 16
    z.writestr(info, data)


def _test_set_zip_bytes(test_set: Path) -> tuple[bytes, list[Path], list[str]]:
    """test_set.zip bytes: part1/ to part4/ at the root, explicit folder entries, fixed timestamps."""
    import io
    import zipfile

    if sorted(p.name for p in test_set.iterdir()) != ["part1", "part2", "part3", "part4"]:
        raise ValueError(f"test_set must hold exactly part1-part4: {sorted(p.name for p in test_set.iterdir())}")
    files = sorted(p for p in test_set.rglob("*") if p.is_file())
    rels = [p.relative_to(test_set).as_posix() for p in files]
    for rel in rels:
        if any(part.startswith(".") or part in ("__MACOSX", "Thumbs.db", "desktop.ini") for part in rel.split("/")):
            raise ValueError(f"hidden or system file in test_set: {rel}")
    folders = sorted({"/".join(r.split("/")[:i]) + "/" for r in rels for i in range(1, r.count("/") + 1)})
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for folder in folders:
            info = zipfile.ZipInfo(folder, date_time=ZIP_DATE)
            info.external_attr = (0o40755 << 16) | 0x10
            z.writestr(info, b"")
        for p, rel in zip(files, rels):
            _zip_entry(z, rel, p.read_bytes())
    return buf.getvalue(), files, rels


def make_test_set_zip(test_set: Path, out_zip: Path, password: str | None = None) -> Path:
    """Write test_set.zip alone (DC-35: post-mid-term repairs are posted as the full test_set.zip).

    Without a password: the same layout and bytes as the test_set.zip inside the
    submission ZIP. With one: the same entries in the same order, encrypted by
    protect_zip. Either way the result is reopened and compared with the folder
    before it replaces out_zip, so it holds part1/ to part4/ and nothing else.
    """
    import zipfile

    data, files, rels = _test_set_zip_bytes(test_set)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_name(out_zip.name + (".plain" if password else ".partial"))
    tmp.write_bytes(data)
    with zipfile.ZipFile(tmp) as t:
        ok = t.testzip() is None and [n for n in t.namelist() if not n.endswith("/")] == rels
        ok = ok and all(t.read(r) == p.read_bytes() for p, r in zip(files, rels))
    if not ok:
        tmp.unlink()
        raise RuntimeError("written test_set.zip does not match the folder")
    if not password:
        tmp.replace(out_zip)
        return out_zip
    try:
        return protect_zip(tmp, out_zip, password, expected=None, compression="deflate")
    finally:
        tmp.unlink(missing_ok=True)


def make_zip(package: Path, out_zip: Path) -> Path:
    """Write the submission ZIP from a staged, validated package folder.

    The outer ZIP holds exactly report.pdf, results.csv and test_set.zip;
    test_set.zip holds part1/ to part4/ at its root, with an explicit entry for
    every folder that has files (so all viewers show them) and no other folder.
    Entries carry a fixed timestamp, so the same staged files give the same bytes.
    Both ZIPs are reopened and compared with the staged files before returning.
    """
    import io
    import zipfile

    test_set = package / "test_set"
    missing = [n for n in ("report.pdf", "results.csv") if not (package / n).is_file()]
    if missing or not test_set.is_dir():
        raise ValueError(f"package is incomplete: missing {missing or ['test_set/']}")
    if sorted(p.name for p in package.iterdir()) != ["report.pdf", "results.csv", "test_set"]:
        raise ValueError(f"unexpected items in {package}: {sorted(p.name for p in package.iterdir())}")
    inner, files, rels = _test_set_zip_bytes(test_set)

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_name(out_zip.name + ".partial")
    with zipfile.ZipFile(tmp, "w") as z:
        _zip_entry(z, "report.pdf", (package / "report.pdf").read_bytes())
        _zip_entry(z, "results.csv", (package / "results.csv").read_bytes())
        _zip_entry(z, "test_set.zip", inner, compress=False)

    with zipfile.ZipFile(tmp) as z:
        ok = z.testzip() is None and z.namelist() == TOP_LEVEL
        ok = ok and all(z.read(n) == (package / n).read_bytes() for n in ("report.pdf", "results.csv"))
        with zipfile.ZipFile(io.BytesIO(z.read("test_set.zip"))) as t:
            ok = ok and t.testzip() is None
            ok = ok and [n for n in t.namelist() if not n.endswith("/")] == rels
            ok = ok and all(t.read(r) == p.read_bytes() for p, r in zip(files, rels))
    if not ok:
        tmp.unlink()
        raise RuntimeError("written ZIP does not match the staged package")
    tmp.replace(out_zip)
    return out_zip


def _bsdtar() -> str | None:
    """A tar that writes encrypted ZIPs (libarchive bsdtar; Windows ships one in System32)."""
    import shutil as _sh
    import subprocess

    for cand in (r"C:\Windows\System32\tar.exe", _sh.which("bsdtar"), _sh.which("tar")):
        if cand and Path(cand).exists():
            try:
                out = subprocess.run([cand, "--version"], capture_output=True, text=True, timeout=30).stdout
            except OSError:
                continue
            if "libarchive" in out:
                return cand
    return None


def protect_zip(plain_zip: Path, out_zip: Path, password: str, expected: list[str] | None = TOP_LEVEL,
                compression: str = "store") -> Path:
    """Re-pack a ZIP with a password (ZipCrypto; entries stored, or deflated with compression="deflate").

    By default plain_zip must be the submission ZIP from make_zip (exactly TOP_LEVEL);
    expected=None accepts any entries, such as the test set posted alone (part1/ to
    part4/ with folder entries). ZipCrypto is used because Windows Explorer and the
    macOS Archive Utility open it without extra software. Entries and their order are
    kept, folders included. The result is decrypted with the password and compared
    byte for byte with the plain ZIP before it replaces out_zip; a wrong password
    must fail to read it.
    """
    import subprocess
    import tempfile
    import zipfile

    if not password:
        raise ValueError("empty password")
    if compression not in ("store", "deflate"):
        raise ValueError(f"unknown compression: {compression}")
    tar = _bsdtar()
    if tar is None:
        raise RuntimeError("no libarchive tar found to write an encrypted ZIP")
    with zipfile.ZipFile(plain_zip) as z:
        names = z.namelist()
        if expected is not None and names != expected:
            raise ValueError(f"unexpected entries in {plain_zip}: {names}")
        files = [n for n in names if not n.endswith("/")]
        if not files:
            raise ValueError(f"no files in {plain_zip}")
        if sum(len(n) + 3 for n in names) > 30000:
            raise ValueError("too many entries to pass to tar on one command line")
        with tempfile.TemporaryDirectory() as tmp:
            for n in names:
                target = Path(tmp) / n
                if n.endswith("/"):
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read(n))
            partial = out_zip.with_name(out_zip.name + ".partial")
            partial.unlink(missing_ok=True)
            out_zip.parent.mkdir(parents=True, exist_ok=True)
            # -n: no recursion, so the archive holds exactly the listed entries in this order.
            # Folders are named without their slash (bsdtar cannot visit "a/") and stored as "a/".
            subprocess.run([tar, "--format", "zip", "--options", f"zip:encryption=zipcrypt,zip:compression={compression}",
                            "--passphrase", password, "-n", "-cf", str(partial.resolve()),
                            *(n.rstrip("/") for n in names)],
                           cwd=tmp, check=True, capture_output=True, timeout=600)
        with zipfile.ZipFile(partial) as e:
            ok = e.namelist() == names and all(i.flag_bits & 1 for i in e.infolist() if not i.is_dir())
            ok = ok and all(e.read(n, pwd=password.encode("utf-8")) == z.read(n) for n in files)
            # ZipCrypto's one-byte password check lets about 1 in 256 wrong
            # passwords through; the CRC check then rejects the garbage (BadZipFile).
            # A non-empty probe, so a lucky header byte cannot "decrypt" an empty file.
            probe = "results.csv" if "results.csv" in files else max(files, key=lambda n: z.getinfo(n).file_size)
            try:
                e.read(probe, pwd=(password + "x").encode("utf-8"))
                ok = False
            except (RuntimeError, zipfile.BadZipFile):
                pass
    if not ok:
        partial.unlink(missing_ok=True)
        raise RuntimeError("encrypted ZIP does not match the plain ZIP")
    partial.replace(out_zip)
    return out_zip


def build(repo: Path, out: Path, team_code: str | None, part4_source: Path | None = None) -> tuple[Path, list[Finding]]:
    out.mkdir(parents=True, exist_ok=True)
    package = stage(repo, out, team_code, part4_source)
    findings = check_report(repo / MIDTERM_SOURCE / "report.tex", package / "report.pdf")
    findings += validate(package)
    if not team_code:
        findings.append(Finding(PENDING, "package", "registered team code not given; folder is named TEAMCODE_midterm"))
    files = {p.relative_to(package).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(package.rglob("*")) if p.is_file()}
    (out / "extra_files" / "BUILD_INFO.json").write_text(
        json.dumps({"package": package.name, "files": files, "findings": [asdict(x) for x in findings]},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    return package, findings
