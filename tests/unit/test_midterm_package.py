"""Tests for the mid-term submission packager (staging layout and rule checks).

Rules: docs/references/rime-midterm-submission-guidelines.pdf sections 1.3, 2.1-2.3 and 5.
Fixtures are synthetic and built in a temporary directory; the last test class
stages the real `contributed/` tree read-only.
"""
from __future__ import annotations

import csv
import json
import struct
import sys
import tempfile
import unittest
import wave
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rime.pipeline.midterm_package import (  # noqa: E402
    FAIL, FORBIDDEN, OK, PENDING, build, check_report, parse_speaker_text, pdf_info_value, pdf_page_count,
    make_zip, stage, validate, validate_part2, validate_part4, validate_results, validate_tree, wav_info,
    write_plain_wav, zip_name,
)

LANG_NAME = {"hi": "Hindi", "ta": "Tamil", "en": "English"}
SENTENCE = "this is a short everyday sentence with nine words"
ENCODER_TAG = b"INFOISFT" + struct.pack("<I", 13) + b"Lavf63.1.102\x00\x00"


def write_wav(path: Path, seconds: float, rate: int = 16000, channels: int = 1, width: int = 2,
              list_chunk: bytes | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(b"\x01\x00" * (int(seconds * rate) * channels * width // 2))
    if list_chunk is not None:
        raw = path.read_bytes()
        chunk = b"LIST" + struct.pack("<I", len(list_chunk)) + list_chunk
        path.write_bytes(raw[:4] + struct.pack("<I", len(raw) - 8 + len(chunk)) + raw[8:] + chunk)


def write_csv(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def read_rows(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def read_dicts(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def speaker_text(enroll: str, refs: dict[str, list[str]]) -> str:
    out = [f"{LANG_NAME[enroll]} Enrollment Script – Advanced 30-Second Version", "", "an enrollment paragraph", ""]
    for lang, sentences in refs.items():
        out += [f"{LANG_NAME[lang]} Reference Sentences – Part 2 Speaker Evaluation", ""]
        out += [f"{i}. {s}" for i, s in enumerate(sentences, 1)] + [""]
    return "\r\n".join(out)


def make_repo(root: Path, part4: bool = True) -> Path:
    """A minimal `contributed/` tree that satisfies every rule."""
    c = root / "contributed"
    src = root / "submission" / "midterm" / "source"
    write_csv(src / "results.csv", [
        ["track", "part", "language", "system", "measure", "value", "n_items"],
        ["1", "1", "mai", "baseline", "pipeline_precision", "0.28", "50"],
        ["1", "1", "mai", "current", "pipeline_precision", "0.50", "50"],
        ["1", "2", "hi", "baseline", "speaker_similarity", "0.9", "60"],
        ["1", "2", "hi", "current", "speaker_similarity", "0.9", "60"],
        ["1", "3", "hi-en", "baseline", "facts_and_names", "0.5", "50"],
        ["1", "3", "hi-en", "current", "facts_and_names", "0.6", "50"],
        ["1", "4", "hi", "baseline", "word_identification", "0.8", "5"],
        ["1", "4", "hi", "current", "word_identification", "0.8", "5"],
    ])
    (src / "report.tex").write_text("\\newcommand{\\reportversion}{v1}\nTeam 9984\n", encoding="utf-8")
    # Part 1
    write_csv(c / "part_1" / "inputs" / "sentences.csv",
              [["sentence_id", "text"]] + [[f"mai-{i:03d}", "हम गाम सँ आबि रहल छी।"] for i in range(1, 101)])
    (c / "part_1" / "README.md").write_text("internal", encoding="utf-8")
    # Part 2
    for n, enroll in ((1, "ta"), (2, "en"), (3, "hi")):
        others = [l for l in ("hi", "ta", "en") if l != enroll]
        (c / "part_2" / "inputs").mkdir(parents=True, exist_ok=True)
        (c / "part_2" / "inputs" / f"Speaker{n}.txt").write_text(
            speaker_text(enroll, {l: [SENTENCE] * 10 for l in others}), encoding="utf-8")
        write_wav(c / "part_2" / "inputs" / f"Speaker_{n}" / f"_{LANG_NAME[enroll]}_enrollment_audio.wav", 12.0)
        for lang in others:
            for i in range(1, 11):
                write_wav(c / "part_2" / "answers" / f"Speaker_{n}" / f"{LANG_NAME[lang]}_reference_{i}.wav", 0.5,
                          list_chunk=ENCODER_TAG)
    (c / "part_2" / "inputs" / ".gitkeep").write_text("", encoding="utf-8")
    # Part 3
    for lang, text in (("hi", "Rahul ji, aapka payment ho gaya hai"), ("ta", "ராகுல், உங்கள் payment ஆச்சு")):
        write_csv(c / "part_3" / "inputs" / f"replies_{lang}.csv",
                  [["reply_id", "language", "text"]] + [[f"{lang}_{i:03d}", f"{lang}-en", text] for i in range(1, 51)])
        rows = [{"reply_id": f"{lang}_{i:03d}", "language": f"{lang}-en", "entities": [
            {"entity_id": "e1", "type": "name", "surface": "Rahul", "name_recording_path": "names/rahul.wav"},
            {"entity_id": "e2", "type": "amount", "surface": "₹5", "accepted_readings": ["five rupees"]}]}
            for i in range(1, 51)]
        (c / "part_3" / "answers").mkdir(parents=True, exist_ok=True)
        (c / "part_3" / "answers" / f"readings_{lang}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    write_wav(c / "part_3" / "answers" / "names" / "rahul.wav", 1.2)
    (c / "part_3" / "internal").mkdir(parents=True, exist_ok=True)
    (c / "part_3" / "internal" / "notes.csv").write_text("internal only", encoding="utf-8")
    if part4:
        make_part4_delivery(c / "part_4")
    return root


def make_part4(p4: Path, clips_per_lang: int = 100, systems=("tts_a", "tts_b", "tts_c", "human"), pairs: int = 20) -> None:
    """A Part 4 folder already in the submitted layout (what `validate_part4` reads)."""
    manifest = [["clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast"]]
    meta = [["clip_id", "system_id", "text_id"]]
    for lang in ("hi", "ta"):
        write_wav(p4 / "inputs" / "references" / f"{lang}_speaker.wav", 6.0)
        for i in range(clips_per_lang):
            clip_id = f"{lang}_{i:04d}"
            text_id = f"{lang}_t{i // len(systems):02d}"
            write_wav(p4 / "inputs" / "clips" / f"{clip_id}.wav", 0.4)
            pair = i < pairs
            manifest.append([clip_id, f"clips/{clip_id}.wav", lang, "the intended text",
                             f"references/{lang}_speaker.wav", "pal" if pair else "", "phal" if pair else ""])
            meta.append([clip_id, systems[i % len(systems)], text_id])
    write_csv(p4 / "inputs" / "manifest.csv", manifest)
    write_csv(p4 / "answers" / "clip_metadata.csv", meta)


def make_part4_delivery(p4: Path, texts_per_lang: int = 25) -> None:
    """Part 4 as the team delivered it: language names, an `inputs/` path
    prefix, source systems in IDs and folders, encoder tags and unused files."""
    systems = (("DHVAANI_05", "dhvaani_05"), ("INDICF5", "indicf5"),
               ("PART2_TTS", "part2_tts"), ("HUMAN_RECORDING", "human_recordings"))
    manifest = [["clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast"]]
    meta = [["clip_id", "system_id", "text_id"]]
    for code, name in (("HI", "Hindi"), ("TA", "Tamil")):
        ref = f"inputs/reference/{name}/{code}_REF_01.wav"
        write_wav(p4 / ref, 6.0, rate=44100, list_chunk=ENCODER_TAG)
        (p4 / "inputs" / "reference" / name / f"{code}_REF_01.txt").write_text("reference transcript", encoding="utf-8")
        for t in range(1, texts_per_lang + 1):
            text_id = f"{code}_{t:03d}"
            for tag, folder in systems:
                rel = f"inputs/audio/{name}/{folder}/{text_id}.wav"
                write_wav(p4 / rel, 0.4, rate=24000, list_chunk=ENCODER_TAG)
                pair = t <= 5
                manifest.append([f"{text_id}__{tag}", rel, name, f"text {text_id}", ref,
                                 "pal" if pair else "", "phal" if pair else ""])
                meta.append([f"{text_id}__{tag}", tag.lower(), text_id])
            (p4 / "inputs" / "audio" / name / "human_recordings" / f"{text_id}.m4a").write_bytes(b"m4a")
    write_csv(p4 / "inputs" / "manifest.csv", manifest)
    # answers rows are deliberately in a different order from the manifest rows
    write_csv(p4 / "answers" / "clip_metadata.csv", [meta[0]] + list(reversed(meta[1:])))


def fake_pdf(path: Path, pages: int, info: dict[str, str], compressed: bool = False) -> None:
    objs = b"<< /Type /Pages /Count %d >>\n" % pages + b"".join(b"<< /Type /Page /Parent 1 0 R >>\n" for _ in range(pages))
    info_dict = b"<< " + b" ".join(b"/%s (%s)" % (k.encode(), v.encode()) for k, v in info.items()) + b" >>\n"
    if compressed:
        objs = b"1 0 obj\n<< /Type /ObjStm >>\nstream\n" + zlib.compress(objs) + b"\nendstream\nendobj\n"
    path.write_bytes(b"%PDF-1.5\n" + objs + info_dict + b"%%EOF\n")


def levels(findings, level):
    return [f for f in findings if f.level == level]


class StageAndValidate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.repo_tmp.cleanup)
        cls.repo = make_repo(Path(cls.repo_tmp.name) / "repo")  # read-only for every test below

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "out"
        self.out.mkdir()

    def staged(self):
        return stage(self.repo, self.out, "9984")

    def test_layout_matches_the_guidelines_and_extras_go_outside(self):
        package = self.staged()
        self.assertEqual(package.name, "9984_midterm")
        self.assertEqual({p.name for p in package.iterdir()}, {"results.csv", "test_set"})
        self.assertEqual({p.name for p in (package / "test_set").iterdir()}, {"part1", "part2", "part3", "part4"})
        names = {p.name for p in package.rglob("*")}
        self.assertFalse(names & {"README.md", ".gitkeep", "internal", "notes.csv", "Speaker1.txt", "BUILD_INFO.json"})
        self.assertFalse([p for p in package.rglob("*") if p.suffix in (".m4a", ".txt")])
        extra = self.out / "extra_files"
        for rel in ("part1/README.md", "part2/Speaker1.txt", "part3/internal/notes.csv", "part4/clip_id_map.csv",
                    "part4/not_in_manifest/inputs/audio/Hindi/human_recordings/HI_001.m4a",
                    "part4/not_in_manifest/inputs/reference/Tamil/TA_REF_01.txt"):
            self.assertTrue((extra / rel).is_file(), rel)

    def test_part2_text_becomes_csv_and_audio_keeps_its_mapping(self):
        p2 = self.staged() / "test_set" / "part2"
        self.assertEqual(sorted(p.relative_to(p2 / "inputs").as_posix() for p in (p2 / "inputs").rglob("*") if p.is_file()),
                         ["enrollment_clips/Speaker_1_Tamil.wav", "enrollment_clips/Speaker_2_English.wav",
                          "enrollment_clips/Speaker_3_Hindi.wav", "sentences.csv"],
                         "no enrollment.csv, clips in enrollment_clips/")
        sentences = read_dicts(p2 / "inputs/sentences.csv")
        enroll = sorted({(s["speaker_id"], s["enrollment_language"], s["enrollment_audio_path"]) for s in sentences})
        self.assertEqual(enroll, [("Speaker_1", "ta", "enrollment_clips/Speaker_1_Tamil.wav"),
                                  ("Speaker_2", "en", "enrollment_clips/Speaker_2_English.wav"),
                                  ("Speaker_3", "hi", "enrollment_clips/Speaker_3_Hindi.wav")])
        self.assertEqual({p.name for p in (p2 / "answers").iterdir()}, {"reference_recordings"})
        self.assertEqual({p.name for p in (p2 / "answers/reference_recordings").iterdir()},
                         {"Speaker_1", "Speaker_2", "Speaker_3"})
        for _, _, path in enroll:
            self.assertEqual((p2 / "inputs" / path).read_bytes()[:4], b"RIFF")
        self.assertEqual(len(sentences), 60)
        self.assertEqual(len({s["sentence_id"] for s in sentences}), 60)
        for s in sentences:
            self.assertTrue((p2 / "answers" / s["reference_audio_path"]).exists(), s)
        third = next(s for s in sentences if s["sentence_id"] == "Speaker_1_hi_03")
        self.assertEqual(third["reference_audio_path"], "reference_recordings/Speaker_1/Hindi_reference_3.wav")

    def test_part3_files_are_renamed_and_name_paths_follow(self):
        p3 = self.staged() / "test_set" / "part3" / "answers"
        self.assertEqual({p.name for p in p3.iterdir()},
                         {"accepted_readings_hi.jsonl", "accepted_readings_ta.jsonl", "name_recordings"})
        self.assertTrue((p3 / "name_recordings/rahul.wav").is_file())
        for lang in ("hi", "ta"):
            src = (self.repo / "contributed/part_3/answers" / f"readings_{lang}.jsonl").read_text(encoding="utf-8")
            out = (p3 / f"accepted_readings_{lang}.jsonl").read_text(encoding="utf-8")
            self.assertEqual(out, src.replace('"names/', '"name_recordings/'), "only the name path prefix changes")
            for row in map(json.loads, filter(None, out.splitlines())):
                for e in row["entities"]:
                    if e["type"] == "name":
                        self.assertTrue((p3 / e["name_recording_path"]).is_file(), e)

    def test_part3_name_path_outside_name_recordings_fails(self):
        package = self.staged()
        path = package / "test_set/part3/answers/accepted_readings_hi.jsonl"
        path.write_text(path.read_text(encoding="utf-8").replace('"name_recordings/', '"names/'), encoding="utf-8")
        fails = [f for f in levels(validate(package), FAIL) if f.where.startswith("part3")]
        self.assertTrue(fails and all("must be under name_recordings/" in f.message for f in fails), fails)

    def test_part4_is_rewritten_without_the_source_system_in_inputs(self):
        p4 = self.staged() / "test_set" / "part4"
        clips = read_dicts(p4 / "inputs/manifest.csv")
        meta = {m["clip_id"]: m for m in read_dicts(p4 / "answers/clip_metadata.csv")}
        self.assertEqual(len(clips), 200)
        self.assertEqual({c["language"] for c in clips}, {"hi", "ta"})
        for c in clips:
            self.assertRegex(c["clip_id"], r"^(hi|ta)_\d{4}$")
            self.assertEqual(c["audio_path"], f"clips/{c['clip_id']}.wav")
            self.assertEqual(c["reference_audio_path"], f"references/{c['language']}_ref_01.wav")
            self.assertTrue((p4 / "inputs" / c["audio_path"]).is_file())
        # the join to the answers file is by clip ID: the delivered metadata is in reverse row order
        id_map = {r["delivered_clip_id"]: r["submitted_clip_id"] for r in read_dicts(self.out / "extra_files/part4/clip_id_map.csv")}
        self.assertEqual(len(set(id_map.values())), 200)
        for old, new in id_map.items():
            text_id, tag = old.split("__")
            self.assertEqual((meta[new]["text_id"], meta[new]["system_id"]), (text_id, tag.lower()))
        text_of = {c["clip_id"]: c["text"] for c in clips}
        self.assertEqual(text_of[id_map["HI_003__INDICF5"]], "text HI_003")
        # consecutive submitted IDs must not walk through one system
        first_ten = [meta[f"hi_{i:04d}"]["system_id"] for i in range(1, 11)]
        self.assertGreater(len(set(first_ten)), 1)

    def test_part4_audio_samples_are_kept_and_metadata_chunks_dropped(self):
        package = self.staged()
        id_map = {r["delivered_clip_id"]: r for r in read_dicts(self.out / "extra_files/part4/clip_id_map.csv")}
        row = id_map["TA_002__DHVAANI_05"]
        src = self.repo / "contributed/part_4" / row["delivered_audio_path"]
        dst = package / "test_set/part4/inputs/clips" / f"{row['submitted_clip_id']}.wav"
        with wave.open(str(src)) as a, wave.open(str(dst)) as b:
            self.assertEqual(a.getparams()[:4], b.getparams()[:4])
            self.assertEqual(a.readframes(a.getnframes()), b.readframes(b.getnframes()))
        self.assertTrue(wav_info(src)["extra_chunks"])
        self.assertEqual(wav_info(dst)["extra_chunks"], [])

    def test_source_tree_is_not_modified(self):
        before = sorted((p.relative_to(self.repo).as_posix(), p.stat().st_size) for p in self.repo.rglob("*") if p.is_file())
        self.staged()
        after = sorted((p.relative_to(self.repo).as_posix(), p.stat().st_size) for p in self.repo.rglob("*") if p.is_file())
        self.assertEqual(before, after)

    def test_complete_package_has_no_failures(self):
        findings = validate(self.staged())
        self.assertEqual(levels(findings, FAIL), [])
        self.assertEqual(levels(findings, PENDING), [])
        self.assertTrue(levels(findings, OK))

    def test_part4_can_come_from_a_separate_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp) / "repo", part4=False)
            make_part4_delivery(Path(tmp) / "delivered")
            package = stage(repo, self.out, "9984", part4_source=Path(tmp) / "delivered")
            self.assertEqual(levels(validate_part4(package / "test_set/part4"), FAIL), [])
            self.assertEqual(len(list((package / "test_set/part4/inputs/clips").glob("*.wav"))), 200)

    def test_restaging_replaces_only_its_own_output(self):
        build(self.repo, self.out, "0000")
        build(self.repo, self.out, "9984")
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["9984_midterm", "extra_files"])
        foreign = Path(self.tmp.name) / "foreign"
        (foreign / "9984_midterm").mkdir(parents=True)
        with self.assertRaises(RuntimeError):
            stage(self.repo, foreign, "9984")

    def test_missing_team_code_and_missing_pdf_are_pending(self):
        package, findings = build(self.repo, self.out, None)
        self.assertEqual(package.name, "TEAMCODE_midterm")
        pending = " | ".join(f"{f.where}: {f.message}" for f in levels(findings, PENDING))
        self.assertIn("team code", pending)
        self.assertIn("report.pdf: compile report.tex", pending)
        info = json.loads((self.out / "extra_files" / "BUILD_INFO.json").read_text(encoding="utf-8"))
        self.assertIn("test_set/part1/inputs/sentences.csv", info["files"])

    def test_a_compiled_report_is_copied_into_the_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp) / "repo", part4=False)
            fake_pdf(repo / "submission/midterm/source/report.pdf", 7, {"MainContentPages": "6", "ReportVersion": "v1"})
            package, findings = build(repo, self.out, "9984")
            self.assertTrue((package / "report.pdf").is_file())
            self.assertEqual({p.name for p in package.iterdir()}, {"report.pdf", "results.csv", "test_set"})
            self.assertTrue(any(f.where == "report.pdf" for f in levels(findings, OK)))


class RuleViolations(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def package(self, mutate=None):
        repo = make_repo(self.root / "repo", part4=False)
        if mutate:
            mutate(repo / "contributed")
        out = self.root / "out"
        out.mkdir()
        return stage(repo, out, "9984")

    def test_reference_sentence_over_twenty_words_fails(self):
        def mutate(c):
            long = " ".join(["word"] * 21)
            (c / "part_2/inputs/Speaker3.txt").write_text(
                speaker_text("hi", {"ta": [SENTENCE] * 10, "en": [SENTENCE, long] + [SENTENCE] * 8}), encoding="utf-8")
        fails = levels(validate_part2(self.package(mutate) / "test_set/part2"), FAIL)
        self.assertEqual([(f.where, f.message) for f in fails], [("part2 Speaker_3_en_02", "21 words (rule: 5-20)")])

    def test_enrollment_outside_ten_to_thirty_seconds_fails(self):
        fails = levels(validate_part2(self.package(
            lambda c: write_wav(c / "part_2/inputs/Speaker_1/_Tamil_enrollment_audio.wav", 5.0)) / "test_set/part2"), FAIL)
        self.assertTrue(any("outside 10-30 s" in f.message for f in fails))

    def test_part2_stray_input_audio_and_conflicting_enrollment_fail(self):
        p2 = self.package(lambda c: None) / "test_set/part2"
        write_wav(p2 / "inputs/enrollment_clips/stray.wav", 12.0)
        sent = p2 / "inputs/sentences.csv"
        text = sent.read_text(encoding="utf-8").splitlines()
        text[1] = text[1].replace("enrollment_clips/Speaker_1_Tamil.wav", "enrollment_clips/Speaker_1_other.wav")
        sent.write_text("\n".join(text) + "\n", encoding="utf-8")
        msgs = [(f.where, f.message) for f in levels(validate_part2(p2), FAIL)]
        self.assertIn(("part2/inputs/enrollment_clips/stray.wav", "audio in inputs/ is not any speaker's enrollment clip"), msgs)
        self.assertTrue(any(w == "part2 Speaker_1" and "disagree on the enrollment clip" in m for w, m in msgs), msgs)

    def test_part2_wrong_sentence_columns_fail(self):
        p2 = self.package(lambda c: None) / "test_set/part2"
        (p2 / "inputs/sentences.csv").write_text("speaker_id,language,text\nSpeaker_1,hi,x\n", encoding="utf-8")
        self.assertEqual([f.where for f in levels(validate_part2(p2), FAIL)], ["part2/inputs/sentences.csv"])

    def test_wrong_audio_format_fails(self):
        def mutate(c):
            write_wav(c / "part_2/answers/Speaker_1/Hindi_reference_1.wav", 0.5, rate=8000)
            write_wav(c / "part_2/answers/Speaker_1/Hindi_reference_2.wav", 0.5, channels=2)
        fails = levels(validate_part2(self.package(mutate) / "test_set/part2"), FAIL)
        self.assertEqual(sum("must be mono WAV" in f.message for f in fails), 2)

    def test_fewer_than_ten_references_or_missing_recording_fails(self):
        def mutate(c):
            (c / "part_2/inputs/Speaker2.txt").write_text(
                speaker_text("en", {"hi": [SENTENCE] * 10, "ta": [SENTENCE] * 9}), encoding="utf-8")
            (c / "part_2/answers/Speaker_1/English_reference_4.wav").unlink()
        fails = levels(validate_part2(self.package(mutate) / "test_set/part2"), FAIL)
        self.assertTrue(any("9 ta reference sentences" in f.message for f in fails))
        self.assertTrue(any("reference recording missing" in f.message for f in fails))
        self.assertTrue(any("has no sentence text" in f.message for f in fails), "the tenth Tamil WAV is now an orphan")

    def test_identifying_wav_metadata_fails(self):
        def mutate(c):
            write_wav(c / "part_3/answers/names/rahul.wav", 1.2,
                      list_chunk=b"INFOIART" + struct.pack("<I", 12) + b"Speaker Name")
        findings = validate(self.package(mutate))
        self.assertTrue(any("unexpected WAV metadata" in f.message for f in levels(findings, FAIL)))

    def test_missing_part4_is_pending_not_a_silent_pass(self):
        findings = validate(self.package())
        self.assertTrue(any(f.where == "part4" for f in levels(findings, PENDING)))
        self.assertEqual(levels(findings, FAIL), [])

    def test_part4_coverage_rules(self):
        cases = {
            "99 clips": dict(clips_per_lang=99),
            "151 clips": dict(clips_per_lang=151),
            "19 minimal-pair items": dict(pairs=19),
            "at least three TTS systems plus human": dict(systems=("tts_a", "tts_b", "human")),
        }
        for expected, kwargs in cases.items():
            with self.subTest(expected), tempfile.TemporaryDirectory() as tmp:
                make_part4(Path(tmp), **kwargs)
                fails = levels(validate_part4(Path(tmp)), FAIL)
                self.assertTrue(any(expected in f.message for f in fails), [f.message for f in fails])

    def test_part4_needs_tts_only_set_to_include_human(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_part4(Path(tmp), systems=("tts_a", "tts_b", "tts_c"))
            fails = levels(validate_part4(Path(tmp)), FAIL)
            self.assertTrue(any("plus human recordings" in f.message for f in fails))

    def test_part4_clip_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            p4 = Path(tmp)
            make_part4(p4)
            write_wav(p4 / "inputs/clips/hi_0000.wav", 21.0)
            (p4 / "inputs/clips/hi_0001.wav").unlink()
            write_wav(p4 / "inputs/clips/hi_0005.wav", 0.4, list_chunk=ENCODER_TAG)
            (p4 / "inputs/clips/notes.txt").write_text("stray", encoding="utf-8")
            rows = read_rows(p4 / "inputs/manifest.csv")
            rows[3][4] = ""            # hi_0002 loses its speaker reference
            rows[4][6] = ""            # hi_0003 has target_word without contrast
            rows[5][2] = "Hindi"       # hi_0004 uses a language name
            write_csv(p4 / "inputs/manifest.csv", rows)
            messages = " | ".join(f"{f.where}: {f.message}" for f in levels(validate_part4(p4), FAIL))
            for expected in ("outside 0.2-20 s", "clip missing", "no reference_audio_path", "filled together",
                             "language must be hi or ta", "unexpected WAV metadata", "not used by the manifest"):
                self.assertIn(expected, messages)

    def test_part4_source_system_must_stay_out_of_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p4 = Path(tmp)
            make_part4(p4)
            rows = read_rows(p4 / "inputs/manifest.csv")
            write_csv(p4 / "inputs/manifest.csv", [r + ["system_id"] if i == 0 else r + ["tts_a"] for i, r in enumerate(rows)])
            self.assertTrue(any("columns must be" in f.message for f in levels(validate_part4(p4), FAIL)))
        with tempfile.TemporaryDirectory() as tmp:
            p4 = Path(tmp)
            make_part4(p4)
            rows = read_rows(p4 / "inputs/manifest.csv")
            meta = read_rows(p4 / "answers/clip_metadata.csv")
            rows[1][0] = meta[1][0] = "hi_tts_a_0000"
            write_csv(p4 / "inputs/manifest.csv", rows)
            write_csv(p4 / "answers/clip_metadata.csv", meta)
            self.assertTrue(any("name the source system" in f.message for f in levels(validate_part4(p4), FAIL)))

    def test_part4_same_text_must_share_one_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            p4 = Path(tmp)
            make_part4(p4)
            write_wav(p4 / "inputs/references/other.wav", 3.0)
            rows = read_rows(p4 / "inputs/manifest.csv")
            rows[1][4] = "references/other.wav"
            write_csv(p4 / "inputs/manifest.csv", rows)
            self.assertTrue(any("different speaker references" in f.message for f in levels(validate_part4(p4), FAIL)))

    def test_identifying_strings_and_stray_files_fail(self):
        package = self.package()
        (package / "test_set/part1/inputs/notes.txt").write_text("recorded at IIT campus", encoding="utf-8")
        (package / "test_set/part2/.DS_Store").write_text("", encoding="utf-8")
        (package / "extra.docx").write_text("", encoding="utf-8")
        messages = " | ".join(f"{f.where}: {f.message}" for f in levels(validate_tree(package), FAIL))
        self.assertIn("identifying string", messages)
        self.assertIn("stray file", messages)
        self.assertIn("extra files are penalised", messages)

    def test_results_checks(self):
        package = self.package()
        path = package / "results.csv"
        rows = read_rows(path)
        write_csv(path, rows + [["1", "1", "mai", "current", "voice", "", ""]])
        self.assertEqual([f.message for f in levels(validate_results(path), PENDING)],
                         ["awaited value: 1,1,mai,current,voice"])
        write_csv(path, rows + [["1", "2", "mai", "current", "naturalness", "3.1", "5"],
                                ["1", "2", "hi", "current", "naturalness", "3.1", ""]])
        messages = " | ".join(f.message for f in levels(validate_results(path), FAIL))
        self.assertIn("invalid identifiers", messages)
        self.assertIn("filled together", messages)
        write_csv(path, [r for r in rows if not (r[1] == "4" and r[3] == "current")])
        self.assertTrue(any("Part 4 has no current number" in f.message for f in levels(validate_results(path), FAIL)))
        write_csv(path, [["part", "value"]])
        self.assertTrue(levels(validate_results(path), FAIL))


class ReportChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tex = Path(self.tmp.name) / "report.tex"
        self.pdf = Path(self.tmp.name) / "report.pdf"
        self.tex.write_text("% internal note: IIT\n\\newcommand{\\reportversion}{2026-11-12a}\nTeam 9984 reports.\n",
                            encoding="utf-8")

    def test_team_code_is_allowed_but_the_institute_is_not(self):
        self.assertIsNone(FORBIDDEN.search("Team 9984"))
        self.assertIsNotNone(FORBIDDEN.search("IIT_9984"))
        self.assertEqual(levels(check_report(self.tex, self.pdf), FAIL), [], "a comment line is not shipped text")
        self.tex.write_text(self.tex.read_text(encoding="utf-8") + "Our lab at IIT.\n", encoding="utf-8")
        self.assertTrue(any("identifying string" in f.message for f in levels(check_report(self.tex, self.pdf), FAIL)))

    def test_missing_pdf_and_pending_items_are_pending(self):
        self.tex.write_text(self.tex.read_text(encoding="utf-8") + "\\pending{voice numbers}\n", encoding="utf-8")
        pending = [f.message for f in levels(check_report(self.tex, self.pdf), PENDING)]
        self.assertEqual(pending[0], "Pending: voice numbers")
        self.assertIn("compile report.tex", pending[1])
        self.assertEqual(check_report(Path(self.tmp.name) / "none.tex", self.pdf)[0].message, "report source is missing")

    def test_page_limit_uses_main_content_pages_not_total_pages(self):
        for compressed in (False, True):
            with self.subTest(compressed=compressed):
                fake_pdf(self.pdf, 8, {"MainContentPages": "6", "ReportVersion": "2026-11-12a"}, compressed)
                findings = check_report(self.tex, self.pdf)
                self.assertEqual(levels(findings, FAIL), [])
                self.assertEqual(levels(findings, OK)[0].message, "main content 6 pages (limit 6); 8 pages with references")
        fake_pdf(self.pdf, 9, {"MainContentPages": "7", "ReportVersion": "2026-11-12a"})
        self.assertTrue(any("main content is 7 pages" in f.message for f in levels(check_report(self.tex, self.pdf), FAIL)))

    def test_stale_or_unmarked_pdf_and_author_metadata_fail(self):
        fake_pdf(self.pdf, 7, {"MainContentPages": "6", "ReportVersion": "older"})
        self.assertTrue(any("recompile" in f.message for f in levels(check_report(self.tex, self.pdf), FAIL)))
        fake_pdf(self.pdf, 7, {"ReportVersion": "2026-11-12a"})
        self.assertTrue(any("cannot read the main-content page count" in f.message
                            for f in levels(check_report(self.tex, self.pdf), FAIL)))
        fake_pdf(self.pdf, 7, {"MainContentPages": "6", "ReportVersion": "2026-11-12a", "Author": "Someone"})
        self.assertTrue(any("author" in f.message for f in levels(check_report(self.tex, self.pdf), FAIL)))
        fake_pdf(self.pdf, 7, {"MainContentPages": "6", "ReportVersion": "2026-11-12a", "Author": ""})
        self.assertEqual(levels(check_report(self.tex, self.pdf), FAIL), [])

    def test_pdf_helpers(self):
        fake_pdf(self.pdf, 3, {"MainContentPages": "2"}, compressed=True)
        self.assertEqual(pdf_page_count(self.pdf), 3)
        self.assertEqual(pdf_info_value(self.pdf, "MainContentPages"), "2")
        self.assertIsNone(pdf_info_value(self.pdf, "ReportVersion"))


class SubmissionZip(unittest.TestCase):
    """make_zip: the outer ZIP layout, the inner test_set.zip and refusal cases."""

    @classmethod
    def setUpClass(cls):
        cls.repo_tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.repo_tmp.cleanup)
        cls.repo = make_repo(Path(cls.repo_tmp.name) / "repo")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "out").mkdir()
        self.package = stage(self.repo, self.root / "out", "9984")
        (self.package / "report.pdf").write_bytes(b"%PDF-1.5 test")

    def test_name_follows_the_organiser_instruction(self):
        self.assertEqual(zip_name("9984"), "9984_Rime.zip")

    def test_outer_and_inner_layout_and_bytes(self):
        import io
        import zipfile

        out = make_zip(self.package, self.root / "sub" / "9984_Rime.zip")
        self.assertFalse(out.with_name(out.name + ".partial").exists())
        with zipfile.ZipFile(out) as z:
            self.assertEqual(z.namelist(), ["report.pdf", "results.csv", "test_set.zip"])
            self.assertEqual(z.read("report.pdf"), b"%PDF-1.5 test")
            inner = zipfile.ZipFile(io.BytesIO(z.read("test_set.zip")))
        names = inner.namelist()
        self.assertEqual({n.split("/")[0] for n in names}, {"part1", "part2", "part3", "part4"})
        self.assertNotIn("part1/answers/", names, "the guidelines give Part 1 inputs/ only")
        for folder in ("part1/inputs/", "part2/inputs/enrollment_clips/", "part2/answers/reference_recordings/",
                       "part3/answers/name_recordings/",
                       "part4/answers/"):
            self.assertIn(folder, names)
        files = sorted(p for p in (self.package / "test_set").rglob("*") if p.is_file())
        self.assertEqual(len([n for n in names if not n.endswith("/")]), len(files))
        for p in files:
            self.assertEqual(inner.read(p.relative_to(self.package / "test_set").as_posix()), p.read_bytes())

    def test_password_protection_round_trips_and_rejects_wrong_password(self):
        import zipfile

        from rime.pipeline.midterm_package import _bsdtar, protect_zip

        if _bsdtar() is None:
            self.skipTest("no libarchive tar on this machine; encryption path not verified here")
        plain = make_zip(self.package, self.root / "p" / "plain.zip")
        out = protect_zip(plain, self.root / "sub" / "9984_Rime.zip", "s3cret pw")
        with zipfile.ZipFile(out) as e, zipfile.ZipFile(plain) as p:
            self.assertEqual(e.namelist(), ["report.pdf", "results.csv", "test_set.zip"])
            self.assertTrue(all(i.flag_bits & 1 for i in e.infolist()), "every entry is encrypted")
            for n in p.namelist():
                self.assertEqual(e.read(n, pwd=b"s3cret pw"), p.read(n))
            for wrong in (b"wrong", b"s3cret pwx", b"x", b"S3cret pw"):
                with self.assertRaises((RuntimeError, zipfile.BadZipFile), msg=wrong):
                    e.read("results.csv", pwd=wrong)
        self.assertFalse(out.with_name(out.name + ".partial").exists())
        with self.assertRaises(ValueError):
            protect_zip(plain, self.root / "x.zip", "")

    def test_test_set_zip_alone_matches_the_one_inside_the_submission(self):
        import io
        import zipfile

        from rime.pipeline.midterm_package import make_test_set_zip

        alone = make_test_set_zip(self.package / "test_set", self.root / "repair" / "test_set.zip")
        self.assertEqual(alone.name, "test_set.zip")
        self.assertFalse(alone.with_name("test_set.zip.partial").exists())
        outer = make_zip(self.package, self.root / "o" / "x.zip")
        with zipfile.ZipFile(outer) as z:
            self.assertEqual(z.read("test_set.zip"), alone.read_bytes(), "same bytes as the submitted inner zip")
        names = zipfile.ZipFile(io.BytesIO(alone.read_bytes())).namelist()
        self.assertEqual({n.split("/")[0] for n in names}, {"part1", "part2", "part3", "part4"})

    def test_test_set_zip_name_carries_the_team_code(self):
        from rime.pipeline.midterm_package import test_set_zip_name

        self.assertEqual(test_set_zip_name("9984"), "9984_test_set.zip")
        self.assertEqual(test_set_zip_name(None), "test_set.zip")

    def test_encrypted_test_set_zip_holds_exactly_the_test_set(self):
        import zipfile

        from rime.pipeline.midterm_package import _bsdtar, make_test_set_zip, protect_zip

        if _bsdtar() is None:
            self.skipTest("no libarchive tar on this machine; encryption path not verified here")
        plain = make_test_set_zip(self.package / "test_set", self.root / "p" / "test_set.zip")
        out = make_test_set_zip(self.package / "test_set", self.root / "repair" / "9984_test_set.zip", "s3cret pw")
        self.assertEqual(sorted(p.name for p in out.parent.iterdir()), ["9984_test_set.zip"],
                         "no .plain or .partial left beside it")
        with zipfile.ZipFile(out) as e, zipfile.ZipFile(plain) as p:
            self.assertEqual(e.namelist(), p.namelist(), "same entries, folders included, same order")
            self.assertEqual({n.split("/")[0] for n in e.namelist()}, {"part1", "part2", "part3", "part4"})
            entries = [i for i in e.infolist() if not i.is_dir()]
            self.assertTrue(entries and all(i.flag_bits & 1 for i in entries), "every file is encrypted")
            self.assertTrue(all(i.compress_type == zipfile.ZIP_DEFLATED for i in entries), "deflated, not stored")
            for i in entries:
                self.assertEqual(e.read(i.filename, pwd=b"s3cret pw"), p.read(i.filename))
            biggest = max(entries, key=lambda i: i.file_size).filename
            for wrong in (b"wrong", b"s3cret pwx", b"S3cret pw"):
                with self.assertRaises((RuntimeError, zipfile.BadZipFile), msg=wrong):
                    e.read(biggest, pwd=wrong)
        with self.assertRaisesRegex(ValueError, "unexpected entries"):
            protect_zip(plain, self.root / "x.zip", "pw")  # default layout is the submission ZIP's

    def test_test_set_zip_refuses_a_stray_top_level_item(self):
        from rime.pipeline.midterm_package import make_test_set_zip

        (self.package / "test_set" / "notes.txt").write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exactly part1-part4"):
            make_test_set_zip(self.package / "test_set", self.root / "t.zip")
        self.assertFalse((self.root / "t.zip").exists())

    def test_same_files_give_identical_zip_bytes(self):
        a = make_zip(self.package, self.root / "a" / "x.zip").read_bytes()
        b = make_zip(self.package, self.root / "b" / "x.zip").read_bytes()
        self.assertEqual(a, b)

    def test_refuses_missing_report_extra_item_or_hidden_file(self):
        (self.package / "report.pdf").unlink()
        with self.assertRaisesRegex(ValueError, "report.pdf"):
            make_zip(self.package, self.root / "z.zip")
        (self.package / "report.pdf").write_bytes(b"%PDF")
        (self.package / "notes.txt").write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unexpected items"):
            make_zip(self.package, self.root / "z.zip")
        (self.package / "notes.txt").unlink()
        (self.package / "test_set/part3/.DS_Store").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "hidden or system file"):
            make_zip(self.package, self.root / "z.zip")
        self.assertFalse((self.root / "z.zip").exists())


class Parsing(unittest.TestCase):
    def test_speaker_text_parses_enrollment_and_numbered_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "Speaker1.txt"
            p.write_text(speaker_text("ta", {"en": ["one two", "three four"], "hi": ["पाँच छह"]}), encoding="utf-8")
            parsed = parse_speaker_text(p)
            self.assertEqual(parsed["enrollment"], ("ta", "an enrollment paragraph"))
            self.assertEqual(parsed["references"], {"en": ["one two", "three four"], "hi": ["पाँच छह"]})
            p.write_text(speaker_text("ta", {"en": ["a b"]}).replace("1. a b", "2. a b"), encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_speaker_text(p)

    def test_wav_info_and_plain_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.wav"
            write_wav(p, 2.5, rate=22050, list_chunk=ENCODER_TAG)
            info = wav_info(p)
            self.assertEqual((info["channels"], info["rate"], info["bits"]), (1, 22050, 16))
            self.assertAlmostEqual(info["seconds"], 2.5, places=2)
            self.assertEqual(len(info["extra_chunks"]), 1)
            write_plain_wav(p, Path(tmp) / "plain" / "a.wav")
            plain = wav_info(Path(tmp) / "plain" / "a.wav")
            self.assertEqual(plain["extra_chunks"], [])
            self.assertAlmostEqual(plain["seconds"], 2.5, places=2)
            (Path(tmp) / "b.wav").write_bytes(b"not a wav file at all")
            with self.assertRaises(ValueError):
                wav_info(Path(tmp) / "b.wav")


class RealContributedTree(unittest.TestCase):
    """The repository's own test sets, staged read-only into a temporary folder."""

    # Open rule violations in delivered material that the team must decide on.
    # This set must be empty before the final upload.
    KNOWN_OPEN: set = set()

    @staticmethod
    def _pending_name_recordings() -> set:
        """Part 3 v4 names still marked to_record in the internal manifest.

        Each is an open, documented violation (no WAV yet). The set shrinks as the
        WAVs are added and the rows are marked recorded, and must be empty before
        test_set.zip is posted (DC-36).
        """
        p3 = REPO / "contributed" / "part_3"
        with (p3 / "internal" / "names_to_record.csv").open(encoding="utf-8", newline="") as f:
            pending = {r["name_slug"] for r in csv.DictReader(f) if r["status"] == "to_record"}
        out = set()
        for lang in ("hi", "ta"):
            for line in (p3 / "answers" / f"readings_{lang}.jsonl").read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                for e in row["entities"]:
                    slug = e.get("name_recording_path", "").split("/")[-1][:-4]
                    if e["type"] == "name" and slug in pending:
                        out.add((f"part3 {row['reply_id']}/{e['entity_id']}",
                                 f"name recording missing: name_recordings/{slug}.wav"))
        return out

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.package = stage(REPO, Path(cls.tmp.name), "9984")
        cls.findings = validate(cls.package)

    def test_only_documented_rule_violations_remain(self):
        fails = {(f.where, f.message) for f in levels(self.findings, FAIL)}
        self.assertEqual(fails, self.KNOWN_OPEN | self._pending_name_recordings())

    def test_parts_one_to_three_are_staged_in_the_required_layout(self):
        ts = self.package / "test_set"
        self.assertTrue((ts / "part1/inputs/sentences.csv").exists())
        self.assertEqual(len(list((ts / "part2/answers").rglob("*.wav"))), 60)
        self.assertEqual(len(list((ts / "part2/inputs").rglob("*.wav"))), 3)
        self.assertEqual(len(list((ts / "part2/answers/reference_recordings").rglob("*.wav"))), 60)
        # v5 name pool (DC-36 repair): one WAV per recorded name, never a stray one.
        with (REPO / "contributed/part_3/internal/names_to_record.csv").open(encoding="utf-8", newline="") as f:
            recorded = {r["name_slug"] for r in csv.DictReader(f) if r["status"] == "recorded"}
        self.assertEqual({p.stem for p in (ts / "part3/answers/name_recordings").glob("*.wav")}, recorded)
        self.assertEqual(len(recorded), 50)
        self.assertEqual({p.name for p in (ts / "part3/answers").iterdir()},
                         {"accepted_readings_hi.jsonl", "accepted_readings_ta.jsonl", "name_recordings"})
        self.assertEqual({p.name for p in (ts / "part3/inputs").iterdir()}, {"replies_hi.csv", "replies_ta.csv"})

    def test_report_source_passes_the_text_checks(self):
        findings = check_report(REPO / "submission" / "midterm" / "source" / "report.tex", Path(self.tmp.name) / "absent.pdf")
        self.assertEqual(levels(findings, FAIL), [])
        self.assertEqual([f.where for f in levels(findings, PENDING)], ["report.pdf"])


if __name__ == "__main__":
    unittest.main()
