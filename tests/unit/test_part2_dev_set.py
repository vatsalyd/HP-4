"""Tests for the Part 2 internal dev set config, validator and manifest builder."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rime.part2_voice.dev_set import (  # noqa: E402
    MANIFEST_COLUMNS, build_manifest, expected_files, load_config, recording_sheets, validate,
)

CONFIG_PATH = REPO / "configs/part2_voice/dev_set_v1.json"
CONTRIBUTED = REPO / "contributed/part_2/inputs"
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
TAMIL = re.compile(r"[஀-௿]")


def write_wav(path: Path, seconds: float, rate: int = 16000, channels: int = 1, width: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(b"\x00" * int(seconds * rate) * channels * width)


def make_complete_set(config: dict, root: Path) -> None:
    for spk, names in expected_files(config).items():
        for name in names:
            write_wav(root / spk / name, 20.0 if name == "enrollment.wav" else 4.0)


def _norm(s: str) -> str:
    s = re.sub(r"^\s*\d+\.\s*", "", s)
    return re.sub(r"[\s\W_]+", " ", s.lower()).strip()


class DevSetContent(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(CONFIG_PATH)

    def test_three_speakers_cover_all_enrollment_languages(self) -> None:
        enr = {s["enrollment_language"] for s in self.config["speakers"].values()}
        self.assertEqual(enr, {"hi", "ta", "en"})
        for spk, spec in self.config["speakers"].items():
            with self.subTest(spk=spk):
                self.assertEqual(set(spec["reference_languages"]) | {spec["enrollment_language"]}, {"hi", "ta", "en"})

    def test_ten_sentences_per_language_with_stable_ids(self) -> None:
        for lang, sents in self.config["sentences"].items():
            with self.subTest(lang=lang):
                self.assertEqual(list(sents), [f"{lang}_{i:02d}" for i in range(1, 11)])

    def test_sentences_are_five_to_twenty_words_without_digits(self) -> None:
        for lang, sents in self.config["sentences"].items():
            for sid, text in sents.items():
                with self.subTest(sid=sid):
                    self.assertTrue(5 <= len(text.split()) <= 20, text)
                    self.assertIsNone(re.search(r"[0-9०-९௦-௯]", text))

    def test_hindi_and_tamil_sentences_stay_in_their_own_script(self) -> None:
        for sid, text in self.config["sentences"]["hi"].items():
            with self.subTest(sid=sid):
                self.assertIsNotNone(DEVANAGARI.search(text))
                self.assertIsNone(re.search(r"[A-Za-z஀-௿]", text))
        for sid, text in self.config["sentences"]["ta"].items():
            with self.subTest(sid=sid):
                self.assertIsNotNone(TAMIL.search(text))
                self.assertIsNone(re.search(r"[A-Za-zऀ-ॿ]", text))

    def test_no_duplicate_sentences(self) -> None:
        texts = [t for s in self.config["sentences"].values() for t in s.values()]
        self.assertEqual(len(texts), len(set(texts)))

    def test_no_overlap_with_contributed_part2_sentences(self) -> None:
        """The dev set must be disjoint from the contributed test set."""
        if not CONTRIBUTED.exists():
            self.skipTest("contributed Part 2 inputs not present")
        contributed = set()
        for p in CONTRIBUTED.glob("Speaker*.txt"):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    contributed.add(_norm(line))
        for sents in self.config["sentences"].values():
            for sid, text in sents.items():
                with self.subTest(sid=sid):
                    self.assertNotIn(_norm(text), contributed)

    def test_enrollment_scripts_exist_for_each_enrollment_language(self) -> None:
        for lang in ("hi", "ta", "en"):
            with self.subTest(lang=lang):
                self.assertGreaterEqual(len(self.config["enrollment_scripts"][lang].split()), 30)


class DevSetSheets(unittest.TestCase):
    def test_each_sheet_lists_every_file_the_speaker_must_record(self) -> None:
        config = load_config(CONFIG_PATH)
        sheets = recording_sheets(config)
        for spk, names in expected_files(config).items():
            with self.subTest(spk=spk):
                for name in names:
                    self.assertIn(f"[{name}]", sheets[spk])


class DevSetValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(CONFIG_PATH)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "audio"
        make_complete_set(self.config, self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_complete_set_validates_and_builds_sixty_items(self) -> None:
        errors, _ = validate(self.config, self.root)
        self.assertEqual(errors, [])
        rows = build_manifest(self.config, self.root)
        self.assertEqual(len(rows), 60)
        self.assertEqual(list(rows[0]), MANIFEST_COLUMNS)
        self.assertEqual([r["item_id"] for r in rows], sorted(r["item_id"] for r in rows))
        per_lang = {lang: sum(r["target_language"] == lang for r in rows) for lang in ("hi", "ta", "en")}
        self.assertEqual(per_lang, {"hi": 20, "ta": 20, "en": 20})

    def test_no_item_targets_its_own_enrollment_language(self) -> None:
        for r in build_manifest(self.config, self.root):
            with self.subTest(item=r["item_id"]):
                self.assertNotEqual(r["target_language"], r["enrollment_language"])

    def test_manifest_hashes_match_the_audio(self) -> None:
        row = build_manifest(self.config, self.root)[0]
        self.assertEqual(row["reference_sha256"],
                         hashlib.sha256((self.root / row["reference_path"]).read_bytes()).hexdigest())

    def _errors_after(self, rel: str, **wav) -> list[str]:
        write_wav(self.root / rel, **wav)
        return validate(self.config, self.root)[0]

    def test_stereo_is_rejected(self) -> None:
        errs = self._errors_after("dev_hi/ta_01.wav", seconds=4.0, channels=2)
        self.assertTrue(any("ta_01" in e and "mono" in e for e in errs))

    def test_low_sample_rate_is_rejected(self) -> None:
        errs = self._errors_after("dev_hi/ta_01.wav", seconds=4.0, rate=8000)
        self.assertTrue(any("8000 Hz" in e for e in errs))

    def test_eight_bit_is_rejected(self) -> None:
        errs = self._errors_after("dev_ta/en_02.wav", seconds=4.0, width=1)
        self.assertTrue(any("8-bit" in e for e in errs))

    def test_enrollment_outside_ten_to_thirty_seconds_is_rejected(self) -> None:
        for secs in (8.0, 31.5):
            with self.subTest(seconds=secs):
                errs = self._errors_after("dev_en/enrollment.wav", seconds=secs)
                self.assertTrue(any("enrollment.wav" in e and "10-30 s" in e for e in errs))

    def test_missing_and_misnamed_files_are_reported(self) -> None:
        (self.root / "dev_ta/hi_05.wav").rename(self.root / "dev_ta/hi_5.wav")
        errs = validate(self.config, self.root)[0]
        self.assertIn("dev_ta/hi_05.wav: missing", errs)
        self.assertTrue(any("hi_5.wav: unexpected file" in e for e in errs))

    def test_unreadable_wav_is_reported_not_crashing(self) -> None:
        (self.root / "dev_en/hi_01.wav").write_bytes(b"not a wav")
        errs = validate(self.config, self.root)[0]
        self.assertTrue(any("hi_01.wav: not a readable PCM WAV" in e for e in errs))

    def test_build_refuses_an_incomplete_set(self) -> None:
        (self.root / "dev_hi/en_10.wav").unlink()
        with self.assertRaises(ValueError):
            build_manifest(self.config, self.root)


class DevSetCli(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-B", str(REPO / "scripts/data/part2_devset.py"), *args],
                              capture_output=True, text=True, encoding="utf-8")

    def test_build_writes_manifest_and_report(self) -> None:
        config = load_config(CONFIG_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            audio, out = Path(tmp) / "audio", Path(tmp) / "out"
            make_complete_set(config, audio)
            res = self._run("build", "--audio-dir", str(audio), "--out", str(out))
            self.assertEqual(res.returncode, 0, res.stderr)
            with (out / "manifest.csv").open(encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 60)
            report = json.loads((out / "build_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["items"], 60)

    def test_failed_build_writes_nothing(self) -> None:
        config = load_config(CONFIG_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            audio, out = Path(tmp) / "audio", Path(tmp) / "out"
            make_complete_set(config, audio)
            (audio / "dev_ta/en_03.wav").unlink()
            res = self._run("build", "--audio-dir", str(audio), "--out", str(out))
            self.assertEqual(res.returncode, 1)
            self.assertIn("dev_ta/en_03.wav: missing", res.stderr)
            self.assertFalse(out.exists())

    def test_sheets_command_writes_one_sheet_per_speaker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run("sheets", "--out", tmp)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()),
                             ["recording_sheet_dev_en.txt", "recording_sheet_dev_hi.txt", "recording_sheet_dev_ta.txt"])


if __name__ == "__main__":
    unittest.main()
