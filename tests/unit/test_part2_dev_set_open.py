"""Tests for the open-dataset Part 2 dev set: source parsing, fetch choice, planning, building (offline)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rime.part2_voice.dev_set_open import (  # noqa: E402
    LANGS, build, choose_fetch, decode_wav, gender_of, group_by_speaker, load_config, n_speakers, plan,
    plan_enrollment, reference_pool, rows_from_columns, select_speakers, speaker_of,
)

CONFIG = load_config(REPO / "configs/part2_voice/dev_set_open_v1.json")
SENTENCES = json.loads((REPO / CONFIG["sentences_from"]).read_text(encoding="utf-8"))["sentences"]
SR = CONFIG["sample_rate"]
SRC = {lang: {s["key"]: s for s in CONFIG["sources"][lang]} for lang in LANGS}


def fake_meta(lang: str, speakers: int = 8, clips: int = 12, seconds: float = 4.0) -> list[dict]:
    rows = []
    for s in range(speakers):
        for c in range(clips):
            rows.append({"row_id": f"{lang}:{s}:{c}", "speaker": f"{lang}_spk{s}", "source": f"repo/{lang}",
                         "gender": "female" if s % 2 else "male", "text": f"text {lang} {s} {c}",
                         "seconds": seconds})
    rows.append({"row_id": f"{lang}:few:0", "speaker": f"{lang}_few", "gender": "F", "text": "t", "seconds": 4.0})
    rows.append({"row_id": f"{lang}:nospk:0", "speaker": "", "gender": "M", "text": "t", "seconds": 4.0})
    rows.append({"row_id": f"{lang}:long:0", "speaker": f"{lang}_spk0", "gender": "M", "text": "t", "seconds": 40.0})
    return rows


META = {lang: fake_meta(lang) for lang in LANGS}


def loader_for(meta_by_lang, drop: set[str] = frozenset()):
    seconds = {m["row_id"]: m["seconds"] for rows in meta_by_lang.values() for m in rows}

    def load(lang, wanted):
        out = {}
        for rid in wanted:
            if rid not in drop:
                t = np.arange(int(seconds[rid] * SR)) / SR
                out[rid] = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        return out
    return load


def wav_bytes(seconds: float, rate: int, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        t = np.arange(int(seconds * rate)) / rate
        pcm = (0.2 * np.sin(2 * np.pi * 300 * t) * 32767).astype("<i2")
        w.writeframes(np.repeat(pcm, channels).tobytes())
    return buf.getvalue()


class SourceParsing(unittest.TestCase):
    def test_hindi_uses_only_the_hindifull_voices(self) -> None:
        src = SRC["hi"]["indictts_hi"]
        self.assertEqual(speaker_of(src, "train_hindifullfemale_00012.wav", {}, 0, 0), "indictts_hi:hindifullfemale")
        self.assertIsNone(speaker_of(src, "train_hindimale_00012.wav", {}, 0, 0))

    def test_english_excludes_hindi_voices_and_reads_gender_from_the_label(self) -> None:
        src = SRC["en"]["indictts_en"]
        self.assertIsNone(speaker_of(src, "train_hindimale_00001.wav", {}, 0, 0))
        spk = speaker_of(src, "train_assamesefemale_00001.wav", {}, 0, 0)
        self.assertEqual(spk, "indictts_en:assamesefemale")
        self.assertEqual(gender_of(src, spk, "", {}), "f")
        self.assertEqual(gender_of(src, "indictts_en:tamilmale", "", {}), "m")

    def test_tamil_speaker_ids_are_kept_apart_per_gender_folder(self) -> None:
        src = SRC["ta"]["gtamil"]
        f = speaker_of(src, "x.wav", {"speaker_id": 2345}, 0, 0, "female/train-0.parquet")
        m = speaker_of(src, "x.wav", {"speaker_id": 2345}, 3, 0, "male/train-0.parquet")
        self.assertNotEqual(f, m)
        self.assertEqual(gender_of(src, f, "female/train-0.parquet", {}), "f")
        self.assertEqual(gender_of(src, m, "male/train-0.parquet", {}), "m")

    def test_rows_from_columns_maps_row_groups_and_skips_unusable_rows(self) -> None:
        src = SRC["hi"]["indictts_hi"]
        cols = {"audio.path": ["train_hindifullmale_00001.wav", "train_hindimale_00001.wav",
                               "train_hindifullmale_00002.wav", "train_hindifullfemale_00001.wav"],
                "text": ["एक", "दो", "", "चार"]}
        rows = rows_from_columns(src, 2, "data/f.parquet", cols, [2, 2])
        self.assertEqual([r["row_id"] for r in rows], ["indictts_hi:2:0", "indictts_hi:2:3"])
        self.assertEqual([r["group"] for r in rows], [0, 1])
        self.assertEqual(rows[1]["gender"], "f")

    def test_fleurs_rows_are_pool_only_with_one_speaker_per_row(self) -> None:
        src = SRC["hi"]["fleurs_hi"]
        cols = {"audio.path": ["a.wav", "b.wav"], "raw_transcription": ["नमस्ते", "धन्यवाद"]}
        rows = rows_from_columns(src, 0, "parquet-data/hi_in/validation-0.parquet", cols, [2])
        self.assertTrue(all(r["pool_only"] for r in rows))
        self.assertEqual(len({r["speaker"] for r in rows}), 2)


class Decoding(unittest.TestCase):
    def test_decode_resamples_and_reports_native_duration(self) -> None:
        audio, secs = decode_wav(wav_bytes(2.0, 48000), 24000)
        self.assertAlmostEqual(secs, 2.0, places=3)
        self.assertEqual(len(audio), 48000)
        self.assertEqual(audio.dtype, np.float32)

    def test_decode_reads_ieee_float_wav(self) -> None:
        """FLEURS ships 32-bit float WAV (format tag 3), which the stdlib wave module rejects."""
        import struct
        samples = (0.25 * np.sin(np.arange(16000) / 5.0)).astype("<f4").tobytes()
        fmt = struct.pack("<HHIIHH", 3, 1, 16000, 16000 * 4, 4, 32)
        data = (b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(samples)) + b"WAVE"
                + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(samples)) + samples)
        audio, secs = decode_wav(data, 24000)
        self.assertAlmostEqual(secs, 1.0, places=3)
        self.assertEqual(len(audio), 24000)
        self.assertLessEqual(float(np.abs(audio).max()), 0.3)

    def test_decode_rejects_non_wav_bytes(self) -> None:
        with self.assertRaises(ValueError):
            decode_wav(b"fLaC....", 24000)

    def test_decode_downmixes_stereo(self) -> None:
        audio, _ = decode_wav(wav_bytes(1.0, 24000, channels=2), 24000)
        self.assertEqual(audio.ndim, 1)
        self.assertEqual(len(audio), 24000)


def scanned_rows(lang: str, speakers: int = 10, clips: int = 40) -> list[dict]:
    rows = []
    for s in range(speakers):
        for c in range(clips):
            rows.append({"row_id": f"k:{s}:{c}", "file": f"f{s}", "group": c // 10, "index": c,
                         "speaker": f"k:spk{s}", "gender": "f" if s % 2 else "m", "text": "t",
                         "pool_only": False})
    for c in range(30):
        rows.append({"row_id": f"p:0:{c}", "file": "pf", "group": 0, "index": c, "speaker": f"p:row{c}",
                     "gender": "u", "text": "t", "pool_only": True})
    return rows


class FetchChoice(unittest.TestCase):
    def test_fetch_is_deterministic_and_bounded(self) -> None:
        rows = scanned_rows("en")
        a, b = choose_fetch(rows, CONFIG, "en"), choose_fetch(rows, CONFIG, "en")
        self.assertEqual(a, b)
        per_spk = {}
        for r in rows:
            if r["row_id"] in a:
                per_spk[r["speaker"]] = per_spk.get(r["speaker"], 0) + 1
        cand = [s for s, n in per_spk.items() if n == CONFIG["fetch"]["rows_per_candidate"]]
        per_gender = n_speakers(CONFIG, "en") + CONFIG["fetch"]["spare_candidates_per_gender"]
        self.assertEqual(len(cand), 2 * per_gender)
        self.assertLessEqual(max(per_spk.values()), CONFIG["fetch"]["rows_per_candidate"])

    def test_fetch_takes_enough_pool_clips_and_never_makes_pool_rows_candidates(self) -> None:
        rows = scanned_rows("hi", speakers=2)
        wanted = choose_fetch(rows, CONFIG, "hi")
        pool = [r for r in rows if r["row_id"] in wanted and r["pool_only"]]
        need = int(CONFIG["reference_pool_per_language"] * CONFIG["fetch"]["pool_overfetch"])
        self.assertGreaterEqual(len(pool), min(need, 30))
        self.assertEqual(sum(r["row_id"] in wanted for r in rows if not r["pool_only"]),
                         2 * CONFIG["fetch"]["rows_per_candidate"])


class Planning(unittest.TestCase):
    def test_enrollment_plan_reaches_min_without_passing_max(self) -> None:
        clips = [{"row_id": str(i), "seconds": 4.0} for i in range(10)]
        used = plan_enrollment(clips, (15.0, 28.0), 0.25)
        total = 4.0 * len(used) + 0.25 * (len(used) - 1)
        self.assertTrue(15.0 <= total <= 28.0)

    def test_enrollment_plan_skips_clips_that_would_overflow(self) -> None:
        clips = [{"row_id": "a", "seconds": 14.0}, {"row_id": "big", "seconds": 20.0}, {"row_id": "b", "seconds": 3.0}]
        self.assertEqual(plan_enrollment(clips, (15.0, 28.0), 0.25), ["a", "b"])

    def test_enrollment_plan_is_none_when_speaker_has_too_little_audio(self) -> None:
        self.assertIsNone(plan_enrollment([{"row_id": "a", "seconds": 4.0}], (15.0, 28.0), 0.25))

    def test_grouping_drops_clips_without_speaker_text_or_with_bad_length(self) -> None:
        groups = group_by_speaker(META["hi"], tuple(CONFIG["clip_seconds"]))
        self.assertNotIn("", groups)
        self.assertTrue(all(c["seconds"] <= 15.0 for cl in groups.values() for c in cl))

    def test_near_silent_clips_are_dropped(self) -> None:
        rows = [dict(r, rms=0.0009 if r["row_id"].endswith(":0") else 0.05) for r in META["hi"]]
        groups = group_by_speaker(rows, tuple(CONFIG["clip_seconds"]), CONFIG["min_rms"])
        kept = {c["row_id"] for cl in groups.values() for c in cl}
        self.assertFalse(any(rid.endswith(":0") for rid in kept))
        self.assertIn("hi:3:1", kept)

    def test_selection_is_deterministic_gender_balanced_and_skips_thin_speakers(self) -> None:
        groups = group_by_speaker(META["ta"], tuple(CONFIG["clip_seconds"]))
        a = select_speakers(groups, CONFIG, "ta", 3)
        b = select_speakers(groups, CONFIG, "ta", 3)
        self.assertEqual([s["speaker"] for s in a], [s["speaker"] for s in b])
        self.assertEqual(len(a), 3)
        self.assertNotIn("ta_few", [s["speaker"] for s in a])
        self.assertEqual({s["gender"] for s in a}, {"f", "m"})

    def test_held_out_clips_never_reuse_enrollment_clips(self) -> None:
        groups = group_by_speaker(META["en"], tuple(CONFIG["clip_seconds"]))
        for s in select_speakers(groups, CONFIG, "en", 3):
            with self.subTest(spk=s["speaker"]):
                enr = {c["row_id"] for c in s["enrollment"]}
                held = {c["row_id"] for c in s["held_out"]}
                self.assertFalse(enr & held)
                self.assertEqual(len(held), CONFIG["held_out_clips_per_speaker"])

    def test_reference_pool_excludes_selected_speakers(self) -> None:
        groups = group_by_speaker(META["hi"], tuple(CONFIG["clip_seconds"]))
        picked = {s["speaker"] for s in select_speakers(groups, CONFIG, "hi", 2)}
        pool = reference_pool(groups, picked, CONFIG, "hi")
        self.assertEqual(len(pool), CONFIG["reference_pool_per_language"])
        self.assertFalse({c["speaker"] for c in pool} & picked)

    def test_pool_only_rows_feed_the_pool_but_never_become_speakers(self) -> None:
        hi = fake_meta("hi", speakers=2) + [
            {"row_id": f"pool:{i}", "speaker": f"pool_row{i}", "gender": "u", "text": "t",
             "seconds": 4.0, "pool_only": True} for i in range(25)]
        planned = plan(CONFIG, dict(META, hi=hi))
        self.assertEqual({s["speaker"] for s in planned["hi"]["speakers"]}, {"hi_spk0", "hi_spk1"})
        self.assertTrue(all(c["speaker"].startswith("pool_row") for c in planned["hi"]["pool"]))

    def test_a_speaker_is_never_selected_for_two_languages(self) -> None:
        shared = [dict(r, row_id="en" + r["row_id"]) for r in fake_meta("hi")]
        planned = plan(CONFIG, dict(META, en=shared))
        hi = {s["speaker"] for s in planned["hi"]["speakers"]}
        en = {s["speaker"] for s in planned["en"]["speakers"]}
        self.assertFalse(hi & en)
        self.assertFalse(hi & {c["speaker"] for c in planned["en"]["pool"]})

    def test_plan_fails_clearly_when_a_language_is_short_of_speakers(self) -> None:
        meta = dict(META, ta=fake_meta("ta", speakers=2))
        with self.assertRaisesRegex(ValueError, "ta: only 2 eligible speakers"):
            plan(CONFIG, meta)

    def test_plan_fails_clearly_when_the_reference_pool_is_short(self) -> None:
        meta = dict(META, hi=fake_meta("hi", speakers=2))
        with self.assertRaisesRegex(ValueError, "hi: only \\d+ reference-pool clips"):
            plan(CONFIG, meta)


class Build(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _build(self, name="dev", meta=META, load=None):
        revs = {s["key"]: "abc123" for lang in LANGS for s in CONFIG["sources"][lang]}
        return build(CONFIG, SENTENCES, meta, load or loader_for(meta), self.base / name, revs)

    def test_build_writes_160_items_for_eight_speakers(self) -> None:
        report = self._build()
        self.assertEqual(report["speakers"], 8)
        self.assertEqual(report["items"], 160)
        self.assertEqual(report["items_per_target_language"], {"hi": 60, "ta": 50, "en": 50})
        self.assertEqual(report["sources"]["hi"][0]["revision"], "abc123")
        self.assertTrue(report["limitations"])

    def test_items_never_target_the_enrollment_language(self) -> None:
        self._build()
        with (self.base / "dev/manifest.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                with self.subTest(item=r["item_id"]):
                    self.assertNotEqual(r["enrollment_language"], r["target_language"])

    def test_enrollment_wavs_meet_the_part2_spec(self) -> None:
        self._build()
        with (self.base / "dev/speakers.csv").open(encoding="utf-8") as f:
            speakers = list(csv.DictReader(f))
        for s in speakers:
            path = self.base / "dev" / s["enrollment_path"]
            with self.subTest(spk=s["speaker_id"]), wave.open(str(path)) as w:
                secs = w.getnframes() / w.getframerate()
                self.assertEqual((w.getnchannels(), w.getframerate(), w.getsampwidth()), (1, SR, 2))
                self.assertTrue(10.0 <= secs <= 30.0, secs)
                self.assertEqual(s["enrollment_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_build_is_deterministic(self) -> None:
        a = self._build("a")
        b = self._build("b")
        self.assertEqual(a["manifest_sha256"], b["manifest_sha256"])

    def test_existing_output_folder_is_refused(self) -> None:
        (self.base / "dev").mkdir()
        with self.assertRaises(ValueError):
            self._build()

    def test_failure_leaves_nothing_behind(self) -> None:
        planned = plan(CONFIG, META)
        drop = {planned["en"]["speakers"][0]["held_out"][0]["row_id"]}
        with self.assertRaisesRegex(ValueError, "did not return"):
            self._build(load=loader_for(META, drop))
        self.assertFalse((self.base / "dev").exists())
        self.assertFalse((self.base / "dev.partial").exists())

    def test_sentences_come_from_the_shared_dev_config(self) -> None:
        self._build()
        with (self.base / "dev/manifest.csv").open(encoding="utf-8") as f:
            texts = {r["text"] for r in csv.DictReader(f)}
        expected = {t for lang in LANGS for t in SENTENCES[lang].values()}
        self.assertEqual(texts, expected)


if __name__ == "__main__":
    unittest.main()
