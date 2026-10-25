"""Dependency-free contract tests. These do not load Vaani or train any model."""
import contextlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rime_dev import (
    MANIFEST_COLUMNS, build_manifest, clean_baseline_transcript, create_pair_review,
    prepare_audiofolder, read_csv, score_pair_review, sha256_file, split_by_speaker, write_csv,
)
from rime_cli import parser
from train_12gb import select_trainable_parts


def wav_bytes(frames):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(b"\x00\x00" * frames)
    return buffer.getvalue()


def wav_info(stream):
    # A stdlib stand-in for metadata IO only, so no dependencies are installed locally.
    with wave.open(stream) as f:
        return types.SimpleNamespace(frames=f.getnframes(), samplerate=f.getframerate(),
                                     channels=f.getnchannels(), format="WAV")


class Contracts(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def make_manifest(self):
        a, b = wav_bytes(16), wav_bytes(32)
        source = [dict(audio={"bytes": a}, transcript="<noise>word</noise> {alt} --", speakerID="a"),
                  dict(audio={"bytes": b}, transcript="Other WORD!", speakerID="b"),
                  dict(audio={"bytes": a}, transcript="word", speakerID="a"),
                  dict(audio={"bytes": b}, transcript="[INAUDIBLE]", speakerID="b")]
        with mock.patch.dict(sys.modules, {"soundfile": types.SimpleNamespace(info=wav_info)}):
            path, summary = build_manifest(source, self.root / "data", mode="full", expected_source_rows=4)
        return path, summary, a, b

    def test_cleaning_preserves_words_case_punctuation_and_script(self):
        self.assertEqual(clean_baseline_transcript("<noise>हम</noise> [pause] English! {other} --")[0], "हम English!")
        self.assertEqual(clean_baseline_transcript("a--b")[0], "ab")
        self.assertEqual(clean_baseline_transcript("a {x {nested} y} b")[0], "a b")
        for marker in ("[UNINTELLIGIBLE]", "[inaudible]", "<Unknown_Segment>"):
            self.assertEqual(clean_baseline_transcript("a " + marker)[1], "restricted_marker")
        self.assertEqual(clean_baseline_transcript("{only annotation}")[1], "empty_after_cleaning")
        with self.assertRaises(ValueError):
            clean_baseline_transcript("a {unclosed")

    def test_manifest_is_complete_deduplicated_and_byte_identical(self):
        path, summary, a, b = self.make_manifest()
        rows = read_csv(path)
        self.assertTrue(summary["usable_as_complete_baseline_manifest"])
        self.assertEqual(summary["retained_pairs"], 2)
        self.assertEqual(summary["decisions"]["duplicate_audio"], 1)
        self.assertEqual({(path.parent / r["audio_path"]).read_bytes() for r in rows}, {a, b})
        self.assertEqual([r["pair_id"] for r in rows], sorted(r["pair_id"] for r in rows))

    def test_incomplete_full_scan_is_not_published(self):
        source = [dict(audio={"bytes": wav_bytes(16)}, transcript="word", speakerID="a")]
        with mock.patch.dict(sys.modules, {"soundfile": types.SimpleNamespace(info=wav_info)}):
            with self.assertRaises(ValueError):
                build_manifest(source, self.root, mode="full", expected_source_rows=2)
        self.assertFalse((self.root / "baseline_pipeline_manifest.csv").exists())

    def test_two_listener_fraction_and_blanks(self):
        path, _, _, _ = self.make_manifest()
        review = create_pair_review(path, count=2)
        columns = ["pair_id", "transcript", "audio_path", "audio_clean", "words_match", "language_maithili", "notes"]
        for listener in ("A", "B"):
            rows = read_csv(review / f"reviewer_{listener}.csv")
            for i, row in enumerate(rows):
                row.update(audio_clean="1", words_match="1", language_maithili="0" if listener == "B" and i == 1 else "1")
            write_csv(review / f"reviewer_{listener}.csv", rows, columns)
        self.assertEqual(score_pair_review(path)["precision"], .75)
        rows = read_csv(review / "reviewer_A.csv")
        rows[0]["audio_clean"] = ""
        write_csv(review / "reviewer_A.csv", rows, columns)
        with self.assertRaises(ValueError):
            score_pair_review(path)

    def test_full_baseline_does_not_withhold_training_rows(self):
        path, _, _, _ = self.make_manifest()
        # Windows symlink permission is irrelevant to this population-policy test.
        with mock.patch.object(Path, "symlink_to", lambda link, target: shutil.copyfile(target, link)):
            _, recipe = prepare_audiofolder(path, self.root / "run", full_baseline=True)
        self.assertEqual(len(read_csv(self.root / "run" / "train_population.csv")), len(read_csv(path)))
        self.assertTrue(recipe["full_baseline_data"])
        self.assertIn("NOT held-out", recipe["evaluation_split"])

    def test_speaker_split_is_separate_development_option(self):
        rows = [dict(speaker_id=f"s{i // 2}", pair_id=str(i)) for i in range(20)]
        train, dev = split_by_speaker(rows, fraction=.2)
        self.assertFalse({r["speaker_id"] for r in train} & {r["speaker_id"] for r in dev})
        self.assertEqual(len(train) + len(dev), len(rows))

    def test_cli_defaults_are_full_and_12gb_recipe(self):
        build = parser().parse_args(["build-baseline", "--output", "somewhere"])
        self.assertIsNone(build.dev_pairs)
        train = parser().parse_args(["train-baseline", "--manifest", "a.csv", "--run-dir", "run"])
        self.assertEqual(train.train_last_layers, 2)
        self.assertIsNone(train.max_steps)
        self.assertEqual(train.epochs, 1)

    def test_only_last_layers_norm_and_heads_are_trainable(self):
        class Parameter:
            requires_grad = True
            def numel(self): return 1
        class Module:
            def __init__(self): self.p = Parameter()
            def requires_grad_(self, enabled): self.p.requires_grad = enabled
        layers = [Module() for _ in range(4)]
        base, norm, head = Module(), Module(), Module()
        class Model:
            decoder = types.SimpleNamespace(model=types.SimpleNamespace(decoder=types.SimpleNamespace(layers=layers, layer_norm=norm)), lm_heads=head)
            def parameters(self): return iter([base.p] + [l.p for l in layers] + [norm.p, head.p])
            def named_parameters(self): return ((str(i), p) for i, p in enumerate(self.parameters()))
            def requires_grad_(self, value):
                for p in self.parameters(): p.requires_grad = value
        recipe = select_trainable_parts(Model(), 2)
        self.assertEqual(recipe["trainable_parameters"], 4)
        self.assertFalse(base.p.requires_grad or layers[0].p.requires_grad or layers[1].p.requires_grad)
        self.assertTrue(layers[2].p.requires_grad and layers[3].p.requires_grad)


if __name__ == "__main__":
    unittest.main()
