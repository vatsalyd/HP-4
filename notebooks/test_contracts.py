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
    prepare_audiofolder, read_csv, score_pair_review, sha256_file, write_csv, write_baseline_dev_report,
)
from rime_cli import parser
from rime_training_cli import parser as training_parser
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
            path, summary = build_manifest(source, self.root / "data", expected_source_rows=4)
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
                build_manifest(source, self.root, expected_source_rows=2)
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
            _, recipe = prepare_audiofolder(path, self.root / "run")
        self.assertEqual(len(read_csv(self.root / "run" / "train_population.csv")), len(read_csv(path)))
        self.assertTrue(recipe["full_baseline_data"])
        self.assertIn("NOT held-out", recipe["evaluation_split"])

    def test_subset_commands_are_rejected(self):
        for command in (["build-baseline", "--output", "unused", "--dev-pairs", "3"],
                        ["train-dev", "--manifest", "unused.csv", "--run-dir", "unused"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser().parse_args(command)

    def test_complete_scan_has_no_hidden_pair_cap(self):
        source = [dict(audio={"bytes": wav_bytes(i + 1)}, transcript=f"word {i}", speakerID="a")
                  for i in range(301)]
        with mock.patch.dict(sys.modules, {"soundfile": types.SimpleNamespace(info=wav_info)}):
            path, summary = build_manifest(source, self.root / "large", expected_source_rows=len(source))
        self.assertEqual(len(read_csv(path)), len(source))
        self.assertTrue(summary["complete_pool_scan"])

    def test_review_requires_complete_manifest(self):
        path, summary, _, _ = self.make_manifest()
        summary["complete_pool_scan"] = False
        path.with_suffix(".summary.json").write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaises(ValueError):
            create_pair_review(path, count=2)

    def test_cli_defaults_are_full_and_12gb_recipe(self):
        build = parser().parse_args(["build-baseline", "--output", "somewhere"])
        self.assertFalse(hasattr(build, "dev_pairs"))
        self.assertEqual(build.review_pairs, 50)
        self.assertEqual(build.reviewers, 1)
        train = training_parser().parse_args(["train-baseline", "--manifest", "a.csv", "--run-dir", "run"])
        self.assertEqual(train.train_last_layers, 2)
        self.assertIsNone(train.max_steps)
        self.assertEqual(train.epochs, 1)

    def test_data_cli_has_no_training_command(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser().parse_args(["train-baseline", "--manifest", "unused.csv", "--run-dir", "unused"])

    def test_cached_data_workflow_reports_pending_then_real_single_reviewer_score(self):
        path, _, _, _ = self.make_manifest()
        args = parser().parse_args(["build-baseline", "--output", str(path.parent)])
        with contextlib.redirect_stdout(io.StringIO()):
            args.handler(args)  # Existing complete data: no Hugging Face or model dependency needed.
        results = read_csv(path.parent / "baseline_dev_results.csv")
        self.assertEqual(results[-1]["value"], "")
        self.assertIn("pending", results[-1]["status"])
        review = path.parent / "dev_review"
        self.assertFalse((review / "reviewer_B.csv").exists())
        rows = read_csv(review / "reviewer_A.csv")
        columns = list(rows[0])
        for i, row in enumerate(rows):
            row.update(audio_clean="1", words_match="1", language_maithili="1" if i == 0 else "0")
        write_csv(review / "reviewer_A.csv", rows, columns)
        score = score_pair_review(path, review_dir=review)
        self.assertEqual(score["precision"], .5)
        self.assertEqual(score["native_listeners"], 1)
        self.assertEqual(read_csv(path.parent / "baseline_dev_results.csv")[-1]["value"], "0.5")
        rows[0]["audio_clean"] = "0"
        write_csv(review / "reviewer_A.csv", rows, columns)
        write_baseline_dev_report(path, review_dir=review)
        self.assertEqual(read_csv(path.parent / "baseline_dev_results.csv")[-1]["value"], "")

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
