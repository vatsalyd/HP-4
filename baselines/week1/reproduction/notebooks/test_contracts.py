"""Dependency-free contract tests. These do not load Vaani or train any model."""
import contextlib
import importlib.util
import io
import inspect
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
    prepare_audiofolder, load_training_audiofolder, make_training_config, read_csv, score_pair_review, sha256_file, write_csv, write_baseline_dev_report,
    prepare_generation_resume, save_generation_progress, create_tts_review, score_tts_review, write_json,
)
from rime_cli import parser
from rime_training_cli import parser as training_parser, download_snapshot, check_training_data, smoke_test, evaluation_dir
from synthesize_dev import parser as synthesis_parser, observe_decoder_stop, sentence_seed
from train_12gb import select_trainable_parts, install_dataset_metadata_compat, install_local_audio_loader, install_codec_training_compat
from vaani_source import (
    download_shard, iter_source_records, read_local_shard,
    retry_network_call, validate_shard_list, SOURCE_COLUMNS,
)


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

    def dataset_api_stub(self):
        class Audio:
            def __init__(self, sampling_rate=None): self.sampling_rate = sampling_rate
        class Dataset:
            def __init__(self, columns):
                self.columns = columns
                self.features = {k: None for k in columns}
            @classmethod
            def from_dict(cls, columns): return cls(columns)
            def cast_column(self, name, feature):
                if name not in self.columns:
                    raise ValueError("Cannot cast a nonexistent column")
                self.features[name] = feature
                return self
            def __len__(self): return len(self.columns["id"])
            def __getitem__(self, key):
                if isinstance(key, str): return self.columns[key]
                row = {k: values[key] for k, values in self.columns.items()}
                row["audio"] = dict(path=row["audio"], array=[0.0],
                                    sampling_rate=self.features["audio"].sampling_rate)
                return row
        return types.SimpleNamespace(Audio=Audio, Dataset=Dataset, DatasetDict=dict)

    def test_explicit_audio_loader_and_decode_preflight_preserve_population(self):
        path, _, _, _ = self.make_manifest()
        run = self.root / "run"
        with mock.patch.object(Path, "symlink_to", lambda link, target: shutil.copyfile(target, link)):
            folder, _ = prepare_audiofolder(path, run)
        with mock.patch.dict(sys.modules, {"datasets": self.dataset_api_stub()}):
            with contextlib.redirect_stdout(io.StringIO()):
                raw = check_training_data(run)
            for split in ("train", "validation"):
                rows = read_csv(run / f"{split}_population.csv")
                self.assertEqual(raw[split]["id"], [r["pair_id"] for r in rows])
                self.assertEqual(raw[split]["text"], [r["transcript"] for r in rows])
                self.assertTrue(all(Path(p).is_file() for p in raw[split]["audio"]))
                self.assertEqual(raw[split].features["audio"].sampling_rate, 44100)
            (folder / "train" / next((folder / "train").glob("*.wav")).name).unlink()
            with self.assertRaises(FileNotFoundError):
                load_training_audiofolder(folder)

    def test_trainer_uses_same_explicit_loader_and_leaves_other_sources_alone(self):
        path, _, _, _ = self.make_manifest()
        with mock.patch.object(Path, "symlink_to", lambda link, target: shutil.copyfile(target, link)):
            folder, _ = prepare_audiofolder(path, self.root / "run")
        original = mock.Mock(return_value="other source")
        upstream = types.SimpleNamespace(load_dataset=original)
        install_local_audio_loader(upstream, folder)
        with mock.patch.dict(sys.modules, {"datasets": self.dataset_api_stub()}):
            for split in ("train", "validation"):
                ds = upstream.load_dataset(str(folder), "default", split=split, streaming=False, num_proc=1)
                self.assertIn("audio", ds.columns)
            original.assert_not_called()
            self.assertEqual(upstream.load_dataset("owner/other", "default"), "other source")
            original.assert_called_once_with("owner/other", "default")
        with self.assertRaises(ValueError):
            upstream.load_dataset(str(folder), "default", split="train", streaming=True)

    def test_training_data_check_requires_no_gpu_or_model_arguments(self):
        args = training_parser().parse_args(["check-training-data", "--run-dir", "existing_run"])
        self.assertEqual(args.command, "check-training-data")
        self.assertEqual(args.run_dir, "existing_run")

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
        self.assertEqual(train.train_last_layers, 1)
        self.assertIsNone(train.max_steps)
        self.assertEqual(train.epochs, 1)

    def test_data_cli_has_no_training_command(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser().parse_args(["train-baseline", "--manifest", "unused.csv", "--run-dir", "unused"])

    def test_training_snapshot_download_is_pinned_sequential_and_retried(self):
        snapshot = mock.Mock(side_effect=[ConnectionResetError(104, "reset"), str(self.root)])
        with mock.patch("vaani_source.time.sleep"), contextlib.redirect_stdout(io.StringIO()):
            path = download_snapshot("owner/model", "fixture-revision", "fixture-token", ["*.json"], snapshot=snapshot)
        self.assertEqual(path, self.root)
        self.assertEqual(snapshot.call_count, 2)
        for call in snapshot.call_args_list:
            self.assertEqual(call.kwargs["revision"], "fixture-revision")
            self.assertEqual(call.kwargs["max_workers"], 1)
            self.assertEqual(call.kwargs["etag_timeout"], 60)

    def test_training_preparation_is_an_explicit_non_training_option(self):
        args = training_parser().parse_args(["train-baseline", "--manifest", "full.csv", "--run-dir", "run", "--prepare-only"])
        self.assertTrue(args.prepare_only)
        self.assertEqual(args.epochs, 1)

    def upstream_dataset_converter(self):
        fixture = Path(__file__).parent / "test_fixtures" / "parler_dataset_converter.py"
        spec = importlib.util.spec_from_file_location("pinned_parler_dataset_converter", fixture)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def native_dac_stub(self, books=9):
        class Tensor:
            def __init__(self, shape): self.shape = tuple(shape)
            @property
            def ndim(self): return len(self.shape)
            def unsqueeze(self, dim):
                shape = list(self.shape)
                shape.insert(dim, 1)
                return Tensor(shape)
            def squeeze(self, dim):
                return Tensor(self.shape[:dim] + self.shape[dim+1:]) if self.shape[dim] == 1 else self
            def transpose(self, a, b):
                shape = list(self.shape)
                shape[a], shape[b] = shape[b], shape[a]
                return Tensor(shape)
        class Codec:
            last_quantizers = None
            def to(self, device): return self
            def eval(self): return self
            def forward(self, input_values, n_quantizers=None, return_dict=None): pass
            def encode(self, input_values, n_quantizers=None, return_dict=None):
                self.last_quantizers = n_quantizers
                return dict(audio_codes=Tensor((1, books, 37)))
        return Codec()

    def test_exact_pinned_encoder_step_with_native_dac(self):
        fixture = Path(__file__).parent / "test_fixtures" / "parler_codec_step.py"
        spec = importlib.util.spec_from_file_location("pinned_parler_codec_step", fixture)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        codec = self.native_dac_stub()
        module.audio_decoder = codec
        module.encoder_signature = inspect.signature(codec.forward).parameters
        module.num_codebooks = 9
        module.padding = "longest"
        module.torch = types.SimpleNamespace(no_grad=contextlib.nullcontext, ones_like=lambda value: 1.)
        def batch():
            return dict(input_values=types.SimpleNamespace(device="cpu"),
                        len_audio=types.SimpleNamespace(max=lambda: 44100))
        module.bandwidth = 6
        with self.assertRaises(TypeError):
            module.apply_audio_decoder(batch())
        module.bandwidth = None
        with self.assertRaises(IndexError):
            module.apply_audio_decoder(batch())  # The second failure: missing frame dimension.
        install_codec_training_compat(codec, 9)
        result = module.apply_audio_decoder(batch())
        self.assertEqual(result["labels"].shape, (1, 37, 9))
        self.assertEqual(codec.last_quantizers, 9)

    def test_codec_adapter_handles_masks_and_rejects_wrong_books_or_bandwidth(self):
        codec = self.native_dac_stub()
        install_codec_training_compat(codec, 9)
        result = codec.encode(input_values="waveform", padding_mask="mask", attention_mask="mask", bandwidth=None)
        self.assertEqual(result["audio_codes"].shape, (1, 1, 9, 37))
        with self.assertRaises(ValueError):
            codec.encode(input_values="waveform", bandwidth=6)
        with self.assertRaises(ValueError):
            codec.encode(input_values="waveform", n_quantizers=8)
        wrong = self.native_dac_stub(books=8)
        install_codec_training_compat(wrong, 9)
        with self.assertRaises(ValueError):
            wrong.encode(input_values="waveform")

    def test_config_disables_encodec_bandwidth_and_generation_metrics(self):
        config = make_training_config(self.root, self.root, self.root, self.root,
                                      dict(max_duration_seconds=10))
        self.assertIsNone(config["bandwidth"])
        self.assertFalse(config["predict_with_generate"])
        self.assertEqual(config["per_device_train_batch_size"], 1)

    def test_smoke_population_is_small_but_keeps_duration_and_text_extremes(self):
        source = [dict(audio={"bytes": wav_bytes(i+1)}, transcript="word "*(i+1), speakerID="a")
                  for i in range(10)]
        with mock.patch.dict(sys.modules, {"soundfile": types.SimpleNamespace(info=wav_info)}):
            manifest, _, = build_manifest(source, self.root / "source", expected_source_rows=10)
        with mock.patch.object(Path, "symlink_to", lambda link, target: shutil.copyfile(target, link)):
            _, recipe = prepare_audiofolder(manifest, self.root / "smoke", diagnostic=True)
        self.assertFalse(recipe["full_baseline_data"])
        self.assertTrue(recipe["diagnostic_only"])
        self.assertLessEqual(recipe["train_pairs"], 5)
        self.assertEqual(recipe["train_pairs"], recipe["dev_pairs"])
        ids = {r["pair_id"] for r in read_csv(self.root / "smoke" / "train_population.csv")}
        rows = read_csv(manifest)
        for row in (min(rows, key=lambda r: float(r["duration_seconds"])),
                    max(rows, key=lambda r: float(r["duration_seconds"])),
                    max(rows, key=lambda r: len(r["transcript"]))):
            self.assertIn(row["pair_id"], ids)

    def test_smoke_command_is_explicitly_diagnostic(self):
        args = training_parser().parse_args(["smoke-test", "--manifest", "baseline.csv", "--run-dir", "smoke"])
        self.assertTrue(args.diagnostic)
        self.assertEqual(args.accumulation_steps, 1)
        self.assertIsNone(args.max_steps)

    def test_synthesis_limits_default_to_quality_mode(self):
        args = synthesis_parser().parse_args(["--model", "model", "--description-tokenizer", "tokenizer",
                    "--sentences", "sentences.csv", "--run-dir", "run", "--system", "baseline_tts"])
        self.assertEqual(args.max_new_tokens, 2048)
        self.assertFalse(args.allow_length_cap)
        self.assertEqual(args.generation_mode, "checkpoint")

    def test_stop_observer_uses_raw_eos_and_length_not_wave_duration(self):
        class Last:
            def __init__(self, values): self.values = values
            def detach(self): return self
            def cpu(self): return self
            def tolist(self): return self.values
        class Sequences:
            def __init__(self, length, last): self.shape=(9, length); self.last=last
            def __getitem__(self, key): return Last(self.last)
        config = types.SimpleNamespace(eos_token_id=1024, max_length=2049)
        for length, last, expected in ((200, [1024]*9, False),
                                       (2049, [1024]*9, False),
                                       (2049, [3]*9, True)):
            original = mock.Mock(return_value=types.SimpleNamespace(sequences=Sequences(length,last)))
            model = types.SimpleNamespace(_sample=original)
            with observe_decoder_stop(model) as status:
                model._sample(types.SimpleNamespace(shape=(9,1)), generation_config=config)
            self.assertIs(model._sample, original)
            self.assertEqual(status['length_cap_detected'], expected)
            self.assertEqual(status['generated_decoder_steps'], length-1)
        failed = mock.Mock(side_effect=RuntimeError('GPU error'))
        model = types.SimpleNamespace(_sample=failed)
        with self.assertRaises(RuntimeError):
            with observe_decoder_stop(model):
                model._sample(types.SimpleNamespace(shape=(9,1)),generation_config=config)
        self.assertIs(model._sample, failed)

    def test_sampling_seed_is_stable_per_sentence_when_resuming(self):
        seed = sentence_seed(42,'dev_002')
        sentence_seed(42,'dev_001')
        self.assertEqual(seed,sentence_seed(42,'dev_002'))
        self.assertNotEqual(seed,sentence_seed(42,'dev_003'))

    def test_new_evaluation_round_reuses_model_without_path_escape(self):
        self.assertEqual(evaluation_dir(self.root), self.root)
        self.assertEqual(evaluation_dir(self.root, "dev5_v2"), self.root / "evaluations" / "dev5_v2")
        for name in ("../model", "a/b", ".", ".."):
            with self.assertRaises(ValueError):
                evaluation_dir(self.root, name)

    def test_diagnostic_audio_cannot_be_scored_as_a_quality_result(self):
        run = self.root / "run"
        target = run / "samples" / "smoke_reloaded"
        row = dict(system="smoke_reloaded", sentence_id="test", diagnostic_only="True")
        write_csv(target / "samples.csv", [row], list(row))
        with self.assertRaisesRegex(ValueError, "Diagnostic audio"):
            create_tts_review(run, systems=("smoke_reloaded",))

    def test_generation_resume_checks_model_settings_and_audio_hashes(self):
        run = self.root / "run"
        target = run / "samples" / "baseline_tts"
        settings = dict(weights={"model.safetensors": "fixture_hash"}, seed=42)
        self.assertEqual(prepare_generation_resume(target, settings, run), [])
        audio = target / "dev_1.wav"
        audio.write_bytes(wav_bytes(16))
        records = [dict(sentence_id="dev_1", audio_path=audio.relative_to(run).as_posix(),
                        audio_sha256=sha256_file(audio))]
        save_generation_progress(target, records, list(records[0]))
        self.assertEqual(prepare_generation_resume(target, settings, run), records)
        with self.assertRaises(ValueError):
            prepare_generation_resume(target, {**settings, "seed": 43}, run)
        audio.write_bytes(wav_bytes(32))
        with self.assertRaises(ValueError):
            prepare_generation_resume(target, settings, run)

    def test_generation_resume_protects_untracked_existing_outputs(self):
        run = self.root / "run"
        target = run / "samples" / "baseline_tts"
        target.mkdir(parents=True)
        (target / "existing.wav").write_bytes(wav_bytes(16))
        with self.assertRaises(ValueError):
            prepare_generation_resume(target, dict(seed=42), run)

    def test_smoke_receipt_requires_generation_success_and_verified_artifact(self):
        run = self.root / "smoke"
        manifest = self.root / "manifest.csv"
        manifest.write_text("fixture", encoding="utf-8")
        args = training_parser().parse_args(["smoke-test", "--manifest", str(manifest), "--run-dir", str(run)])
        def trained(_):
            run.mkdir(exist_ok=True)
            write_json(run / "smoke_training_completed.json", dict(diagnostic_only=True, full_baseline_data=False, steps=2))
            write_json(run / "local_paths.json", dict(description_tokenizer="cached-tokenizer"))
            write_csv(run / "train_population.csv", [dict(transcript="test words")], ["transcript"])
        with mock.patch("rime_training_cli.train", side_effect=trained), mock.patch("rime_training_cli.run_logged", side_effect=RuntimeError("decode failed")):
            with self.assertRaises(RuntimeError):
                smoke_test(args)
        self.assertFalse((run / "smoke_completed.json").exists())
        def generated(command, *a, **kw):
            self.assertIn("--allow-length-cap", command)
            target = run / "samples" / "smoke_reloaded"
            target.mkdir(parents=True)
            audio = target / "smoke_reload.wav"
            audio.write_bytes(wav_bytes(16))
            row = dict(audio_path=audio.relative_to(run).as_posix(), audio_sha256=sha256_file(audio))
            write_csv(target / "samples.csv", [row], list(row))
            return 1.0
        with mock.patch("rime_training_cli.train", side_effect=trained), mock.patch("rime_training_cli.run_logged", side_effect=generated), contextlib.redirect_stdout(io.StringIO()):
            smoke_test(args)
        receipt = json.loads((run / "smoke_completed.json").read_text())
        self.assertTrue(receipt["diagnostic_only"])
        self.assertTrue(receipt["not_a_baseline_score"])
        self.assertFalse((run / "training_completed.json").exists())

    def test_listening_score_rejects_changed_audio(self):
        run = self.root / "run"
        audio = run / "samples" / "baseline_tts" / "dev.wav"
        audio.parent.mkdir(parents=True)
        audio.write_bytes(wav_bytes(16))
        row = dict(system="baseline_tts", sentence_id="dev", reference_text="word",
                   audio_path=audio.relative_to(run).as_posix())
        write_csv(audio.parent / "samples.csv", [row], list(row))
        review = create_tts_review(run, systems=("baseline_tts",))
        (review / "audio" / "sample_0001.wav").write_bytes(wav_bytes(32))
        with self.assertRaisesRegex(ValueError, "Listening audio changed"):
            score_tts_review(run)

    def test_pinned_metadata_failure_and_fix_for_both_splits(self):
        module = self.upstream_dataset_converter()
        with self.assertRaises(TypeError):
            module.convert_dataset_str_to_list("audiofolder", "default", splits="train")
        install_dataset_metadata_compat(module)
        for split in ("train", "validation"):
            result = module.convert_dataset_str_to_list("audiofolder", "default", splits=split)
            self.assertEqual(result, [dict(name="audiofolder", config="default", split=split,
                                          metadata_dataset_name=None, samples=None)])

    def test_metadata_fix_preserves_explicit_metadata_and_validation(self):
        module = self.upstream_dataset_converter()
        install_dataset_metadata_compat(module)
        result = module.convert_dataset_str_to_list("audiofolder", "default", "metadata", "train")
        self.assertEqual(result[0]["metadata_dataset_name"], "metadata")
        with self.assertRaises(ValueError):
            module.convert_dataset_str_to_list("one+two", "default", splits="train+train")

    def test_metadata_fix_preserves_list_inputs_and_sample_weights(self):
        module = self.upstream_dataset_converter()
        install_dataset_metadata_compat(module)
        result = module.convert_dataset_str_to_list(["one", "two"], ["default", "default"],
                                                    splits=["train", "validation"],
                                                    dataset_samples=["3", "7"])
        self.assertEqual([r["samples"] for r in result], [3., 7.])
        self.assertEqual([r["metadata_dataset_name"] for r in result], [None, None])

    def test_connection_reset_is_retried(self):
        operation = mock.Mock(side_effect=[ConnectionResetError(104, "reset"), "done"])
        with mock.patch("vaani_source.time.sleep") as sleep, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(retry_network_call(operation, label="fixture", attempts=2), "done")
        self.assertEqual(operation.call_count, 2)
        sleep.assert_called_once_with(2)

    def test_permission_error_is_not_treated_as_transient(self):
        error = RuntimeError("forbidden")
        error.response = types.SimpleNamespace(status_code=403)
        operation = mock.Mock(side_effect=error)
        with mock.patch("vaani_source.time.sleep") as sleep, self.assertRaises(RuntimeError):
            retry_network_call(operation, label="fixture", attempts=5)
        self.assertEqual(operation.call_count, 1)
        sleep.assert_not_called()

    def test_cached_shard_does_not_make_remote_request(self):
        fetch = mock.Mock(return_value=str(self.root / "cached.parquet"))
        path = download_shard("audio/Maithili/train-00000-of-00001.parquet", "fixture-token", fetch=fetch)
        self.assertEqual(path.name, "cached.parquet")
        fetch.assert_called_once()
        self.assertTrue(fetch.call_args.kwargs["local_files_only"])
        self.assertEqual(fetch.call_args.kwargs["revision"], "9e6ed4f94f7060e633cbc500480623ae7521522c")

    def test_download_retries_preserve_pinned_filename(self):
        fetch = mock.Mock(side_effect=[FileNotFoundError(), ConnectionResetError(104, "reset"), str(self.root / "download.parquet")])
        filename = "audio/Maithili/train-00000-of-00001.parquet"
        with mock.patch("vaani_source.time.sleep"), contextlib.redirect_stdout(io.StringIO()):
            path = download_shard(filename, "fixture-token", fetch=fetch, attempts=2)
        self.assertEqual(path.name, "download.parquet")
        self.assertEqual(fetch.call_count, 3)
        self.assertTrue(all(c.kwargs["filename"] == filename for c in fetch.call_args_list))

    def test_shards_are_read_sequentially_and_failure_is_not_skipped(self):
        files = [f"audio/Maithili/train-{i:05d}-of-00002.parquet" for i in range(2)]
        events = []
        def download(filename, token, attempts):
            events.append(("download", filename))
            if filename == files[1]:
                raise RuntimeError("exhausted retries")
            return Path(filename)
        def read(path):
            events.append(("read", path.as_posix()))
            yield {"source": path.as_posix()}
        with contextlib.redirect_stdout(io.StringIO()):
            source = iter_source_records(files, "fixture-token", download=download, read_records=read)
            self.assertEqual(next(source)["source"], files[0])
            with self.assertRaises(RuntimeError):
                next(source)
        self.assertEqual([e[0] for e in events], ["download", "read", "download"])
        with self.assertRaises(ValueError):
            validate_shard_list(files[:1])

    def test_local_parquet_reader_preserves_audio_bytes(self):
        original = wav_bytes(16)
        row = dict(audio={"bytes": original, "path": "original.wav"}, transcript="words",
                   speakerID="speaker", UtteranceSequenceID=1, language="Maithili")
        parquet = mock.Mock()
        parquet.schema_arrow.names = list(SOURCE_COLUMNS)
        batch = mock.Mock()
        batch.to_pylist.return_value = [row]
        parquet.iter_batches.return_value = iter([batch])
        pq = types.ModuleType("pyarrow.parquet")
        pq.ParquetFile = mock.Mock(return_value=parquet)
        parent = types.ModuleType("pyarrow")
        parent.parquet = pq
        with mock.patch.dict(sys.modules, {"pyarrow": parent, "pyarrow.parquet": pq}):
            records = list(read_local_shard(self.root / "fixture.parquet"))
        self.assertEqual(records[0]["audio"]["bytes"], original)
        self.assertEqual(parquet.iter_batches.call_args.kwargs["use_threads"], False)
        self.assertEqual(parquet.iter_batches.call_args.kwargs["batch_size"], 16)
        parquet.close.assert_called_once()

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
