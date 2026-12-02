"""Offline contract tests for the active Part 4 evaluator scaffolding."""

from __future__ import annotations

import csv
import math
import tempfile
import unittest
from pathlib import Path
import sys
import types
import wave

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "evaluation"))

from rime.part4_evaluator.contracts import (
    ClipInput,
    read_manifest,
    validate_score_rows,
    write_score_csv,
    write_score_diagnostics,
)
from score_part4 import (
    _configure_whisper_generation,
    _load_wave,
    _speaker_embedding,
    _transcribe,
    character_error_rate,
    heard_candidate,
)


class Part4ContractTests(unittest.TestCase):
    def test_pronunciation_proxy_and_candidate_decision_use_audio_text(self):
        self.assertEqual(character_error_rate("kal meeting hai", "kal meeting hai!"), 0.0)
        self.assertEqual(character_error_rate("தமிழ் சொல்", "தமிழ் சொல்"), 0.0)
        self.assertEqual(heard_candidate("the speaker said ghar today", "ghar", "khar"), "ghar")
        self.assertEqual(heard_candidate("ghar and khar", "ghar", "khar"), "unclear")
        self.assertEqual(heard_candidate("unrelated words", "ghar", "khar"), "unclear")

    def test_whisper_transcription_uses_auto_language_for_hinglish(self):
        from contextlib import nullcontext

        class Wave:
            def cpu(self):
                return self

            def numpy(self):
                return [0.0, 0.1]

        class Features:
            def to(self, *, device, dtype):
                self.device, self.dtype = device, dtype
                return self

        class Processor:
            def __init__(self):
                self.features = Features()

            def __call__(self, audio, *, sampling_rate, return_tensors):
                self.sampling_rate = sampling_rate
                return types.SimpleNamespace(input_features=self.features)

            def batch_decode(self, tokens, *, skip_special_tokens):
                return ["अर्जुन हमेशा"]

        class Parameter:
            dtype = "fp16"

        class Model:
            def __init__(self):
                self.calls = []

            def parameters(self):
                return iter((Parameter(),))

            def generate(self, **kwargs):
                self.calls.append(kwargs)
                return [1, 2, 3]

        torch_stub = types.SimpleNamespace(inference_mode=nullcontext)
        processor, model = Processor(), Model()
        transcript = _transcribe(Wave(), "hinglish", processor, model, torch_stub, "cpu")
        self.assertEqual(transcript, "अर्जुन हमेशा")
        self.assertEqual(processor.sampling_rate, 16000)
        self.assertEqual(processor.features.dtype, "fp16")
        self.assertEqual(model.calls[0]["task"], "transcribe")
        self.assertIsNone(model.calls[0]["language"])
        self.assertNotIn("forced_decoder_ids", model.calls[0])

    def test_whisper_generation_maps_are_rebuilt_from_pinned_tokenizer(self):
        generation = types.SimpleNamespace()
        tokenizer = types.SimpleNamespace(
            get_vocab=lambda: {
                "<|en|>": 10,
                "<|hi|>": 11,
                "<|ta|>": 12,
                "<|transcribe|>": 20,
                "<|translate|>": 21,
                "<|notimestamps|>": 22,
            }
        )
        _configure_whisper_generation(generation, tokenizer)
        self.assertEqual(generation.lang_to_id, {"<|en|>": 10, "<|hi|>": 11, "<|ta|>": 12})
        self.assertEqual(generation.task_to_id, {"transcribe": 20, "translate": 21})
        self.assertTrue(generation.is_multilingual)

    def test_manifest_accepts_hinglish_and_tamil_and_normalizes_aliases(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            (root / "a.wav").write_bytes(b"a")
            (root / "ref.wav").write_bytes(b"r")
            with (root / "input.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=("clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast"))
                writer.writeheader()
                writer.writerow(dict(clip_id="h1", audio_path="a.wav", language="Hinglish", text="kal meeting hai", reference_audio_path="ref.wav", target_word="kal", contrast="khal"))
                writer.writerow(dict(clip_id="t1", audio_path="a.wav", language="Tamil", text="தமிழ்", reference_audio_path="ref.wav", target_word="", contrast=""))
            clips = read_manifest(root / "input.csv", allowed_roots=(root,))
            self.assertEqual([c.language for c in clips], ["hinglish", "ta"])

    def test_manifest_can_continue_without_optional_speaker_reference(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            (root / "a.wav").write_bytes(b"a")
            fields = ("clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast")
            with (root / "input.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow(dict(clip_id="x", audio_path="a.wav", language="Hindi", text="नमस्ते", reference_audio_path="", target_word="", contrast=""))
            with self.assertRaisesRegex(ValueError, "reference_audio_path is required"):
                read_manifest(root / "input.csv", allowed_roots=(root,))
            clips = read_manifest(root / "input.csv", allowed_roots=(root,), require_reference=False)
            self.assertEqual(len(clips), 1)
            self.assertIsNone(clips[0].reference_audio_path)

    def test_manifest_rejects_answers_path_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            (root / "answers").mkdir()
            (root / "answers" / "a.wav").write_bytes(b"a")
            fields = ("clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast")
            with (root / "input.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow(dict(clip_id="x", audio_path="answers/a.wav", language="Hindi", text="x", reference_audio_path="", target_word="", contrast=""))
            with self.assertRaisesRegex(ValueError, "answer-side"):
                read_manifest(root / "input.csv", allowed_roots=(root,), require_reference=False)

    def test_score_contract_requires_three_scores_per_clip(self):
        clip = ClipInput("x", Path("x"), "hi", "word", Path("ref.wav"), "ghar", "khar")
        rows = [dict(clip_id="x", criterion=c, score=0.5, predicted_word="ghar") for c in ("naturalness", "pronunciation", "speaker_similarity")]
        validate_score_rows([clip], rows)
        with self.assertRaisesRegex(ValueError, "outside"):
            validate_score_rows([clip], [dict(rows[0], score=float("nan")), *rows[1:]])
        with self.assertRaisesRegex(ValueError, "invalid predicted_word"):
            validate_score_rows([clip], [dict(rows[0], predicted_word="target_word"), *rows[1:]])

    def test_missing_reference_keeps_blank_speaker_row_and_rejects_fake_zero(self):
        clip = ClipInput("x", Path("x"), "hi", "word", None, "", "")
        rows = [
            dict(clip_id="x", criterion="naturalness", score=0.7, predicted_word=""),
            dict(clip_id="x", criterion="pronunciation", score=0.6, predicted_word=""),
            dict(clip_id="x", criterion="speaker_similarity", score="", predicted_word=""),
        ]
        validate_score_rows([clip], rows)
        with self.assertRaisesRegex(ValueError, "must be blank without a reference"):
            validate_score_rows([clip], [*rows[:2], dict(rows[2], score=0.0)])
        with self.assertRaisesRegex(ValueError, "missing or nonnumeric score"):
            validate_score_rows([clip], [dict(rows[0], score=""), *rows[1:]])

    def test_score_csv_preserves_unavailable_value_and_diagnostic(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            clip = ClipInput("x", root / "x.wav", "hi", "word", None, "", "")
            rows = [
                dict(clip_id="x", criterion="naturalness", score=0.7, predicted_word=""),
                dict(clip_id="x", criterion="pronunciation", score=0.6, predicted_word=""),
                dict(clip_id="x", criterion="speaker_similarity", score="", predicted_word=""),
            ]
            score_path = root / "scores.csv"
            write_score_csv(score_path, [clip], rows)
            with score_path.open(encoding="utf-8", newline="") as stream:
                result = list(csv.DictReader(stream))
            self.assertEqual(len(result), 3)
            self.assertEqual(result[0]["score"], "0.70000000")
            self.assertEqual(result[2]["criterion"], "speaker_similarity")
            self.assertEqual(result[2]["score"], "")

            diagnostic_path = root / "scores_diagnostics.csv"
            write_score_diagnostics(diagnostic_path, [{
                "clip_id": "x",
                "criterion": "speaker_similarity",
                "status": "unavailable",
                "detail": "reference_audio_path is blank",
            }])
            with diagnostic_path.open(encoding="utf-8", newline="") as stream:
                diagnostics = list(csv.DictReader(stream))
            self.assertEqual(diagnostics[0]["status"], "unavailable")

    def test_score_csv_is_written_in_official_shape(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            clip = ClipInput("x", Path("x"), "hi", "word", Path("ref.wav"), "", "")
            rows = [dict(clip_id="x", criterion=c, score=0.5, predicted_word="") for c in ("naturalness", "pronunciation", "speaker_similarity")]
            target = Path(temp) / "scores.csv"
            write_score_csv(target, [clip], rows)
            with target.open(encoding="utf-8", newline="") as stream:
                self.assertEqual(next(csv.reader(stream)), ["clip_id", "criterion", "score", "predicted_word"])
                self.assertEqual(sum(1 for _ in csv.reader(stream)), 3)

    def test_speaker_audio_is_mono_16khz_with_playback_pace_preserved(self):
        try:
            import numpy as np
            import torch
        except ImportError as exc:
            self.skipTest(f"audio conversion dependencies unavailable: {exc}")

        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            duration = 0.25
            paths = []
            for sample_rate, channels in ((22050, 2), (48000, 1)):
                count = int(sample_rate * duration)
                time_axis = np.arange(count, dtype=np.float32) / sample_rate
                mono = (0.2 * np.sin(2 * math.pi * 220 * time_axis) * 32767).astype(np.int16)
                samples = np.column_stack((mono, mono)) if channels == 2 else mono
                path = root / f"audio_{sample_rate}.wav"
                with wave.open(str(path), "wb") as stream:
                    stream.setnchannels(channels)
                    stream.setsampwidth(2)
                    stream.setframerate(sample_rate)
                    stream.writeframes(samples.tobytes())
                paths.append((path, sample_rate))

            class WavReader:
                @staticmethod
                def read(path, dtype, always_2d):
                    with wave.open(str(path), "rb") as stream:
                        sample_rate = stream.getframerate()
                        channels = stream.getnchannels()
                        audio = np.frombuffer(stream.readframes(stream.getnframes()), dtype=np.int16)
                    audio = audio.reshape(-1, channels)
                    return (audio.astype(np.float32) / 32768.0), sample_rate

            # Exercise torchaudio when available and always force the SciPy
            # polyphase fallback. Both paths must preserve elapsed time.
            failing_torchaudio = types.SimpleNamespace(
                functional=types.SimpleNamespace(
                    resample=lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("backend unavailable"))
                )
            )
            try:
                import torchaudio
            except ImportError:
                converters = [failing_torchaudio]
            else:
                converters = [torchaudio, failing_torchaudio]
            waves = []
            for converter in converters:
                converted = [_load_wave(path, WavReader, np, torch, converter) for path, _ in paths]
                self.assertTrue(all(wave_.ndim == 1 for wave_ in converted))
                self.assertTrue(all(abs(wave_.numel() / 16000 - duration) < 1 / 16000 for wave_ in converted))
                waves.extend(converted)

            seen = []

            def processor(audio, sampling_rate, **kwargs):
                seen.append((sampling_rate, np.asarray(audio).ndim))
                return {"input_values": torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0)}

            class SpeakerModel:
                def __call__(self, **kwargs):
                    return types.SimpleNamespace(embeddings=torch.ones((1, 4)))

            for wave_ in waves:
                _speaker_embedding(wave_, processor, SpeakerModel(), torch, "cpu")
            self.assertEqual(seen, [(16000, 1)] * len(waves))
