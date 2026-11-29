"""Calibration comparison stages on real local WAV/CSV files with stand-in models.

Stand-ins replace DeepFilterNet, Silero, IndicConformer and KenLM so the data contracts run anywhere;
they produce no quality evidence. RealModels loads the actual models on SSH when
RIME_REAL_MODEL_TESTS=1 is set in the matching environment.
"""
import copy
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.common.artifacts import sha256_file
from rime.part1_data.preparation import INVENTORY_COLUMNS

HAVE_AUDIO = all(importlib.util.find_spec(name) for name in ("numpy", "soundfile"))
if HAVE_AUDIO:
    import numpy as np
    import soundfile as sf
    from rime.part1_data import denoise, denoise_audit

CONFIG = ROOT / "configs/part1_data/denoising.json"
AUDIT_CONFIG = ROOT / "configs/part1_data/denoise_audit_v1.json"
RATES = [16000, 16000, 8000, 16000, 48000, 16000, 22050, 16000]
CHANNELS = [1, 2, 1, 1, 1, 1, 1, 2]
SILENT = 3
WORDS = ("हम घर जाइत छी अहाँ की करैत ओ बजार गेल छथि आइ मौसम नीक अछि गाम पोखरि माछ भात "
         "दालि बच्चा स्कूल किताब पढ़ैत").split()


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def burst(rate, seconds, seed, silent=False):
    """Broadband noise between 0.2 s silent edges, so cross-correlation has one sharp peak."""
    samples = np.zeros(int(rate * seconds), dtype=np.float32)
    if not silent:
        edge = int(rate * 0.2)
        samples[edge:-edge] = 0.2 * np.random.default_rng(seed).standard_normal(len(samples) - 2 * edge)
    return samples


def make_workspace(repo, config):
    """v2-like calibration/audit export, source inventory and exclusion ledger with its summary."""
    dev, manifests = repo / config["dev_dir"], repo / config["manifest_dir"]
    inventory, reserved = [], set()
    def add(source, audio, text, group="nonempty_original", status="validated_pcm_wav"):
        inventory.append(dict(dict.fromkeys(INVENTORY_COLUMNS, ""), source_id=source, audio_sha256=audio,
                              original_transcript=text, transcript_group=group, audio_status=status))
    for split, count in (("calibration", len(RATES)), ("audit", 3)):
        clips = []
        for index in range(count):
            source = f"vaani_mai_{split[:3]}_{index:02d}"
            rate, channels = (RATES[index], CHANNELS[index]) if split == "calibration" else (16000, 1)
            samples = burst(rate, 1.0 + 0.1 * index, index, silent=split == "calibration" and index == SILENT)
            path = dev / split / "audio" / f"{source}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(path), np.stack([samples] * channels, axis=1), rate, subtype="PCM_16")
            digest = sha256_file(path)
            clips.append(dict(source_id=source, audio_path=f"audio/{source}.wav", audio_sha256=digest))
            add(source, digest, f"आरक्षित {split} {index}")
            reserved.add(digest)
        write_rows(dev / split / "clips.csv", clips, ["source_id", "audio_path", "audio_sha256"])
    (dev / "selection.json").write_text(json.dumps(dict(calibration=len(RATES), audit=3)), encoding="utf-8")
    v1_calibration = hashlib.sha256(b"v1-calibration").hexdigest()
    add("vaani_mai_v1", v1_calibration, "आरक्षित पुरान")
    reserved.add(v1_calibration)
    rng = random.Random(7)
    for index in range(150):
        text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 8))) + "।"
        add(f"vaani_mai_pool_{index:03d}", hashlib.sha256(f"pool-{index}".encode()).hexdigest(), text)
    add("vaani_mai_dup", hashlib.sha256(b"pool-0").hexdigest(), "दोहराएल आवाज")
    add("vaani_mai_empty", hashlib.sha256(b"empty").hexdigest(), "", "empty_original")
    add("vaani_mai_marker", hashlib.sha256(b"marker").hexdigest(), "[unintelligible] फिल्टर", "restricted_marker")
    add("vaani_mai_broken", hashlib.sha256(b"broken").hexdigest(), "टूटल फाइल", status="failed_validation")
    add("vaani_mai_tags", hashlib.sha256(b"tags").hexdigest(), "<noise> !!! ...")
    write_rows(manifests / "source_inventory.csv", inventory, INVENTORY_COLUMNS)
    (manifests / "source_summary.json").write_text(json.dumps(dict(
        inventory_sha256=sha256_file(manifests / "source_inventory.csv"))), encoding="utf-8")
    ledger = manifests / config["reservation_ledger"]
    write_rows(ledger, [dict(r, reservation="development_only") for r in inventory if r["audio_sha256"] in reserved],
               INVENTORY_COLUMNS + ["reservation"])
    ledger.with_suffix(".summary.json").write_text(json.dumps(dict(reserved_audio_hashes=sorted(reserved))),
                                                   encoding="utf-8")


def fake(function, label="stand-in"):
    calls = []
    def run(samples, rate):
        calls.append(len(samples))
        return function(samples, rate)
    return (run, dict(stand_in=label), lambda: dict(device="cpu")), calls


def fake_vad(samples, rate):
    voiced = np.flatnonzero(np.abs(samples) > 1e-4)
    if not len(voiced):
        raise denoise.NoSpeech()
    return samples[voiced[0]:voiced[-1] + 1], dict(trim_start_seconds=f"{voiced[0] / rate:.6f}",
                                                    trim_end_seconds=f"{(len(samples) - voiced[-1] - 1) / rate:.6f}")


def fake_recognizer(fail=lambda samples: False):
    calls = []
    def recognize(samples, rate, decoder):
        calls.append(decoder)
        if fail(samples):
            raise RuntimeError("decoder crashed")
        if np.abs(samples).max() < 1e-4:
            return ""
        return "हम घर जाइत छी" if decoder == "ctc" else "हम घर जाइत छी, अहाँ"
    return (recognize, dict(stand_in="asr"), lambda: dict(onnx_providers=[["CPUExecutionProvider"]])), calls


def fake_kenlm_tools(calls):
    def run(command, stdin=None, stdout=None, check=False):
        calls.append(Path(command[0]).name)
        if Path(command[0]).name == "lmplz":
            stdout.write(b"\\data\\\n" + stdin.read())
        else:
            shutil.copyfile(command[1], command[2])
        return subprocess.CompletedProcess(command, 0)
    return run


class FakeLM:
    def __init__(self, binary):
        self.vocabulary = set((Path(binary).parent / "train.txt").read_text(encoding="utf-8").split())

    def score(self, text, bos=True, eos=True):
        return -sum(0.5 if word in self.vocabulary else 3.0 for word in text.split()) - 0.5

    def __contains__(self, word):
        return word in self.vocabulary


def snapshot(*roots):
    return {p: sha256_file(p) for root in roots for p in Path(root).rglob("*") if p.is_file()}


def read_sheet(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


@unittest.skipUnless(HAVE_AUDIO, "needs numpy and soundfile (p1-asr or p1-denoise environment)")
class ConfigAndHelpers(unittest.TestCase):
    def test_config_targets_v2_calibration_and_pins_models(self):
        config = denoise.load_config(CONFIG)
        self.assertEqual(config["dev_dir"], "evaluation/dev/part1_maithili_200_v2")
        self.assertEqual(config["reservation_ledger"], "dev_reserved_part1_maithili_200_v2.csv")
        self.assertEqual(config["denoiser"]["release_zip_sha256"],
                         "49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2")
        self.assertEqual(config["asr"]["revision"], "2a77d305038dfc502fd9464e7d028b90381976cb")
        self.assertEqual((config["asr"]["language"], config["asr"]["decoders"]), ("mai", ["ctc", "rnnt"]))
        self.assertEqual(config["asr"]["providers"][0], "CUDAExecutionProvider")
        self.assertNotIn("audit", json.dumps(config))

    def test_config_rejects_wrong_ledger_extra_keys_and_bad_settings(self):
        base = json.loads(CONFIG.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temp:
            for change in (lambda c: c.update(reservation_ledger="dev_reserved.csv"),
                           lambda c: c.update(extra=1),
                           lambda c: c["asr"].update(decoders=["beam"]),
                           lambda c: c["kenlm"].update(keep_quantile=0)):
                config = copy.deepcopy(base)
                change(config)
                path = Path(temp) / "config.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                with self.subTest(config=json.dumps(config)[:60]), self.assertRaises(ValueError):
                    denoise.load_config(path)

    def test_text_normalization_and_character_distance(self):
        self.assertEqual(denoise.normalize_text("नमस्ते, दुनिया। <noise> [unintelligible] Hello!"),
                         "नमस्ते दुनिया hello")
        self.assertEqual(denoise.normalize_text("क्‍ष"), "क्ष")
        self.assertAlmostEqual(denoise.char_distance("abc", "abd"), 1 / 3)
        self.assertEqual(denoise.char_distance("", ""), 0)
        self.assertEqual(denoise.char_distance("ab", "abcd"), denoise.char_distance("abcd", "ab"))

    def test_remote_model_downloads_are_pinned_to_the_configured_revision(self):
        calls = []
        hub = SimpleNamespace(snapshot_download=lambda repo_id, **kw: calls.append(("snapshot", repo_id, kw)),
                              hf_hub_download=lambda repo_id, filename, **kw: calls.append(("file", repo_id, kw)))
        requests = denoise.pin_hub_revision(hub, "ai4bharat/model", "abc123")
        hub.snapshot_download(repo_id="ai4bharat/model", token=None)
        hub.snapshot_download("ai4bharat/model", revision="main")
        hub.hf_hub_download("ai4bharat/model", "vocab.json")
        hub.snapshot_download(repo_id="other/model")
        self.assertEqual([c[2].get("revision") for c in calls], ["abc123", "abc123", "abc123", None])
        self.assertEqual(calls[0][2]["token"], None)
        self.assertEqual([r["revision"] for r in requests], ["abc123", "abc123", "abc123", None])
        with self.assertRaisesRegex(ValueError, "not the pinned"):
            hub.snapshot_download(repo_id="ai4bharat/model", revision="def456")

    def test_cpu_fallback_is_refused_and_missing_cuda_libraries_do_not_crash_preload(self):
        cuda = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        denoise.check_providers([cuda, cuda], cuda)
        for used in ([cuda, ["CPUExecutionProvider"]], []):
            with self.subTest(used=used), self.assertRaises(RuntimeError):
                denoise.check_providers(used, cuda)
        with patch("importlib.util.find_spec", return_value=None):
            self.assertEqual(denoise.preload_cuda_libraries(), [])
        with tempfile.TemporaryDirectory() as temp:
            broken = Path(temp) / "cudnn/lib/libcudnn_adv.so.9"
            broken.parent.mkdir(parents=True)
            broken.write_bytes(b"not a shared library")
            with patch("importlib.util.find_spec", return_value=SimpleNamespace(submodule_search_locations=[temp])):
                self.assertEqual(denoise.preload_cuda_libraries(), [])
            for name in ("cublas/lib/libnvblas.so.12", "cublas/lib/libcublasLt.so.12", "cufft/lib/libcufftw.so.11",
                         "cufft/lib/libcufft.so.11", "cusparse/lib/libcusparse.so.12"):
                (Path(temp) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(temp) / name).write_bytes(b"stand-in")
            with patch("importlib.util.find_spec", return_value=SimpleNamespace(submodule_search_locations=[temp])), \
                    patch("ctypes.CDLL") as load:
                loaded = denoise.preload_cuda_libraries()
            self.assertEqual(sorted(loaded), ["libcublasLt.so.12", "libcudnn_adv.so.9", "libcufft.so.11"])
            self.assertEqual(len(load.call_args_list), 3)

    def test_lag_and_length_drift(self):
        signal = burst(16000, 1.0, 1)
        self.assertEqual(denoise.estimate_lag(signal, np.concatenate([np.zeros(8, np.float32), signal[:-8]]), 16000), 8)
        self.assertEqual(denoise.estimate_lag(signal, np.concatenate([signal[5:], np.zeros(5, np.float32)]), 16000), -5)
        self.assertEqual(len(denoise.fit_length(np.ones(101), 100)), 100)
        self.assertEqual(len(denoise.fit_length(np.ones(98), 100)), 100)
        with self.assertRaisesRegex(ValueError, "length_changed_by_3"):
            denoise.fit_length(np.ones(103), 100)


@unittest.skipUnless(HAVE_AUDIO, "needs numpy and soundfile (p1-asr or p1-denoise environment)")
class CalibrationPipeline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name) / "repo"
        self.config = denoise.load_config(CONFIG)
        self.config["kenlm"]["heldout_fraction"] = 0.25
        make_workspace(self.repo, self.config)
        self.paths = denoise.locations(self.repo, self.config)
        self.calibration = {r["source_id"]: r for r in read_csv(self.paths["dev"] / "calibration/clips.csv")}
        self.ids = sorted(self.calibration)

    def derive(self, arm, function, label="stand-in"):
        transform, calls = fake(function, label)
        return denoise.derive(self.repo, self.config, arm, transform), calls

    def manifest(self, arm):
        return {r["source_id"]: r for r in read_csv(self.paths["output"] / arm / "derived_manifest.csv")}

    def run_all(self):
        self.derive("resample", lambda s, r: (s * 0.5, {}))
        self.derive("dfn", lambda s, r: (s * np.nan if r == 8000 else s * 0.25, {}))
        self.derive("vad", fake_vad)
        denoise.transcribe(self.repo, self.config, fake_recognizer()[0])
        denoise.language_model(self.repo, self.config, run=fake_kenlm_tools([]), load=FakeLM)

    def test_derived_audio_is_mono_pcm16_bound_to_its_parent_and_originals_are_untouched(self):
        before = {p: sha256_file(p) for p in self.paths["dev"].rglob("*") if p.is_file()}
        result, calls = self.derive("resample", lambda s, r: (s * 0.5, {}))
        self.assertEqual(result["status_counts"], {"complete": len(RATES)})
        self.assertEqual(len(calls), len(RATES))
        for index, source in enumerate(self.ids):
            row = self.manifest("resample")[source]
            path = self.repo / row["derived_path"]
            info = sf.info(str(path))
            self.assertEqual(row["parent_audio_sha256"], self.calibration[source]["audio_sha256"])
            self.assertEqual(row["derived_sha256"], sha256_file(path))
            self.assertEqual((info.channels, info.samplerate, info.subtype, info.frames),
                             (1, RATES[index], "PCM_16", int(row["parent_samples"])))
            self.assertEqual((row["parent_channels"], row["lag_samples"]), (str(CHANNELS[index]), "0"))
        self.assertEqual({p: sha256_file(p) for p in self.paths["dev"].rglob("*") if p.is_file()}, before)
        self.assertTrue((self.paths["run"] / "derive_resample.json").is_file())
        self.assertEqual(json.loads((self.paths["run"] / "derive_resample.attempts.json").read_text())[-1]["device"], "cpu")

    def test_delay_and_length_drift_are_recorded_not_hidden(self):
        self.derive("dfn", lambda s, r: (np.concatenate([np.zeros(8, np.float32), s])[:len(s) + 1], {}))
        for source, row in self.manifest("dfn").items():
            self.assertEqual(row["derived_samples"], row["parent_samples"])
            if source != self.ids[SILENT]:
                self.assertEqual(row["lag_samples"], "8")

    def test_failures_stay_failures_and_a_rerun_retries_only_them(self):
        def flaky(samples, rate):
            if rate == 8000:
                return samples * np.nan, {}
            return (np.concatenate([samples, np.zeros(10, np.float32)]) if rate == 22050 else samples), {}
        result, _ = self.derive("dfn", flaky)
        self.assertEqual(result["status_counts"], {"complete": 6, "failed": 2})
        failed = {s: r for s, r in self.manifest("dfn").items() if r["status"] == "failed"}
        self.assertIn("nonfinite", failed[self.ids[RATES.index(8000)]]["failure_reason"])
        self.assertIn("length_changed_by_10", failed[self.ids[RATES.index(22050)]]["failure_reason"])
        for source, row in failed.items():
            self.assertEqual((row["derived_path"], row["derived_sha256"]), ("", ""))
            self.assertFalse((self.paths["output"] / "dfn" / f"{source}.wav").exists())
        result, calls = self.derive("dfn", lambda s, r: (s, {}))
        self.assertEqual((len(calls), result["status_counts"]), (2, {"complete": len(RATES)}))
        with self.assertRaisesRegex(ValueError, "use new run/output versions"):
            self.derive("dfn", lambda s, r: (s, {}), label="different model")

    def test_changed_derived_audio_is_refused(self):
        self.derive("resample", lambda s, r: (s, {}))
        target = self.repo / self.manifest("resample")[self.ids[0]]["derived_path"]
        target.write_bytes(target.read_bytes() + b"\0\0")
        with self.assertRaisesRegex(ValueError, "changed or missing"):
            self.derive("resample", lambda s, r: (s, {}))

    def test_vad_no_speech_is_a_rejection_and_trimming_never_lengthens(self):
        result, _ = self.derive("vad", fake_vad)
        self.assertEqual(result["status_counts"], {"complete": len(RATES) - 1, "rejected_no_speech": 1})
        rows = self.manifest("vad")
        self.assertEqual(rows[self.ids[SILENT]]["failure_reason"], "vad_found_no_speech")
        for source, row in rows.items():
            if row["status"] == "complete":
                self.assertLess(int(row["derived_samples"]), int(row["parent_samples"]))
                self.assertAlmostEqual(float(row["trim_start_seconds"]), 0.2, places=2)
        shutil.rmtree(self.paths["output"] / "vad")
        (self.paths["run"] / "derive_vad.json").unlink()
        result, _ = self.derive("vad", lambda s, r: (np.concatenate([s, s]), {}))
        self.assertEqual(result["status_counts"], {"failed": len(RATES)})

    def test_out_of_range_output_is_counted_as_clipping(self):
        self.derive("dfn", lambda s, r: (s * 20, {}))
        for source, row in self.manifest("dfn").items():
            data, _ = sf.read(str(self.repo / row["derived_path"]))
            self.assertLessEqual(np.abs(data).max(), 1.0)
            self.assertEqual(int(row["clipped_samples"]) > 0, source != self.ids[SILENT])

    def test_asr_binds_every_transcript_to_its_input_and_parent_and_resumes(self):
        self.derive("resample", lambda s, r: (s, {}))
        self.derive("dfn", lambda s, r: (s * np.nan if r == 8000 else s, {}))
        self.derive("vad", fake_vad)
        crash_length = int(22050 * (1.0 + 0.1 * RATES.index(22050)))
        recognizer, calls = fake_recognizer(fail=lambda s: len(s) == crash_length)
        result = denoise.transcribe(self.repo, self.config, recognizer)
        self.assertEqual(result["inputs_by_arm"], dict(original=8, resample=8, dfn=7, vad=7))
        rows = read_csv(self.paths["run"] / "asr/transcripts.csv")
        self.assertEqual(len(rows), 30 * 2)
        for row in rows:
            self.assertEqual(row["input_sha256"], sha256_file(self.repo / row["input_path"]))
            self.assertEqual(row["parent_audio_sha256"], self.calibration[row["source_id"]]["audio_sha256"])
        self.assertNotIn(self.ids[RATES.index(8000)], {r["source_id"] for r in rows if r["arm"] == "dfn"})
        failed = [r for r in rows if r["status"] == "failed"]
        self.assertTrue(failed and all("decoder crashed" in r["failure_reason"] for r in failed))
        recognizer, calls = fake_recognizer()
        result = denoise.transcribe(self.repo, self.config, recognizer)
        self.assertEqual((len(calls), result["status_counts"]), (len(failed), {"complete": 60}))
        with self.assertRaisesRegex(ValueError, "use new run/output versions"):
            denoise.transcribe(self.repo, self.config, (recognizer[0], dict(stand_in="other"), recognizer[2]))

    def test_language_model_uses_only_training_eligible_unique_text(self):
        self.derive("resample", lambda s, r: (s, {}))
        denoise.transcribe(self.repo, self.config, fake_recognizer()[0])
        tools = []
        report = denoise.language_model(self.repo, self.config, run=fake_kenlm_tools(tools), load=FakeLM)
        lm = self.paths["run"] / "lm"
        lines = [line for name in ("train", "heldout") for line in (lm / f"{name}.txt").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(lines), 150)
        for banned in ("आरक्षित", "दोहराएल", "फिल्टर", "टूटल", "।", "noise"):
            self.assertFalse(any(banned in line for line in lines), banned)
        self.assertEqual(report["corpus"]["skipped_rows"], dict(
            reserved_development_audio=12, no_usable_transcript=3, duplicate_audio=1, empty_after_normalization=1))
        self.assertTrue(report["corpus"]["heldout_lines"] and report["perplexity_threshold"] > 0)
        scores = read_csv(lm / "scores.csv")
        self.assertEqual(len(scores), len(read_csv(self.paths["run"] / "asr/transcripts.csv")))
        silent = [s for s in scores if s["source_id"] == self.ids[SILENT]]
        self.assertTrue(silent and all((s["lm_status"], s["kenlm_keep"]) == ("empty_hypothesis", "false") for s in silent))
        self.assertEqual(tools, ["lmplz", "build_binary"])
        denoise.language_model(self.repo, self.config, run=fake_kenlm_tools(tools), load=FakeLM)
        self.assertEqual(len(tools), 2)
        binary = lm / "maithili_3gram.binary"
        binary.write_bytes(binary.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "binary changed"):
            denoise.language_model(self.repo, self.config, run=fake_kenlm_tools(tools), load=FakeLM)

    def test_inconsistent_exclusion_evidence_is_refused(self):
        items = denoise.calibration_items(self.paths)
        ledger = self.paths["manifests"] / self.config["reservation_ledger"]
        summary_path = ledger.with_suffix(".summary.json")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary_path.write_text(json.dumps(dict(reserved_audio_hashes=summary["reserved_audio_hashes"][1:])))
        with self.assertRaisesRegex(ValueError, "disagree"):
            denoise.lm_corpus(self.paths, self.config, items)
        removed = items[0]["audio_sha256"]
        rows = [r for r in read_csv(ledger) if r["audio_sha256"] != removed]
        write_rows(ledger, rows, INVENTORY_COLUMNS + ["reservation"])
        summary_path.write_text(json.dumps(dict(reserved_audio_hashes=sorted({r["audio_sha256"] for r in rows}))))
        with self.assertRaisesRegex(ValueError, "missing from the exclusion ledger"):
            denoise.lm_corpus(self.paths, self.config, items)
        make_workspace(self.repo, self.config)
        with (self.paths["manifests"] / "source_inventory.csv").open("a", encoding="utf-8") as stream:
            stream.write("extra\n")
        with self.assertRaisesRegex(ValueError, "summary hash"):
            denoise.lm_corpus(self.paths, self.config, items)

    def test_report_accounts_for_every_clip_and_makes_no_gate_claim(self):
        empty = denoise.compare(self.repo, self.config)
        self.assertEqual(empty["arms"]["dfn"]["status_counts"], {"missing": len(RATES)})
        self.run_all()
        report = denoise.compare(self.repo, self.config)
        for arm in denoise.ARMS:
            self.assertEqual(sum(report["arms"][arm]["status_counts"].values()), len(RATES))
        self.assertEqual(report["arms"]["vad"]["status_counts"]["rejected_no_speech"], 1)
        self.assertEqual(report["arms"]["dfn"]["status_counts"]["failed"], 1)
        self.assertEqual(report["arms"]["dfn"]["max_abs_lag_ms"], 0)
        self.assertEqual(report["asr"]["dfn/ctc"]["transcribed"], len(RATES) - 1)
        self.assertGreater(report["asr"]["original/decoder_disagreement"], 0)
        self.assertEqual(report["asr"]["resample/ctc"]["mean_char_distance_vs_original"], 0)
        self.assertEqual(report["kenlm"]["original/ctc"]["scored"], len(RATES) - 1)
        self.assertIn("no gate decision", report["note"])
        self.assertEqual(json.loads((self.paths["run"] / "comparison.json").read_text(encoding="utf-8")), report)

    def test_listening_pack_is_blinded_complete_and_keeps_the_mapping_private(self):
        self.derive("resample", lambda s, r: (s, {}))
        self.derive("dfn", lambda s, r: (s * np.nan if r == 8000 else s * 0.5, {}))
        result = denoise.listening_pack(self.repo, self.config)
        self.assertEqual((result["pairs"], result["missing_pairs"]), (len(RATES) - 1, [self.ids[RATES.index(8000)]]))
        pack = self.paths["listening"]
        with (pack / "listening_sheet.csv").open(encoding="utf-8") as stream:
            sheet_text = stream.read()
        self.assertTrue(sheet_text.startswith(",".join(denoise.LISTENING_COLUMNS)))
        for hidden in self.ids + ["resample", "dfn"]:
            self.assertNotIn(hidden, sheet_text)
        mapping = read_csv(self.paths["run"] / "listening_mapping_private.csv")
        self.assertEqual({m["audio_1_arm"] for m in mapping}, {"resample", "dfn"})
        for pair in mapping:
            for side in ("1", "2"):
                self.assertEqual(sha256_file(pack / f"audio/{pair['pair_id']}_{side}.wav"), pair[f"audio_{side}_sha256"])
        self.assertEqual(sorted(p.name for p in pack.iterdir()), ["README.txt", "audio", "listening_sheet.csv"])
        with self.assertRaises(FileExistsError):
            denoise.listening_pack(self.repo, self.config)

    def test_the_sealed_audit_half_is_never_opened(self):
        audit = (self.paths["dev"] / "audit").resolve()
        before = {p: sha256_file(p) for p in audit.rglob("*") if p.is_file()}
        opened, path_open, sound_read = [], Path.open, sf.read
        def spy_open(path, *args, **kwargs):
            opened.append(Path(path).resolve())
            return path_open(path, *args, **kwargs)
        def spy_read(path, *args, **kwargs):
            opened.append(Path(path).resolve())
            return sound_read(path, *args, **kwargs)
        with patch.object(Path, "open", spy_open), patch("soundfile.read", spy_read):
            self.run_all()
            denoise.compare(self.repo, self.config)
            denoise.listening_pack(self.repo, self.config)
        self.assertTrue(opened)
        self.assertFalse([p for p in opened if p.is_relative_to(audit)])
        self.assertEqual({p: sha256_file(p) for p in audit.rglob("*") if p.is_file()}, before)

    def test_command_line_exit_codes(self):
        script = ROOT / "scripts/data/denoise_calibration.py"
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        missing = subprocess.run([sys.executable, "-B", str(script)], capture_output=True, text=True, env=environment)
        self.assertEqual(missing.returncode, 2)
        report = subprocess.run([sys.executable, "-B", str(script), "--repo", str(self.repo), "report"],
                                capture_output=True, text=True, encoding="utf-8", env=environment)
        self.assertEqual(report.returncode, 0, report.stderr)
        self.assertEqual(json.loads(report.stdout)["calibration_items"], len(RATES))
        pack = subprocess.run([sys.executable, "-B", str(script), "--repo", str(self.repo), "pack"],
                              capture_output=True, text=True, encoding="utf-8", env=environment)
        self.assertEqual(pack.returncode, 1)
        self.assertIn("Calibration comparison stopped", pack.stderr)
        tables = subprocess.run([sys.executable, "-B", str(script), "--repo", str(self.repo), "tables"],
                                capture_output=True, text=True, encoding="utf-8", env=environment)
        self.assertEqual(tables.returncode, 1)
        self.assertIn("Run the earlier stages first", tables.stderr)

    def test_tables_give_every_clip_one_row_and_refuse_a_changed_export(self):
        with self.assertRaisesRegex(ValueError, "Run the earlier stages first"):
            denoise.export_tables(self.repo, self.config)
        self.run_all()
        result = denoise.export_tables(self.repo, self.config)
        folder = self.repo / result["folder"]
        self.assertEqual(sorted(p.name for p in folder.iterdir() if not p.name.startswith(".")),
                         ["full_pipeline.csv", "only_conformer.csv", "tables.json"])
        only_columns, full_columns = denoise.table_columns(["ctc", "rnnt"])
        self.assertFalse([c for c in only_columns if "kenlm" in c or "perplexity" in c or "dfn" in c])
        sheets = {}
        for name, columns in (("only_conformer", only_columns), ("full_pipeline", full_columns)):
            raw = (folder / f"{name}.csv").read_bytes()
            self.assertTrue(raw.startswith(b"\xef\xbb\xbf"), "Excel needs the UTF-8 byte-order mark")
            self.assertEqual(hashlib.sha256(raw).hexdigest(), result["tables"][f"{name}.csv"])
            fields, rows = read_sheet(folder / f"{name}.csv")
            self.assertEqual(fields, columns)
            self.assertEqual([r["source_id"] for r in rows], self.ids)
            sheets[name] = {r["source_id"]: r for r in rows}
        text = {(r["arm"], r["source_id"], r["decoder"]): r for r in read_csv(self.paths["run"] / "asr/transcripts.csv")}
        keep = {(r["arm"], r["source_id"], r["decoder"]): r for r in read_csv(self.paths["run"] / "lm/scores.csv")}
        failed = self.ids[RATES.index(8000)]
        for source in self.ids:
            only, full = sheets["only_conformer"][source], sheets["full_pipeline"][source]
            self.assertEqual(only["audio_sha256"], self.calibration[source]["audio_sha256"])
            for decoder in ("ctc", "rnnt"):
                self.assertEqual(only[f"{decoder}_text"], text[("original", source, decoder)]["text"])
                if source == failed:
                    self.assertEqual((full["dfn_status"], full[f"{decoder}_status"], full[f"{decoder}_text"],
                                      full[f"{decoder}_kenlm_keep"]), ("failed", "no_dfn_audio", "", "false"))
                else:
                    self.assertEqual(full["dfn_audio_sha256"], self.manifest("dfn")[source]["derived_sha256"])
                    self.assertEqual(full[f"{decoder}_text"], text[("dfn", source, decoder)]["text"])
                    self.assertEqual((full[f"{decoder}_perplexity"], full[f"{decoder}_kenlm_keep"]),
                                     (keep[("dfn", source, decoder)]["perplexity"], keep[("dfn", source, decoder)]["kenlm_keep"]))
        self.assertEqual(sheets["full_pipeline"][self.ids[SILENT]]["rnnt_lm_status"], "empty_hypothesis")
        self.assertEqual(result["dfn_status_counts"], {"complete": len(RATES) - 1, "failed": 1})
        self.assertEqual(denoise.export_tables(self.repo, self.config), result)
        path = self.paths["run"] / "asr/transcripts.csv"
        rows = read_csv(path)
        for row in rows:
            if (row["arm"], row["source_id"], row["decoder"]) == ("dfn", self.ids[0], "rnnt"):
                row["text"] = "बदलल पाठ"
        write_rows(path, rows, denoise.TRANSCRIPT_COLUMNS)
        with self.assertRaisesRegex(ValueError, "older than"):
            denoise.export_tables(self.repo, self.config)
        denoise.language_model(self.repo, self.config, run=fake_kenlm_tools([]), load=FakeLM)
        before = snapshot(folder)
        with self.assertRaisesRegex(ValueError, "already holds a different export"):
            denoise.export_tables(self.repo, self.config)
        self.assertEqual(snapshot(folder), before)


@unittest.skipUnless(HAVE_AUDIO, "needs numpy and soundfile (p1-asr or p1-denoise environment)")
class SealedAuditRun(unittest.TestCase):
    """The frozen calibration recipe on the audit half, in its own folders, reporting counts only."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name) / "repo"
        configs = self.repo / "configs/part1_data"
        configs.mkdir(parents=True)
        calibration = json.loads(CONFIG.read_text(encoding="utf-8"))
        calibration["kenlm"]["heldout_fraction"] = 0.25
        (configs / CONFIG.name).write_text(json.dumps(calibration), encoding="utf-8")
        self.audit_path = configs / AUDIT_CONFIG.name
        shutil.copyfile(AUDIT_CONFIG, self.audit_path)
        self.config, self.calibration = denoise_audit.load_config(self.audit_path, self.repo)
        make_workspace(self.repo, self.calibration)
        for arm, function in (("resample", lambda s, r: (s * 0.5, {})), ("dfn", lambda s, r: (s * 0.25, {})),
                              ("vad", fake_vad)):
            denoise.derive(self.repo, self.calibration, arm, fake(function)[0])
        denoise.transcribe(self.repo, self.calibration, fake_recognizer()[0])
        denoise.language_model(self.repo, self.calibration, run=fake_kenlm_tools([]), load=FakeLM)
        self.paths = denoise.locations(self.repo, self.config)
        self.frozen = denoise.locations(self.repo, self.calibration)
        self.audit = {r["source_id"]: r for r in read_csv(self.paths["dev"] / "audit/clips.csv")}

    def stages(self):
        return [denoise_audit.derive(self.repo, self.config, "resample", fake(lambda s, r: (s * 0.5, {}))[0]),
                denoise_audit.derive(self.repo, self.config, "dfn", fake(lambda s, r: (s * 0.25, {}))[0]),
                denoise_audit.transcribe(self.repo, self.config, fake_recognizer()[0])]

    def test_audit_config_keeps_the_calibration_recipe_and_its_own_folders(self):
        config, calibration = denoise_audit.load_config(AUDIT_CONFIG, ROOT)
        self.assertEqual({k: v for k, v in config.items() if k not in ("run_dir", "output_dir")},
                         {k: v for k, v in calibration.items() if k not in ("run_dir", "output_dir")})
        self.assertEqual((config["run_dir"], config["output_dir"]),
                         ("runs/part1_data/denoise_audit_v1", "data/processed/part1_denoised_audit_v1"))
        base = json.loads(AUDIT_CONFIG.read_text(encoding="utf-8"))
        for change in (dict(run_dir=calibration["run_dir"]), dict(output_dir=calibration["output_dir"] + "/audit"),
                       dict(run_dir=calibration["output_dir"]), dict(extra=1),
                       dict(calibration_config="../denoising.json"), dict(schema_version="other")):
            self.audit_path.write_text(json.dumps(dict(base, **change)), encoding="utf-8")
            with self.subTest(change=change), self.assertRaises(ValueError):
                denoise_audit.load_config(self.audit_path, self.repo)

    def test_sealed_run_touches_only_audit_folders_and_reports_no_text(self):
        calibration_state = snapshot(self.frozen["run"], self.frozen["output"], self.paths["dev"])
        results = self.stages()
        results.append(denoise_audit.language_model(self.repo, self.config, self.calibration, load=FakeLM))
        results.append(denoise_audit.export_tables(self.repo, self.config))
        self.assertEqual(snapshot(self.frozen["run"], self.frozen["output"], self.paths["dev"]), calibration_state)
        self.assertTrue(all(r["note"] == denoise_audit.SEALED for r in results))
        reported = json.dumps(results, ensure_ascii=False)
        for leak in ("हम", "जाइत", "kenlm_keep", "kept", "perplexity_threshold", "distance"):
            self.assertNotIn(leak, reported)
        self.assertEqual([r["status_counts"] for r in results[:2]], [{"complete": 3}] * 2)
        rows = read_csv(self.paths["run"] / "asr/transcripts.csv")
        self.assertEqual(len(rows), 3 * 3 * 2)
        for row in rows:
            self.assertEqual(row["parent_audio_sha256"], self.audit[row["source_id"]]["audio_sha256"])
            self.assertEqual(row["input_sha256"], sha256_file(self.repo / row["input_path"]))
        self.assertFalse((self.paths["output"] / "vad").exists())
        with self.assertRaisesRegex(ValueError, "only the resample-only control and DeepFilterNet"):
            denoise_audit.derive(self.repo, self.config, "vad", fake(fake_vad)[0])
        frozen = json.loads((self.frozen["run"] / "lm/summary.json").read_text(encoding="utf-8"))
        sealed = json.loads((self.paths["run"] / "lm/summary.json").read_text(encoding="utf-8"))
        self.assertEqual(sealed["perplexity_threshold"], frozen["perplexity_threshold"])
        self.assertEqual(len(read_csv(self.paths["run"] / "lm/scores.csv")), len(rows))
        self.assertFalse((self.paths["run"] / "lm/train.txt").exists(), "the audit must not rebuild KenLM")
        for name in ("only_conformer.csv", "full_pipeline.csv"):
            _, sheet = read_sheet(self.paths["run"] / "tables" / name)
            self.assertEqual(sorted(r["source_id"] for r in sheet), sorted(self.audit))
        self.assertEqual(results[-1]["dfn_status_counts"], {"complete": 3})

    def test_calibration_kenlm_is_reused_only_after_verification(self):
        self.stages()
        lm = self.frozen["run"] / "lm"
        for path, damage, message in ((lm / "maithili_3gram.binary", lambda b: b + b"x", "binary changed"),
                                      (lm / "heldout.txt", lambda b: b + "नव\n".encode(), "held-out text changed"),
                                      (lm / "summary.json", lambda b: b.replace(b'"perplexity_threshold": ',
                                                                               b'"perplexity_threshold": 1'),
                                       "threshold differs")):
            original = path.read_bytes()
            path.write_bytes(damage(original))
            with self.subTest(file=path.name), self.assertRaisesRegex(ValueError, message):
                denoise_audit.language_model(self.repo, self.config, self.calibration, load=FakeLM)
            path.write_bytes(original)
        ledger = self.paths["manifests"] / self.config["reservation_ledger"]
        removed = next(iter(self.audit.values()))["audio_sha256"]
        kept = [r for r in read_csv(ledger) if r["audio_sha256"] != removed]
        write_rows(ledger, kept, INVENTORY_COLUMNS + ["reservation"])
        ledger.with_suffix(".summary.json").write_text(
            json.dumps(dict(reserved_audio_hashes=sorted({r["audio_sha256"] for r in kept}))), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing from the exclusion ledger"):
            denoise_audit.language_model(self.repo, self.config, self.calibration, load=FakeLM)
        self.assertFalse((self.paths["run"] / "lm/scores.csv").exists())

    def test_command_line_prints_counts_only(self):
        script = ROOT / "scripts/data/denoise_audit.py"
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        def cli(*arguments):
            return subprocess.run([sys.executable, "-B", str(script), "--config", str(self.audit_path),
                                   "--repo", str(self.repo), *arguments],
                                  capture_output=True, text=True, encoding="utf-8", env=environment)
        self.assertEqual(subprocess.run([sys.executable, "-B", str(script)], capture_output=True,
                                        env=environment).returncode, 2)
        early = cli("tables")
        self.assertEqual(early.returncode, 1)
        self.assertIn("Audit run stopped: Run the earlier stages first", early.stderr)
        self.assertEqual(cli("derive", "--arm", "vad").returncode, 2)
        self.stages()
        denoise_audit.language_model(self.repo, self.config, self.calibration, load=FakeLM)
        done = cli("tables")
        self.assertEqual(done.returncode, 0, done.stderr)
        result = json.loads(done.stdout)
        self.assertEqual((result["rows"], result["note"]), (3, denoise_audit.SEALED))
        self.assertNotIn("हम", done.stdout)


@unittest.skipUnless(HAVE_AUDIO and os.environ.get("RIME_REAL_MODEL_TESTS") == "1",
                     "real-model checks run on SSH with RIME_REAL_MODEL_TESTS=1")
class RealModels(unittest.TestCase):
    """Load and run the pinned models; this proves the stage wiring, not any quality result."""

    def setUp(self):
        self.config = denoise.load_config(CONFIG)
        self.signal = burst(16000, 2.0, 3)

    def test_deepfilternet_round_trip_keeps_length_and_records_weights(self):
        if not importlib.util.find_spec("df"):
            self.skipTest("run in .cache/venvs/p1-denoise")
        run, identity, stats = denoise.dfn_transform(ROOT, self.config)
        output, _ = run(self.signal, 16000)
        self.assertLessEqual(abs(len(output) - len(self.signal)), denoise.MAX_LENGTH_DRIFT)
        self.assertTrue(np.isfinite(output).all())
        self.assertIn("config.ini", identity["model_files"])
        self.assertTrue(any(name.startswith("checkpoints/") for name in identity["model_files"]))
        self.assertIn("device", stats())

    def test_silero_rejects_silence(self):
        if not importlib.util.find_spec("silero_vad"):
            self.skipTest("run in .cache/venvs/p1-asr")
        run, _, _ = denoise.vad_transform(ROOT, self.config)
        with self.assertRaises(denoise.NoSpeech):
            run(np.zeros(32000, dtype=np.float32), 16000)

    def test_indicconformer_decodes_offline_on_the_configured_providers(self):
        if not importlib.util.find_spec("transformers"):
            self.skipTest("run in .cache/venvs/p1-asr")
        recognize, _, stats = denoise.indicconformer(ROOT, self.config)
        for decoder in self.config["asr"]["decoders"]:
            self.assertIsInstance(recognize(self.signal, 16000, decoder), str)
        requests = [r for r in stats()["hub_requests"] if r["repo_id"] == self.config["asr"]["repo"]]
        self.assertTrue(requests)
        self.assertEqual({r["revision"] for r in requests}, {self.config["asr"]["revision"]})
        import torch
        if torch.cuda.is_available():
            self.assertTrue(any(p[0] == "CUDAExecutionProvider" for p in stats()["onnx_providers"]))

    def test_kenlm_tools_build_and_score_a_model(self):
        if not importlib.util.find_spec("kenlm"):
            self.skipTest("run in .cache/venvs/p1-asr")
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp) / "repo"
            config = copy.deepcopy(self.config)
            config["kenlm"].update(bin_dir=str(ROOT / config["kenlm"]["bin_dir"]), heldout_fraction=0.25)
            make_workspace(repo, config)
            transcripts = denoise.locations(repo, config)["run"] / "asr/transcripts.csv"
            write_rows(transcripts, [dict(arm="original", source_id="x", decoder="ctc", status="complete",
                                          text="हम घर जाइत छी")], denoise.TRANSCRIPT_COLUMNS)
            report = denoise.language_model(repo, config)
            self.assertGreater(report["perplexity_threshold"], 0)


if __name__ == "__main__":
    unittest.main()
