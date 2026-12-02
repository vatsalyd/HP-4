"""Part 1 batch pilot (P1-04 pilot runner) on real local WAV/CSV files with stand-in models.

Stand-ins replace DeepFilterNet, pyannote, IndicConformer and KenLM so the data contracts, ancestry,
resume and failure handling run anywhere; they produce no quality or throughput evidence.
"""
import copy
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import time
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
    from rime.part1_data import batch

CONFIG = ROOT / "configs/part1_data/batch_baseline10k_v1.json"
NODFN_CONFIG = ROOT / "configs/part1_data/batch_baseline10k_nodfn_v1.json"
DENOISING = ROOT / "configs/part1_data/denoising.json"
SCRIPT = ROOT / "scripts/data/part1_batch.py"
KNOWN = "हम घर जाइत छी"
VOCAB = set(KNOWN.split())
DEVANAGARI = re.compile("[ऀ-ॿ]")
# name: (seconds, silent). Behaviour is keyed by length in 0.1 s buckets (1600 samples at 16 kHz):
# DFN fails on 1.4 s (e); VAD finds no speech in f; segments are clip length minus 0.2 s, so the
# recognizer returns "" for c, crashes on d and returns out-of-vocabulary words for g.
CLIPS = {"vaani_mai_a": (1.0, False), "vaani_mai_b": (1.1, False), "vaani_mai_c": (1.2, False),
         "vaani_mai_d": (1.3, False), "vaani_mai_e": (1.4, False), "vaani_mai_f": (1.5, True),
         "vaani_mai_g": (1.6, False)}
EXPECTED = {"vaani_mai_a": "candidate", "vaani_mai_b": "candidate", "vaani_mai_c": "empty_hypothesis",
            "vaani_mai_d": "asr_failed", "vaani_mai_e": "dfn_failed", "vaani_mai_f": "vad_empty",
            "vaani_mai_g": "kenlm_drop"}


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def tone(seconds, seed, silent=False, rate=16000):
    """Noise between 0.2 s silent edges, or all silence."""
    samples = np.zeros(int(round(rate * seconds)), dtype=np.float32)
    if not silent:
        edge = int(rate * 0.2)
        samples[edge:-edge] = 0.2 * np.random.default_rng(seed).standard_normal(len(samples) - 2 * edge)
    return samples


def bucket(samples):
    return round(len(samples) / 1600)


class FakeKenLM:
    """Perplexity 100 for in-vocabulary sentences and 10,000 otherwise."""

    def __init__(self, binary=None):
        self.binary = binary

    def score(self, text, bos=True, eos=True):
        words = text.split()
        return -(2.0 if all(word in VOCAB for word in words) else 4.0) * (len(words) + 1)

    def __contains__(self, word):
        return word in VOCAB


def dfn_stand_in(fail_bucket=14):
    calls = []

    def run(samples, rate):
        calls.append(len(samples))
        if bucket(samples) == fail_bucket:
            raise RuntimeError("denoiser crashed")
        return samples * 0.5, {}
    return (run, dict(stand_in="dfn"), lambda: dict(device="cpu")), calls


def detector():
    def detect(samples, rate):
        voiced = np.flatnonzero(np.abs(samples) > 1e-4)
        return [] if not len(voiced) else [(voiced[0] / rate, (voiced[-1] + 1) / rate)]
    return detect, dict(stand_in="vad"), lambda: dict(device="cpu")


def recognizer():
    calls = []

    def recognize(samples, rate, decoder):
        calls.append(decoder)
        if bucket(samples) == 10:
            return ""
        if bucket(samples) == 11:
            raise RuntimeError("decoder crashed")
        if bucket(samples) == 14:
            return "अनजान शब्द"
        return KNOWN + "।"
    return (recognize, dict(stand_in="asr"), lambda: dict(onnx_providers=[["CPUExecutionProvider"]])), calls


def make_workspace(tmp):
    """Source inventory, raw audio, exclusion ledger, calibration KenLM files, a baseline manifest and a config."""
    repo = tmp / "repo"
    configs = repo / "configs/part1_data"
    configs.mkdir(parents=True)
    shutil.copyfile(DENOISING, configs / "denoising.json")
    denoising = json.loads(DENOISING.read_text(encoding="utf-8"))
    manifests, raw = repo / denoising["manifest_dir"], repo / "data/raw/vaani_maithili_v1/audio"
    raw.mkdir(parents=True)
    inventory, hashes = [], {}

    def add(source, audio, path, status="validated_pcm_wav"):
        inventory.append(dict(dict.fromkeys(INVENTORY_COLUMNS, ""), source_id=source, audio_sha256=audio,
                              audio_path=path, original_transcript=KNOWN, transcript_group="nonempty_original",
                              extraction_status="complete", audio_status=status, duration_seconds="1.0"))

    def clip(name, samples):
        path = raw / f"{name}.wav"
        sf.write(str(path), samples, 16000, subtype="PCM_16")
        hashes[name] = sha256_file(path)
        return path.relative_to(repo).as_posix()

    for index, (name, (seconds, silent)) in enumerate(CLIPS.items()):
        add(name, hashes.get(name) or "", clip(name, tone(seconds, index, silent)))
        inventory[-1]["audio_sha256"] = hashes[name]
    shutil.copyfile(raw / "vaani_mai_a.wav", raw / "vaani_mai_a_copy.wav")
    add("vaani_mai_a_copy", hashes["vaani_mai_a"], "data/raw/vaani_maithili_v1/audio/vaani_mai_a_copy.wav")
    add("vaani_mai_r", "", clip("vaani_mai_r", tone(1.0, 90)))
    inventory[-1]["audio_sha256"] = hashes["vaani_mai_r"]
    add("vaani_mai_x", "", clip("vaani_mai_x", tone(1.0, 91)), status="failed_validation")
    inventory[-1]["audio_sha256"] = hashes["vaani_mai_x"]
    write_rows(manifests / "source_inventory.csv", inventory, INVENTORY_COLUMNS)
    (manifests / "source_summary.json").write_text(json.dumps(dict(
        inventory_sha256=sha256_file(manifests / "source_inventory.csv"))), encoding="utf-8")
    ledger = manifests / denoising["reservation_ledger"]
    write_rows(ledger, [dict(r, reservation="development_only") for r in inventory if r["source_id"] == "vaani_mai_r"],
               INVENTORY_COLUMNS + ["reservation"])
    ledger.with_suffix(".summary.json").write_text(json.dumps(dict(reserved_audio_hashes=[hashes["vaani_mai_r"]])),
                                                   encoding="utf-8")
    calibration = repo / denoising["run_dir"]
    heldout = "हम घर\nजाइत छी\n"
    (calibration / "lm").mkdir(parents=True)
    (calibration / "lm/heldout.txt").write_text(heldout, encoding="utf-8")
    binary = calibration / f"lm/maithili_{denoising['kenlm']['order']}gram.binary"
    binary.write_bytes(b"stand-in kenlm")
    (calibration / "lm/build.json").write_text(json.dumps(dict(binary_sha256=sha256_file(binary))), encoding="utf-8")
    (calibration / "lm/summary.json").write_text(json.dumps(dict(perplexity_threshold=100.0)), encoding="utf-8")
    (calibration / "lm.json").write_text(json.dumps(dict(identity=dict(
        settings=denoising["kenlm"], corpus=dict(reserved_audio_hashes=1),
        text_sha256=dict(heldout=hashlib.sha256(heldout.encode("utf-8")).hexdigest())))), encoding="utf-8")
    manifest = tmp / "baseline_manifest.csv"
    names = ["vaani_mai_a", "vaani_mai_a"] + [n for n in CLIPS if n != "vaani_mai_a"] + ["vaani_mai_r", "vaani_mai_x"]
    write_rows(manifest, [dict(pair_id=f"p{i}", audio_sha256=hashes[n], text=KNOWN) for i, n in enumerate(names)]
               + [dict(pair_id="p_missing", audio_sha256=hashlib.sha256(b"missing").hexdigest(), text=KNOWN)],
               ["pair_id", "audio_sha256", "text"])
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config["selection"]["manifest_sha256"] = sha256_file(manifest)
    (configs / "batch_test.json").write_text(json.dumps(config), encoding="utf-8")
    return repo, manifest, configs / "batch_test.json", hashes


@unittest.skipUnless(HAVE_AUDIO, "numpy and soundfile are required")
class BatchPilot(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.repo, self.manifest, self.config_path, self.hashes = make_workspace(self.tmp)
        self.config, self.denoising = batch.load_config(self.config_path, self.repo)
        self.run = self.repo / self.config["run_dir"]

    def stage(self, name, *args, **kwargs):
        return getattr(batch, name)(self.repo, self.config, self.denoising, *args, **kwargs)

    def chain(self):
        results = [self.stage("build_items", self.manifest), self.stage("dfn_stage", dfn_stand_in()[0]),
                   self.stage("vad_stage", detector())]
        asr, calls = recognizer()
        results += [self.stage("asr_stage", asr), self.stage("lm_stage", load=FakeKenLM), self.stage("export_stage")]
        return results, calls

    def test_real_config_is_rnnt_only_with_dfn_and_pinned_pyannote(self):
        config, _ = batch.load_config(CONFIG, ROOT)
        self.assertEqual(config["asr"], {"decoder": "rnnt"})
        self.assertTrue(config["dfn"]["enabled"])
        self.assertEqual(config["vad"]["model_repo"], "pyannote/segmentation-3.0")
        base = json.loads(CONFIG.read_text(encoding="utf-8"))
        for change in (lambda c: c["asr"].update(decoder="ctc"), lambda c: c["vad"].update(revision="main"),
                       lambda c: c["vad"].update(device="cpu"), lambda c: c.update(extra=1),
                       lambda c: c["parsing"].update(digits="roman"), lambda c: c["dfn"].pop("decision")):
            bad = copy.deepcopy(base)
            change(bad)
            path = self.tmp / "bad.json"
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                batch.load_config(path, ROOT)
        shared = dict(self.config, run_dir=self.denoising["run_dir"])
        with self.assertRaises(ValueError):
            batch.locations(self.repo, shared, self.denoising)

    def test_nodfn_control_differs_from_the_dfn_run_only_in_dfn_and_folders(self):
        control, _ = batch.load_config(NODFN_CONFIG, ROOT)
        treated, _ = batch.load_config(CONFIG, ROOT)
        self.assertFalse(control["dfn"]["enabled"])
        self.assertIn("100-clip", control["dfn"]["decision"])
        def shared(config):
            return {key: value for key, value in config.items() if key not in ("dfn", "run_dir", "output_dir")}
        self.assertEqual(shared(control), shared(treated))
        for key in ("run_dir", "output_dir"):
            mine, theirs = PurePosixPath(control[key]), PurePosixPath(treated[key])
            self.assertNotEqual(mine, theirs)
            self.assertNotIn(theirs, mine.parents)
            self.assertNotIn(mine, theirs.parents)

    def test_without_dfn_vad_reads_the_original_audio_and_the_dfn_stage_refuses(self):
        self.config = dict(self.config, dfn=dict(enabled=False, decision="control arm"))
        self.stage("build_items", self.manifest)
        transform, calls = dfn_stand_in()
        with self.assertRaisesRegex(ValueError, "disabled"):
            self.stage("dfn_stage", transform)
        self.assertEqual(calls, [])
        self.assertEqual(self.stage("vad_stage", detector())["items_without_vad_input"], 0)
        self.stage("asr_stage", recognizer()[0])
        self.stage("lm_stage", load=FakeKenLM)
        self.stage("export_stage")
        self.assertFalse((self.run / "dfn.csv").exists())
        self.assertFalse((self.repo / self.config["output_dir"] / "dfn").exists())
        vad = {row["source_id"]: row for row in read_csv(self.run / "vad.csv")}
        self.assertEqual({source: row["input_sha256"] for source, row in vad.items()},
                         {source: self.hashes[source] for source in CLIPS})
        self.assertEqual(json.loads((self.run / "vad.json").read_text(encoding="utf-8"))["identity"]["input"],
                         "original")
        candidates = {row["source_id"]: row for row in read_csv(self.run / "candidates.csv")}
        # Without DFN, clip e (whose DFN crashes in the treated arm) reaches ASR; every other outcome is unchanged.
        self.assertEqual({source: row["reason"] for source, row in candidates.items()},
                         dict(EXPECTED, vaani_mai_e="candidate"))
        self.assertEqual({row["dfn_status"] for row in candidates.values()}, {""})
        summary = json.loads((self.run / "summary.json").read_text(encoding="utf-8"))
        self.assertIsNone(summary["timing"]["dfn"]["projected_pool_hours"])

    def test_items_keep_manifest_clips_and_refuse_dev_missing_or_invalid_audio(self):
        result = self.stage("build_items", self.manifest)
        items = read_csv(self.run / "items.csv")
        self.assertEqual([i["source_id"] for i in items], sorted(CLIPS))
        self.assertEqual(result["excluded"], {"reserved_development_audio": 1, "not_in_source_inventory": 1,
                                              "no_validated_extracted_audio": 1})
        first = items[0]
        self.assertEqual((first["inventory_rows_with_hash"], first["manifest_rows_with_hash"]), ("2", "2"))
        before = (self.run / "items.csv").read_bytes()
        self.stage("build_items", self.manifest)
        self.assertEqual((self.run / "items.csv").read_bytes(), before)
        wrong = dict(self.config, selection=dict(self.config["selection"], manifest_sha256="0" * 64))
        with self.assertRaises(ValueError):
            batch.build_items(self.repo, wrong, self.denoising, self.manifest)
        with (self.run / "items.csv").open("a", encoding="utf-8") as stream:
            stream.write("tampered\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.stage("dfn_stage", dfn_stand_in()[0])

    def test_chain_records_every_outcome_and_never_keeps_empty_or_failed_text(self):
        results, calls = self.chain()
        self.assertEqual(set(calls), {"rnnt"})
        candidates = {row["source_id"]: row for row in read_csv(self.run / "candidates.csv")}
        self.assertEqual({source: row["reason"] for source, row in candidates.items()}, EXPECTED)
        self.assertEqual({s for s, row in candidates.items() if row["candidate"] == "true"}, {"vaani_mai_a", "vaani_mai_b"})
        self.assertEqual(candidates["vaani_mai_a"]["parsed_text"], KNOWN + "।")
        dfn, vad, asr = ({r["source_id"]: r for r in read_csv(self.run / f"{s}.csv")} for s in ("dfn", "vad", "asr"))
        self.assertEqual(dfn["vaani_mai_e"]["status"], "failed")
        self.assertFalse((self.repo / self.config["output_dir"] / "dfn/vaani_mai_e.wav").exists())
        self.assertNotIn("vaani_mai_e", vad)
        for source in ("vaani_mai_a", "vaani_mai_b"):
            self.assertEqual(dfn[source]["parent_audio_sha256"], self.hashes[source])
            self.assertEqual(vad[source]["input_sha256"], dfn[source]["derived_sha256"])
            self.assertEqual(asr[source]["input_sha256"], vad[source]["segment_sha256"])
            self.assertEqual(vad[source]["segment_id"], f"{source}#seg_0")
            self.assertEqual(sha256_file(self.repo / vad[source]["segment_path"]), vad[source]["segment_sha256"])
            self.assertLessEqual(abs(int(vad[source]["start_ms"]) - 100), 1)
            self.assertLessEqual(abs(int(vad[source]["end_ms"]) - int(CLIPS[source][0] * 1000 - 100)), 1)
        self.assertEqual(vad["vaani_mai_f"]["status"], "vad_empty")
        self.assertEqual(asr["vaani_mai_d"]["status"], "failed")
        summary = json.loads((self.run / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["candidates"], 2)
        self.assertEqual(summary["pool_clips_for_projection"], 7)
        self.assertEqual(set(summary["timing"]), {"dfn", "vad", "asr"})
        self.assertIn("not a training manifest", summary["note"])
        for result in results:
            self.assertIsNone(DEVANAGARI.search(json.dumps(result, ensure_ascii=False)), result)

    def test_resume_retries_only_failures_and_ignores_a_torn_journal_line(self):
        self.stage("build_items", self.manifest)
        first = self.stage("dfn_stage", dfn_stand_in()[0])
        self.assertEqual(first["processed_this_run"], 7)
        with (self.run / "dfn.journal.csv").open("a", encoding="utf-8", newline="") as stream:
            stream.write("vaani_mai_a,dfn,deadbeef")  # a crash mid-row: no row_end, no newline
        transform, calls = dfn_stand_in(fail_bucket=None)
        second = self.stage("dfn_stage", transform)
        self.assertEqual((second["processed_this_run"], second["already_done"]), (1, 6))
        self.assertEqual(calls, [int(16000 * 1.4)])
        self.assertEqual(second["status_counts"], {"complete": 7})
        limited = self.stage("vad_stage", detector(), limit=2)
        self.assertEqual((limited["processed_this_run"], limited["pending_after_limit"]), (2, 5))
        rest = self.stage("vad_stage", detector())
        self.assertEqual((rest["processed_this_run"], rest["already_done"]), (5, 2))
        with self.assertRaises(ValueError):
            self.stage("vad_stage", detector(), limit=0)

    def test_changed_source_audio_or_settings_stop_the_run(self):
        self.stage("build_items", self.manifest)
        sf.write(str(self.repo / "data/raw/vaani_maithili_v1/audio/vaani_mai_b.wav"), tone(1.1, 99), 16000,
                 subtype="PCM_16")
        with self.assertRaisesRegex(ValueError, "Source audio changed"):
            self.stage("dfn_stage", dfn_stand_in()[0])
        sf.write(str(self.repo / "data/raw/vaani_maithili_v1/audio/vaani_mai_b.wav"), tone(1.1, 1), 16000,
                 subtype="PCM_16")
        self.stage("dfn_stage", dfn_stand_in()[0])
        self.stage("vad_stage", detector())
        moved = dict(self.config, vad=dict(self.config["vad"], pad_seconds=0.3))
        with self.assertRaisesRegex(ValueError, "changed"):
            batch.vad_stage(self.repo, moved, self.denoising, detector())

    def test_lm_uses_only_the_verified_calibration_kenlm(self):
        results, _ = self.chain()
        roles = {row["kenlm_text_role"] for row in read_csv(self.run / "lm.csv")}
        self.assertLessEqual(roles, {"train", "heldout"})
        binary = self.repo / self.denoising["run_dir"] / f"lm/maithili_{self.denoising['kenlm']['order']}gram.binary"
        original = binary.read_bytes()
        binary.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "binary changed"):
            self.stage("lm_stage", load=FakeKenLM)
        binary.write_bytes(original)
        summary = self.repo / self.denoising["run_dir"] / "lm/summary.json"
        summary.write_text(json.dumps(dict(perplexity_threshold=500.0)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "threshold"):
            self.stage("lm_stage", load=FakeKenLM)

    def test_vad_fetch_pins_the_revision_and_the_detector_checks_the_files(self):
        model_dir = self.repo / self.config["vad"]["model_dir"]

        def download(repo_id, revision, local_dir, token, allow_patterns):
            self.assertEqual((repo_id, revision, token), (self.config["vad"]["model_repo"],
                                                          self.config["vad"]["revision"], "secret"))
            Path(local_dir).mkdir(parents=True, exist_ok=True)
            for name in batch.VAD_FILES:
                (Path(local_dir) / name).write_bytes(name.encode())

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "HF_TOKEN"):
                batch.fetch_vad_model(self.repo, self.config, download=download)
        with patch.dict(os.environ, {"HF_TOKEN": "secret"}):
            result = batch.fetch_vad_model(self.repo, self.config, download=download)
        self.assertNotIn("secret", json.dumps(result))
        receipt = model_dir.parent / f"{model_dir.name}.fetch.json"
        self.assertNotIn("secret", receipt.read_text(encoding="utf-8"))
        self.assertEqual(batch._verify_vad_model(model_dir, self.config["vad"]), result["files"])
        (model_dir / "pytorch_model.bin").write_bytes(b"other weights")
        with self.assertRaisesRegex(ValueError, "changed"):
            batch._verify_vad_model(model_dir, self.config["vad"])

    def test_parse_text_is_cleanup_only(self):
        self.assertEqual(batch.parse_text("  [noise] हम  (हँसी) घर {ghar} <unk> जाइत ,  छी । "), "हम घर जाइत, छी।")
        self.assertEqual(batch.parse_text("क़"), "क़")  # NFC keeps the excluded nukta form decomposed
        self.assertEqual(batch.parse_text("क‍ष​"), "क‍ष")
        self.assertEqual(batch.parse_text("१२ 3"), "12 3")
        self.assertEqual(batch.parse_text("12", "devanagari"), "१२")
        self.assertEqual(batch.parse_text("१२", "keep"), "१२")
        self.assertEqual(batch.parse_text("“हम”—घर…"), '"हम"-घर...')
        self.assertEqual(batch.parse_text("[UNK] [NOISE]"), "")

    def test_cli_stops_cleanly_and_prints_counts_only(self):
        command = [sys.executable, "-B", str(SCRIPT), "--repo", str(self.repo), "--config", str(self.config_path)]
        missing = subprocess.run(command + ["export"], capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(missing.returncode, 1)
        self.assertIn("Batch run stopped: No item list yet", missing.stderr)
        built = subprocess.run(command + ["items", "--baseline-manifest", str(self.manifest)],
                               capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(built.returncode, 0, built.stderr)
        self.assertEqual(json.loads(built.stdout)["items"], 7)
        records = {path.name.split("_")[0]: json.loads(path.read_text(encoding="utf-8"))
                   for path in (self.run / "compute").glob("*.json")}
        self.assertEqual((records["export"]["status"], records["items"]["status"]), ("failed", "complete"))
        self.assertIn("No item list yet", records["export"]["error"])
        self.assertEqual((records["items"]["gpu_count"], records["items"]["gpu_hours"]), (0, 0.0))

    def test_compute_record_counts_gpu_time_vram_and_failures(self):
        folder = self.tmp / "compute"
        gpus = lambda: [dict(index="0", name="NVIDIA GeForce RTX 3060", driver="550.54", memory_total_mib="12288")]
        samples = iter([100, 900, 300])
        with batch.ComputeRecord(folder, "asr", 1, heartbeat_seconds=0.05, gpus=gpus,
                                 vram=lambda pid: next(samples, 50)) as record:
            time.sleep(0.4)
        done = json.loads(record.path.read_text(encoding="utf-8"))
        self.assertEqual((done["status"], done["gpu_type"], done["gpu_count"], done["gpu_driver"]),
                         ("complete", "NVIDIA GeForce RTX 3060", 1, "550.54"))
        self.assertGreaterEqual(done["elapsed_seconds"], 0.3)
        self.assertEqual(done["gpu_hours"], done["elapsed_hours"])
        self.assertEqual(done["peak_vram_mib_sampled"], 900)
        self.assertEqual(done["cpu_hours"], 0.0)
        self.assertTrue((folder / "environments" / f"{done['environment_sha256']}.txt").is_file())
        with self.assertRaises(RuntimeError):
            with batch.ComputeRecord(folder, "dfn", 1, heartbeat_seconds=0.05, gpus=gpus, vram=lambda pid: 0) as failed:
                raise RuntimeError("out of memory")
        crashed = json.loads(failed.path.read_text(encoding="utf-8"))
        self.assertEqual(crashed["status"], "failed")
        self.assertIn("out of memory", crashed["error"])
        with batch.ComputeRecord(folder, "lm", 0, heartbeat_seconds=0.05, gpus=gpus) as cpu:
            pass
        cpu_only = json.loads(cpu.path.read_text(encoding="utf-8"))
        self.assertEqual((cpu_only["gpu_type"], cpu_only["gpu_hours"]), ("none", 0.0))

    def test_export_writes_the_spec_compute_ledger_including_interrupted_jobs(self):
        self.chain()
        folder = self.run / "compute"
        gpus = lambda: [dict(index="0", name="NVIDIA GeForce RTX 3060", driver="550.54", memory_total_mib="12288")]
        with batch.ComputeRecord(folder, "dfn", 1, heartbeat_seconds=0.05, gpus=gpus, vram=lambda pid: 512) as record:
            pass
        killed = json.loads(record.path.read_text(encoding="utf-8"))
        killed.update(stage="asr", status="running", end="", pid=99999999, gpu_hours=0.5, elapsed_hours=0.5,
                      heartbeat_utc=(datetime.now(timezone.utc) - timedelta(hours=1)).isoformat())
        (folder / "asr_20261107000000_99999999.json").write_text(json.dumps(killed), encoding="utf-8")
        result = self.stage("export_stage")
        with (self.run / "compute_ledger.csv").open(encoding="utf-8", newline="") as stream:
            header = next(csv.reader(stream))
        self.assertEqual(header[:17], ["run_id", "part", "purpose", "gpu_type", "gpu_count", "start", "end",
                                       "elapsed_hours", "gpu_hours", "status", "parent_run", "data_hash",
                                       "model_hash", "precision", "trainable_params", "peak_vram", "quality_artifact"])
        ledger = {row["stage"]: row for row in read_csv(self.run / "compute_ledger.csv")}
        self.assertEqual((ledger["asr"]["status"], ledger["dfn"]["status"]), ("interrupted", "complete"))
        self.assertEqual(ledger["dfn"]["peak_vram"], "512 MiB (sampled)")
        self.assertEqual(ledger["dfn"]["parent_run"], "items")
        summary = json.loads((self.run / "summary.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(summary["compute"]["gpu_hours_total"], 0.5)
        self.assertEqual(summary["compute"]["jobs_by_status"], {"complete": 1, "interrupted": 1})
        self.assertGreaterEqual(result["gpu_hours_total"], 0.5)

    def test_environment_change_blocks_resume(self):
        self.stage("build_items", self.manifest)
        self.stage("dfn_stage", dfn_stand_in()[0])
        changed = dict(batch.environment_fingerprint(), packages_sha256="0" * 64)
        with patch.object(batch, "environment_fingerprint", return_value=changed):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.stage("dfn_stage", dfn_stand_in()[0])

    def test_gpu_queries_parse_nvidia_smi(self):
        listing = "0, NVIDIA GeForce RTX 3060, 550.54, 12288\n1, Tesla V100-SXM2-32GB, 580.178.04, 32768\n"
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}):
            self.assertEqual([g["name"] for g in batch.gpu_inventory(query=lambda args: listing)],
                             ["Tesla V100-SXM2-32GB"])
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            self.assertEqual(len(batch.gpu_inventory(query=lambda args: listing)), 2)
            self.assertEqual(batch.gpu_inventory(query=lambda args: ""), [])
        self.assertEqual(batch.process_vram_mib(42, query=lambda args: "42, 1500\n7, 900\n42, 100\n"), 1600)
        self.assertEqual(batch._nvidia_smi(["--version"], run=lambda *a, **k: (_ for _ in ()).throw(OSError())), "")


if __name__ == "__main__":
    unittest.main()
