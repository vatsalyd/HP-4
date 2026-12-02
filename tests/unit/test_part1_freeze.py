"""Verification tests for the Part 1 end-term freeze package (manifests, config, selection, hashes, anonymity)."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "src"))

from rime.common.protocol import hash_int, select  # noqa: E402


def load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe_cli = load_script("omnivoice_anchor_probe", "scripts/inference/omnivoice_anchor_probe_p1.py")
build_items_cli = load_script("build_probe_items", "scripts/evaluation/build_probe_items_p1.py")
select_p1_cli = load_script("select_part1_eval", "scripts/evaluation/select_part1_eval.py")


class Part1VoiceRawConfigTests(unittest.TestCase):
    def test_config_accepts_30_mai_items_with_raw_arm_and_no_anchors(self):
        cfg_path = ROOT / "configs/part1_data/part1_voice_raw.json"
        self.assertTrue(cfg_path.is_file())
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["items"]["languages"], ["mai"])
        self.assertEqual(cfg["items"]["n_expected"], 30)
        self.assertEqual([a["name"] for a in cfg["arms"]], ["raw"])
        self.assertEqual(cfg["base_arm"], "raw")
        probe_cli.check_arms(cfg["arms"], have_anchors=False, native_tempo=None,
                             languages=tuple(cfg["items"]["languages"]))


class Part1AppendixASelectionTests(unittest.TestCase):
    def test_pairs_selection_on_real_frozen_manifests(self):
        pipe = ROOT / "submission/endterm/part1/pipeline_manifest.csv"
        base = ROOT / "submission/endterm/part1/baseline_pipeline_manifest.csv"
        if not pipe.is_file() or not base.is_file():
            self.skipTest("Final manifests not present")
        seed = 20261201
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            receipt = select_p1_cli.run_pairs(seed, pipe, base, out, count=200)
            self.assertEqual(receipt["pipeline_manifest"]["total_rows"], 22555)
            self.assertEqual(receipt["pipeline_manifest"]["selected_rows"], 200)
            self.assertEqual(receipt["baseline_manifest"]["total_rows"], 10031)
            self.assertEqual(receipt["baseline_manifest"]["selected_rows"], 200)
            self.assertEqual(receipt["pipeline_manifest"]["sha256"][:8], "582b22a2")
            self.assertEqual(receipt["baseline_manifest"]["sha256"][:8], "271fdc8a")

            with (out / "part1_400_pairs.csv").open(encoding="utf-8") as stream:
                combined = list(csv.DictReader(stream))
            self.assertEqual(len(combined), 400)
            self.assertEqual(sum(1 for r in combined if r["pipeline"] == "pipeline"), 200)
            self.assertEqual(sum(1 for r in combined if r["pipeline"] == "baseline"), 200)
            p_ids = [r["pair_id"] for r in combined if r["pipeline"] == "pipeline"]
            b_ids = [r["pair_id"] for r in combined if r["pipeline"] == "baseline"]
            self.assertEqual(len(set(p_ids)), 200)
            self.assertEqual(len(set(b_ids)), 200)

    def test_voice_selection_handoff_to_build_probe_items_and_anchor_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sents = root / "pooled_sentences.csv"
            spks = root / "pooled_speakers.csv"
            with sents.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, ["team_id", "sentence_id", "text"])
                w.writeheader()
                # Deliberately include team 9984 (must be excluded) and colliding sentence_ids across 1111/2222
                for i in range(1, 21):
                    w.writerow({"team_id": "1111", "sentence_id": f"s_{i:02d}", "text": f"मैथिली वाक्य एक {i}।"})
                    w.writerow({"team_id": "2222", "sentence_id": f"s_{i:02d}", "text": f"मैथिली वाक्य दू {i}।"})
                    w.writerow({"team_id": "9984", "sentence_id": f"s_{i:02d}", "text": f"अपन वाक्य {i}।"})
            with spks.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, ["team_id", "speaker_id", "language", "enrollment_path", "part1_language"])
                w.writeheader()
                w.writerow({"team_id": "1111", "speaker_id": "spk_hi", "language": "hi",
                            "enrollment_path": "1111/spk_hi.wav", "part1_language": "Maithili"})
                w.writerow({"team_id": "3333", "speaker_id": "spk_ta", "language": "ta",
                            "enrollment_path": "3333/spk_ta.wav", "part1_language": "Bhojpuri"})
                w.writerow({"team_id": "9984", "speaker_id": "spk_en", "language": "en",
                            "enrollment_path": "9984/spk_en.wav", "part1_language": "Maithili"})

            sel_dir = root / "sel"
            rec = select_p1_cli.run_voice(20261201, sents, spks, sel_dir, exclude_team="9984")
            self.assertEqual(rec["n_sentences"], 30)
            self.assertEqual(rec["selected_speaker_id"], "3333/spk_ta")
            self.assertFalse(rec["speaker_fallback_used"])
            self.assertTrue(all(not pid.startswith("9984/") for pid in rec["selected_sentence_ids"]))

            # Handoff to build_probe_items -> omnivoice_anchor_probe.load_items
            spk_meta = json.loads((sel_dir / "selected_speaker.json").read_text(encoding="utf-8"))
            refs_path = root / "refs.json"
            refs_path.write_text(json.dumps({
                spk_meta["speaker_id"]: {
                    "language": spk_meta["language"],
                    "enrollment_path": spk_meta["enrollment_path"],
                    "ref_text": "வணக்கம்",
                }
            }), encoding="utf-8")

            dt_dir = root / "dt"
            build_items_cli.main([
                "--refs", str(refs_path),
                "--sentences", str(sel_dir / "selected_30_sentences.csv"),
                "--lang", "mai",
                "--seed", "20261123",
                "--out", str(dt_dir),
            ])
            loaded = probe_cli.load_items(dt_dir, ["mai"], 30)
            self.assertEqual(len(loaded), 30)
            first = loaded[0]
            self.assertEqual(int(first["seed"]), hash_int(f"20261123|{first['item_id']}") % (2 ** 31))

    def test_empty_pools_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sents, spks = root / "s.csv", root / "k.csv"
            sents.write_text("team_id,sentence_id,text\n9984,s1,text\n", encoding="utf-8")
            spks.write_text("team_id,speaker_id,language,enrollment_path,part1_language\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                select_p1_cli.run_voice(1, sents, spks, root / "out", exclude_team="9984")


class Part1FreezeDocumentTests(unittest.TestCase):
    FORBIDDEN_ANON = re.compile(r"iit|iitm150|bhilai|madras|bombay|kanpur|kharagpur|roorkee|guwahati", re.I)

    def test_anonymity_across_all_part1_submission_and_freeze_files(self):
        paths = [
            ROOT / "submission/endterm/freeze_part1.txt",
            ROOT / "submission/endterm/freeze.txt",
            ROOT / "submission/endterm/freeze_template.txt",
            ROOT / "submission/endterm/README.md",
            ROOT / "environments/voice/requirements-omnivoice.lock",
            ROOT / "environments/data/requirements-p1-asr.txt",
            ROOT / "environments/data/requirements-p1-vad.txt",
            ROOT / "configs/part1_data/part1_voice_raw.json",
            ROOT / "configs/part1_data/reproduce_part1.json",
            ROOT / "configs/part1_data/quality_gate_policy.v1.json",
            ROOT / "configs/omnivoice/cfg_lora_gpu0.json",
            ROOT / "configs/omnivoice/cfg_full_gpu1.json",
            ROOT / "configs/omnivoice/data_config_37h.json",
            ROOT / "configs/omnivoice/cfg_lora_baseline.json",
            ROOT / "configs/omnivoice/data_config_baseline.json",
            ROOT / "scripts/run_part1.sh",
            ROOT / "scripts/evaluation/select_part1_eval.py",
            ROOT / "scripts/evaluation/build_probe_items_p1.py",
            ROOT / "scripts/inference/omnivoice_anchor_probe_p1.py",
            ROOT / "scripts/data/prepare_omnivoice_37h_jsonl.py",
            ROOT / "scripts/training/run_all.sh",
            ROOT / "scripts/training/run_stage0_tokenize_train.sh",
            ROOT / "scripts/training/launch_dual_training.sh",
            ROOT / "scripts/training/export_standalone_models.sh",
        ]
        for p in paths:
            if not p.exists():
                continue
            with self.subTest(path=str(p.relative_to(ROOT))):
                text = p.read_text(encoding="utf-8")
                self.assertIsNone(self.FORBIDDEN_ANON.search(text), f"Anonymity violation in {p}")

    def test_freeze_txt_hashes_splits_and_commit_when_finalized(self):
        freeze = ROOT / "submission/endterm/freeze.txt"
        freeze_p1 = ROOT / "submission/endterm/freeze_part1.txt"
        if not freeze.exists():
            return
        repo_checks = {
            "submission/endterm/part1/pipeline_manifest.csv": "582b22a2299322ef2018ca098bee076ede01213313641097b51fbfae3390cd57",
            "submission/endterm/part1/baseline_pipeline_manifest.csv": "271fdc8a630b9fd8b3a90a30622ab00ff51279d68cdee39ce5224909b6629c36",
            "environments/data/requirements-p1-asr.txt": hashlib.sha256((ROOT / "environments/data/requirements-p1-asr.txt").read_bytes()).hexdigest(),
            "environments/data/requirements-p1-vad.txt": hashlib.sha256((ROOT / "environments/data/requirements-p1-vad.txt").read_bytes()).hexdigest(),
            "environments/voice/requirements-omnivoice.lock": hashlib.sha256((ROOT / "environments/voice/requirements-omnivoice.lock").read_bytes()).hexdigest(),
            "src/rime/common/protocol.py": hashlib.sha256((ROOT / "src/rime/common/protocol.py").read_bytes()).hexdigest(),
            "configs/part1_data/quality_gate_policy.v1.json": hashlib.sha256((ROOT / "configs/part1_data/quality_gate_policy.v1.json").read_bytes()).hexdigest(),
            "configs/part1_data/denoising.json": hashlib.sha256((ROOT / "configs/part1_data/denoising.json").read_bytes()).hexdigest(),
            "configs/part1_data/reproduce_part1.json": hashlib.sha256((ROOT / "configs/part1_data/reproduce_part1.json").read_bytes()).hexdigest(),
            "configs/part1_data/part1_voice_raw.json": hashlib.sha256((ROOT / "configs/part1_data/part1_voice_raw.json").read_bytes()).hexdigest(),
            "configs/omnivoice/cfg_lora_gpu0.json": hashlib.sha256((ROOT / "configs/omnivoice/cfg_lora_gpu0.json").read_bytes()).hexdigest(),
            "configs/omnivoice/data_config_37h.json": hashlib.sha256((ROOT / "configs/omnivoice/data_config_37h.json").read_bytes()).hexdigest(),
            "configs/omnivoice/cfg_lora_baseline.json": hashlib.sha256((ROOT / "configs/omnivoice/cfg_lora_baseline.json").read_bytes()).hexdigest(),
            "configs/omnivoice/data_config_baseline.json": hashlib.sha256((ROOT / "configs/omnivoice/data_config_baseline.json").read_bytes()).hexdigest(),
            "scripts/run_part1.sh": hashlib.sha256((ROOT / "scripts/run_part1.sh").read_bytes()).hexdigest(),
            "scripts/data/prepare_omnivoice_37h_jsonl.py": hashlib.sha256((ROOT / "scripts/data/prepare_omnivoice_37h_jsonl.py").read_bytes()).hexdigest(),
            "scripts/training/export_standalone_models.sh": hashlib.sha256((ROOT / "scripts/training/export_standalone_models.sh").read_bytes()).hexdigest(),
            "scripts/inference/omnivoice_anchor_probe_p1.py": hashlib.sha256((ROOT / "scripts/inference/omnivoice_anchor_probe_p1.py").read_bytes()).hexdigest(),
            "scripts/evaluation/build_probe_items_p1.py": hashlib.sha256((ROOT / "scripts/evaluation/build_probe_items_p1.py").read_bytes()).hexdigest(),
            "scripts/evaluation/select_part1_eval.py": hashlib.sha256((ROOT / "scripts/evaluation/select_part1_eval.py").read_bytes()).hexdigest(),
            "configs/part2_voice/native_tempo_mai.json": hashlib.sha256((ROOT / "configs/part2_voice/native_tempo_mai.json").read_bytes()).hexdigest(),
        }
        code_commits = []
        for doc in (freeze, freeze_p1):
            raw = doc.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {doc.name}")
            text = raw.decode("utf-8")
            # Verified split counts must be present, never the stale 22,055 / 500 error
            self.assertIn("22,355 train / 200 validation", text)
            self.assertIn("9,936 train / 95 validation", text)
            self.assertNotIn("22,055", text)
            self.assertNotIn("/home/", text)
            self.assertNotIn("/Users/", text)
            self.assertIn("{OFFICIAL_SEED}", text)
            self.assertIn("lora_modules_to_save", text)
            self.assertIn("omnivoice.cli.merge_lora", text)
            self.assertIn("[P1-PRECISION-BASELINE]", text)
            self.assertIn("[P1-PIPELINE]", text)
            self.assertIn("[P1-VOICE-SYSTEM]", text)
            self.assertIn("[P1-VOICE-GAIN-BASELINE]", text)

            for rel, actual_sha in repo_checks.items():
                self.assertIn(rel, text, f"Missing {rel} in {doc.name}")
                self.assertIn(actual_sha, text, f"Hash mismatch or missing for {rel} in {doc.name}")

            m = re.search(r"(?:code_commit:|Frozen Part 1 code/config/manifest commit:)\s*([0-9a-f]{40})", text)
            self.assertIsNotNone(m, f"Missing 40-char frozen code commit in {doc.name}")
            code_sha = m.group(1)
            code_commits.append(code_sha)
            subprocess.run(["git", "cat-file", "-e", f"{code_sha}^{{commit}}"], cwd=ROOT, check=True)
            diff = subprocess.run(["git", "diff", "--name-only", f"{code_sha}..HEAD"],
                                  cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
            allowed_doc_only = {
                "submission/endterm/freeze.txt",
                "submission/endterm/freeze_part1.txt",
                "submission/endterm/README.md",
            }
            self.assertTrue(set(diff) <= allowed_doc_only, f"Non-doc files changed after frozen commit {code_sha}: {diff}")
        self.assertEqual(code_commits[0], code_commits[1])

        # Verify freeze.txt follows all freeze_template.txt sections cleanly without unreplaced Part 1/global placeholders
        f_text = freeze.read_text(encoding="utf-8")
        for header in (
            "1. CODE",
            "2. PART 1 MANIFESTS",
            "3. SEEDS AND SELECTION",
            "4. SYSTEMS AND BASELINES",
            "5. FIXED SCORING TOOLS",
        ):
            self.assertIn(header, f_text)
        p1_only = f_text.split("[P2-SYSTEM]", 1)[0]
        allowed_angles = {
            "<PENDING_PART_2>", "<PENDING_PART_3>", "<PENDING_PART_4>", "<PENDING_PART_2_3_4_SELECTION>",
            "<environments/part2_voice/requirements.lock>", "<environments/part3_reader/requirements.lock>",
            "<environments/part4_evaluator/requirements.lock>",
            "<tag>", "<out_dir>", "<selection_dir>", "<pooled_mai_sentences.csv>", "<pooled_speakers.csv>",
            "<speaker_enrollment_lang>", "<enrollment_ref_text.json>", "<items_dir>", "<enrollment_dir>",
            "<omni_base_dir>", "<step4000_ckpt_dir>", "<merged_our_dir>", "<merged_base_dir>",
            "<speaker_id>", "<sentence_id>",
        }
        found_angles = set(re.findall(r"<[^>\n]+>", p1_only))
        unexpected = found_angles - allowed_angles
        self.assertEqual(unexpected, set(), f"Unexpected template placeholders before [P2-SYSTEM]: {unexpected}")


class Part1VoiceGainBaselineConfigTests(unittest.TestCase):
    """The P1-VOICE-GAIN-BASELINE training configs are the trained run's configs with only
    absolute server paths made relative, and they match the system recipe."""
    BASE = ROOT / "configs/omnivoice/cfg_lora_baseline.json"
    BASE_DATA = ROOT / "configs/omnivoice/data_config_baseline.json"
    SYSTEM = ROOT / "configs/omnivoice/cfg_lora_gpu0.json"
    # Keys that may differ: paths, run bookkeeping, and defaults the trainer dumps into initial_config.json.
    ALLOWED_DIFF = {"llm_name_or_path", "init_from_checkpoint", "output_dir", "data_config",
                    "keep_last_n_checkpoints", "lr_scheduler_type", "use_deepspeed", "deepspeed_config"}

    def test_files_are_relative_and_anonymous(self):
        for path in (self.BASE, self.BASE_DATA):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, path.name)
            self.assertNotIn(b"/home/", raw, path.name)
            self.assertIsNone(Part1FreezeDocumentTests.FORBIDDEN_ANON.search(raw.decode("utf-8")), path.name)

    def test_recipe_matches_system_except_paths_and_bookkeeping(self):
        base = json.loads(self.BASE.read_text(encoding="utf-8"))
        system = json.loads(self.SYSTEM.read_text(encoding="utf-8"))
        differing = {k for k in set(base) | set(system) if base.get(k, "<absent>") != system.get(k, "<absent>")}
        self.assertLessEqual(differing, self.ALLOWED_DIFF, differing - self.ALLOWED_DIFF)
        self.assertEqual(base["lr_scheduler_type"], "cosine")
        self.assertFalse(base["use_deepspeed"])
        self.assertEqual(base["seed"], 42)
        self.assertTrue(base["use_lora"])
        self.assertEqual(base["lora_modules_to_save"], ["audio_embeddings", "audio_heads"])
        self.assertEqual(base["data_config"], "data_config_baseline.json")
        self.assertEqual(base["llm_name_or_path"], "models/Qwen3-0.6B")
        self.assertEqual(base["init_from_checkpoint"], "models/OmniVoice")

    def test_data_config_points_at_baseline_tokens_only(self):
        data = json.loads(self.BASE_DATA.read_text(encoding="utf-8"))
        self.assertEqual(data["train"][0]["manifest_path"], ["tokens/baseline/train/data.lst"])
        self.assertEqual(data["dev"][0]["manifest_path"], ["tokens/baseline/dev/data.lst"])

    def test_freeze_records_trained_originals_and_repo_copies(self):
        for name in ("freeze.txt", "freeze_part1.txt"):
            text = (ROOT / "submission/endterm" / name).read_text(encoding="utf-8")
            with self.subTest(doc=name):
                # Byte hashes of the configs the baseline run actually loaded (kept on the training host).
                self.assertIn("ac6ee03017d70773010b8dfe44ae13c084c9336b2debbf74371aa55cf70a3a8a", text)
                self.assertIn("453d0dee64613a49c85b78c40260c6fa7979739c3eef333c36d6ba5d32572a2d", text)
                self.assertIn("--train_config configs/omnivoice/cfg_lora_baseline.json", text)
                self.assertIn("--data_config configs/omnivoice/data_config_baseline.json", text)


if __name__ == "__main__":
    unittest.main()
