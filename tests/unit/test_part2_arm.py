"""Part 2 LoRA arms: data split, token-shard filtering, effective configs, checkpoint pick, runbook order."""
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("part2_arm", ROOT / "scripts/training/part2_arm.py")
ARM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ARM)
CFG = {k: json.loads((ROOT / f"configs/part2_voice/arm_{k}.json").read_text(encoding="utf-8")) for k in "AB"}
BASE = json.loads((ROOT / "configs/part2_voice/omnivoice_lora_train_v100.json").read_text(encoding="utf-8"))


def gated(n_spk=6, per=5):
    return [dict(source_id=f"s{s}_{i}", speaker_id=f"spk{s}", text=f"Clip {i} of speaker {s}.")
            for s in range(n_spk) for i in range(per)]


def token_set(d: Path, shards: dict[str, list[str]]) -> Path:
    """Fake OmniVoice token set: per shard a tar of <id>.npy members + a jsonl, and data.lst."""
    lines = []
    for name, ids in shards.items():
        tar, jl = d / f"{name}.tar", d / f"{name}.jsonl"
        with tarfile.open(tar, "w") as t:
            for i in ids:
                data = f"tokens-{i}".encode()
                info = tarfile.TarInfo(f"{i}.npy")
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
        jl.write_text("".join(json.dumps({"id": i, "text": "t"}) + "\n" for i in ids), encoding="utf-8")
        lines.append(f"{tar} {jl} {len(ids)} {10.0 * len(ids):.3f}")
    (d / "data.lst").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d / "data.lst"


class EnglishSplitTest(unittest.TestCase):
    def test_dev_is_whole_speakers_and_deterministic(self):
        train, dev = ARM.english_split(gated(), Path("/pool"), dev_clips=8, seed=7)
        spk = lambda rows: {r["id"].split("_")[0] for r in rows}  # noqa: E731
        self.assertFalse(spk(train) & spk(dev))
        self.assertEqual(len(dev), 10)                     # two whole speakers of 5 (>= 8 requested)
        self.assertEqual(len(train) + len(dev), 30)
        self.assertEqual(dev[0]["audio_path"].replace("\\", "/"), f"/pool/segments/{dev[0]['id']}__seg_0.wav")
        self.assertEqual({r["language_id"] for r in train}, {"en"})
        self.assertEqual((train, dev), ARM.english_split(gated(), Path("/pool"), dev_clips=8, seed=7))

    def test_na_speakers_grouped_by_place_and_gender(self):
        rows = [dict(source_id=f"na{i}", speaker_id="NA", state="S", district=f"d{i % 4}", gender="F", text="t")
                for i in range(40)] + gated(n_spk=2, per=5)
        train, dev = ARM.english_split(rows, Path("/p"), dev_clips=8, seed=3)
        place = {r["source_id"]: r["district"] for r in rows if r["speaker_id"] == "NA"}
        dev_d = {place[r["id"]] for r in dev if r["id"] in place}
        self.assertFalse(dev_d & {place[r["id"]] for r in train if r["id"] in place})   # a group never straddles
        self.assertTrue(8 <= len(dev) <= 24)
        with self.assertRaises(ValueError):          # one giant NA group and nothing else: dev cannot be built
            ARM.english_split([dict(r, district="d0") for r in rows[:40]] + gated(n_spk=2, per=1), Path("/p"),
                              dev_clips=8, seed=3)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            ARM.english_split(gated(n_spk=1), Path("/p"), dev_clips=1, seed=1)   # dev would take every speaker
        rows = gated()
        rows[0]["text"] = "  "
        with self.assertRaises(ValueError):
            ARM.english_split(rows, Path("/p"), dev_clips=5, seed=1)


class FilterShardsTest(unittest.TestCase):
    def test_keep_subset_and_counts(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            lst = token_set(d / "src" if (d / "src").mkdir() is None else d, {"a": ["x1", "x2", "x3"], "b": ["y1", "y2"]})
            r = ARM.filter_shards(lst, {"x1", "x3", "y2"}, None, 1, d / "out")
            self.assertEqual((r["kept"], r["shards"]), (3, 2))
            out_lines = (d / "out/data.lst").read_text(encoding="utf-8").split()
            self.assertEqual(out_lines[2], "2")                          # shard a keeps 2 of 3
            self.assertAlmostEqual(float(out_lines[3]), 20.0)            # 30 s scaled by 2/3
            with tarfile.open(out_lines[0]) as t:
                self.assertEqual(sorted(t.getnames()), ["x1.npy", "x3.npy"])
            capped = ARM.filter_shards(lst, None, 2, 1, d / "cap")
            self.assertEqual(capped["kept"], 2)
            with self.assertRaises(FileExistsError):
                ARM.filter_shards(lst, None, None, 1, d / "out")

    def test_paths_from_another_server_are_rebased(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for sub in ("audios", "txts"):
                (d / sub).mkdir()
            token_set(d, {"shard-000000": ["x1", "x2"]})
            (d / "shard-000000.tar").rename(d / "audios/shard-000000.tar")
            (d / "shard-000000.jsonl").rename(d / "txts/shard-000000.jsonl")
            (d / "data.lst").write_text("/home/other/tok/audios/shard-000000.tar /home/other/tok/txts/shard-000000.jsonl"
                                        " 2 20.000\n", encoding="utf-8")
            self.assertEqual(ARM.filter_shards(d / "data.lst", {"x1"}, None, 1, d / "out")["kept"], 1)
            (d / "data.lst").write_text("/nowhere/a.tar /nowhere/a.jsonl 2 20.000\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ARM.filter_shards(d / "data.lst", {"x1"}, None, 1, d / "out2")

    def test_text_fallback_for_ids_missing_from_tokens(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            lst = token_set(d, {"a": ["x1", "x2", "x3"]})
            rows = {"x1": "one", "x2": "same", "x3": "same"}
            (d / "a.jsonl").write_text("".join(json.dumps({"id": i, "text": t}) + "\n" for i, t in rows.items()),
                                       encoding="utf-8")
            keep = {"x1": "one", "other1": "one", "other2": "same"}            # "one" is unique, "same" is not
            r = ARM.filter_shards(lst, keep, None, 1, d / "out", min_found=0.5)
            self.assertEqual((r["matched_by_id"], r["matched_by_text"], r["kept"]), (1, 1, 1))
            with self.assertRaises(ValueError):
                ARM.filter_shards(lst, {"other2": "same", "zz": ""}, None, 1, d / "out2")

    def test_wrong_ids_stop(self):
        with tempfile.TemporaryDirectory() as d:
            lst = token_set(Path(d), {"a": ["x1", "x2"]})
            with self.assertRaises(ValueError):
                ARM.filter_shards(lst, {"zz1", "zz2", "x1"}, None, 1, Path(d) / "out")


class ConfigTest(unittest.TestCase):
    def test_arms_differ_only_where_intended(self):
        a, b = CFG["A"], CFG["B"]
        self.assertNotEqual(a["init_model"], b["init_model"])
        self.assertNotEqual(a["arm_dir"], b["arm_dir"])
        self.assertEqual(a["train_overrides"], b["train_overrides"])
        self.assertEqual(a["data"]["en"], b["data"]["en"])
        self.assertEqual(a["data"]["mai"]["train"]["max_items"], 8000)
        self.assertIsNone(b["data"]["mai"]["train"]["max_items"])

    def test_effective_configs(self):
        paths = {f"{n}_{s}": Path(f"/t/{n}_{s}/data.lst") for n in ("en", "mai") for s in ("train", "dev")}
        train, data = ARM.effective_configs(CFG["A"], BASE, paths)
        self.assertEqual(train["batch_tokens"] * train["gradient_accumulation_steps"],
                         BASE["batch_tokens"] * BASE["gradient_accumulation_steps"])   # same tokens per step
        self.assertTrue(train["use_lora"])
        self.assertTrue(train["init_from_checkpoint"].endswith("2_omnivoice_lora_merged"))
        self.assertEqual([x["language_id"] for x in data["train"]], ["en", "mai"])
        self.assertEqual(len(data["dev"]), 2)
        bad = dict(CFG["A"], train_overrides={"not_a_setting": 1})
        with self.assertRaises(ValueError):
            ARM.effective_configs(bad, BASE, paths)

    def test_pick_best(self):
        rows = [dict(checkpoint=c, dev_loss=v) for c, v in
                [("init", 4.4), ("init", 4.4), ("checkpoint-250", 4.3), ("checkpoint-250", 4.2),
                 ("checkpoint-500", 4.1), ("checkpoint-500", 4.1)]]
        best = ARM.pick_best(rows)
        self.assertEqual((best["checkpoint"], best["init_mean_dev_loss"]), ("checkpoint-500", 4.4))
        with self.assertRaises(ValueError):
            ARM.pick_best([dict(checkpoint="init", dev_loss=1)])


@unittest.skipIf(shutil.which("bash") is None, "bash not available")
class RunbookTest(unittest.TestCase):
    def test_dry_run_order_and_logging(self):
        env = dict(os.environ, DRY_RUN="1", MSYS_NO_PATHCONV="1")
        r = subprocess.run([shutil.which("bash"), str(ROOT / "scripts/reproduce/part2_arm.sh"), "A", "all"], cwd=ROOT,
                           env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(re.findall(r"== stage (\w+)", r.stdout),
                         ["en_jsonl", "en_tokens", "mai_tokens", "configs", "train", "score", "pick", "merge", "eval"])
        for name in ("armA_en_tokens_train", "armA_train", "armA_score", "armA_merge", "armA_eval_hte"):
            self.assertIn("gpu_log.sh " + name, r.stdout)
        bad = subprocess.run([shutil.which("bash"), str(ROOT / "scripts/reproduce/part2_arm.sh"), "Z", "all"],
                             cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()
