"""Tests for the ported Part 3 labeller pipeline (src/rime/part3_reader/labeller).

Covers: package imports without the GPU stack, the generator's tag parsing and validation, the parallel shard plan,
shard merge (ids, duplicates, contributed held-out guard, manifest) and resume, the offline data-build handoff
(steps 2 -> 2b -> 4 -> 5 -> 7) on fixture replies, the seed data, and the shell entry points. The MuRIL/CRF model
round trip runs only when torch, torchcrf and transformers are installed; it is skipped otherwise.
"""
from __future__ import annotations

import csv
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rime.part3_reader.labeller import LABELS, work_dir  # noqa: E402
from rime.part3_reader.labeller import parallel_generate as pg  # noqa: E402
from rime.part3_reader.labeller import generate_messy_diverse_v4_fast as gen  # noqa: E402

PKG_DIR = REPO / "src/rime/part3_reader/labeller"
FIX = REPO / "tests/fixtures/part3_labeller"
CONTRIBUTED = [REPO / f"contributed/part_3/inputs/replies_{l}.csv" for l in ("hi", "ta")]
P = ",.;:!?\"'()"
HAS_GPU_STACK = all(importlib.util.find_spec(m) for m in ("torch", "torchcrf", "transformers"))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def contributed_texts():
    out = []
    for p in CONTRIBUTED:
        with open(p, encoding="utf-8", newline="") as f:
            out += [r["text"] for r in csv.DictReader(f)]
    return out


def run_module(name, args, cwd, check=True):
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONDONTWRITEBYTECODE="1", RIME_P3_WORK=str(cwd),
               PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-B", "-m", f"rime.part3_reader.labeller.{name}", *args], cwd=cwd, env=env,
                       capture_output=True, text=True, encoding="utf-8")
    if check and r.returncode != 0:
        raise AssertionError(f"{name} failed ({r.returncode}):\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r


class PackageTest(unittest.TestCase):
    def test_pure_modules_import_without_gpu_stack(self):
        for name in ("gold_rules", "utils", "generate_mappings_v5", "generate_messy_diverse_v4_fast",
                     "parallel_generate", "generate_ambig_data", "clean_ambig_data", "gen_esense"):
            with self.subTest(module=name):
                importlib.import_module(f"rime.part3_reader.labeller.{name}")

    def test_work_dir_follows_env_then_cwd(self):
        with tempfile.TemporaryDirectory() as d:
            old = os.environ.get("RIME_P3_WORK")
            try:
                os.environ["RIME_P3_WORK"] = d
                self.assertEqual(work_dir(), os.path.abspath(d))
                os.environ.pop("RIME_P3_WORK")
                self.assertEqual(work_dir(), os.path.abspath(os.getcwd()))
            finally:
                if old is not None:
                    os.environ["RIME_P3_WORK"] = old

    def test_no_module_resolves_paths_next_to_the_code(self):
        # Data must never be written into src/: every default path goes through work_dir().
        for f in PKG_DIR.glob("*.py"):
            text = f.read_text(encoding="utf-8")
            with self.subTest(file=f.name):
                self.assertNotIn("os.path.dirname(os.path.abspath(__file__))", text)
                self.assertNotIn("Path(__file__).parent /", text)

    def test_ollama_url_is_overridable(self):
        for name in ("generate_messy_diverse_v4_fast", "generate_ambig_data", "gen_esense"):
            text = (PKG_DIR / f"{name}.py").read_text(encoding="utf-8")
            with self.subTest(module=name):
                self.assertIn('os.environ.get("OLLAMA_URL", "http://localhost:11434")', text)

    def test_labels_and_config_agree(self):
        cfg = json.loads((REPO / "configs/part3_reader/labeller_v4.json").read_text(encoding="utf-8"))
        self.assertEqual(tuple(cfg["labels"]), LABELS)
        self.assertEqual(len(LABELS), 11)
        self.assertEqual(cfg["data"]["sectors"], list(gen.SECTORS))


class GeneratorParsingTest(unittest.TestCase):
    def test_untag_parses_word_tags_and_keeps_punctuation(self):
        text, tags = gen.untag("aapka|H refund|E hai|H,")
        self.assertEqual(text, "aapka refund hai,")
        self.assertEqual(tags, ["H", "E", "H"])

    def test_untag_rejects_untagged_words(self):
        self.assertIsNone(gen.untag("aapka|H refund hai|H"))

    def test_valid_requires_facts_and_script(self):
        f = {"id": "REF218196"}
        hi = "Naveen ji, aapka account login 4:15 AM par lock ho gaya hai, REF218196 id ke saath update check karo."
        self.assertEqual(gen.valid(hi, "hi", f, ["id"]), (True, ""))
        self.assertFalse(gen.valid(hi.replace("REF218196", "REF000000"), "hi", f, ["id"])[0])
        self.assertFalse(gen.valid(hi + " आपका", "hi", f, ["id"])[0])
        self.assertFalse(gen.valid(hi, "ta", f, ["id"])[0])   # Tamil reply must contain Tamil script


class ShardPlanTest(unittest.TestCase):
    def plan(self, records=1001, parts=2, urls=("http://a", "http://b")):
        return pg.plan_shards(("hi", "ta"), records, parts, 42, list(urls), Path("shards"))

    def test_every_record_is_planned_exactly_once(self):
        shards = self.plan()
        for lang in ("hi", "ta"):
            self.assertEqual(sum(s["records"] for s in shards if s["lang"] == lang), 1001)
        self.assertEqual(len({s["out"] for s in shards}), len(shards))
        self.assertEqual(len({s["seed"] for s in shards}), len(shards))
        self.assertEqual(len(shards), 2 * len(gen.SECTORS) * 2)

    def test_shards_alternate_over_servers(self):
        shards = self.plan()
        urls = [s["url"] for s in shards]
        self.assertEqual(urls.count("http://a"), urls.count("http://b"))
        self.assertTrue(all(a != b for a, b in zip(urls, urls[1:])))

    def test_tiny_request_skips_empty_shards(self):
        shards = self.plan(records=3)
        self.assertEqual(sum(s["records"] for s in shards if s["lang"] == "hi"), 3)
        self.assertTrue(all(s["records"] > 0 for s in shards))

    def test_bad_arguments_fail(self):
        with self.assertRaises(ValueError):
            pg.plan_shards(("hi",), 0, 1, 42, ["http://a"], Path("s"))
        with self.assertRaises(ValueError):
            pg.plan_shards(("hi",), 10, 1, 42, [], Path("s"))

    def test_shard_command_runs_the_unchanged_generator(self):
        s = self.plan()[0]
        cmd = pg.shard_command(s, "qwen3:14b", python="py")
        self.assertEqual(cmd[:4], ["py", "-B", "-m", pg.GENERATOR])
        self.assertIn("--out-hi", cmd)
        self.assertEqual(cmd[cmd.index("--sector") + 1], s["sector"])


class MergeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def row(self, gid, sector, text):
        return {"id": gid, "lang": "hi", "sector": sector, "text": text, "qwen_tags": ["H"] * len(text.split())}

    def test_merge_renumbers_drops_duplicates_and_contributed_replies(self):
        leaked = contributed_texts()[0]
        shards = pg.plan_shards(("hi",), 8, 2, 42, ["http://a"], self.tmp / "shards")
        s0, s1 = shards[0], shards[1]          # same sector, two parts: both start their ids at 000000
        write_jsonl(s0["out"], [self.row("hi_banking_000000", s0["sector"], "Aapka refund kal tak aayega."),
                                self.row("hi_banking_000001", s0["sector"], leaked)])
        write_jsonl(s1["out"], [self.row("hi_banking_000000", s1["sector"], "aapka REFUND kal tak aayega!"),
                                self.row("hi_banking_000001", s1["sector"], "Aapka OTP share mat karo.")])
        blocked = pg.load_contributed_hashes([str(p) for p in CONTRIBUTED])
        out = self.tmp / "messy_hi_v5.jsonl"
        stats = pg.merge(shards, out, blocked)
        rows = read_jsonl(out)
        self.assertEqual([r["text"] for r in rows], ["Aapka refund kal tak aayega.", "Aapka OTP share mat karo."])
        self.assertEqual([r["id"] for r in rows], ["hi_banking_000000", "hi_banking_000001"])
        self.assertEqual([r["gen_shard"] for r in rows], [s0["name"], s1["name"]])
        self.assertEqual(stats["cross_shard_duplicates_dropped"], 1)
        self.assertEqual(stats["contributed_matches_dropped"], 1)
        self.assertEqual(stats["sha256"], pg.sha256(out))
        self.assertEqual(stats, pg.merge(shards, out, blocked))   # deterministic

    def test_all_contributed_replies_are_blocked(self):
        blocked = pg.load_contributed_hashes([str(p) for p in CONTRIBUTED])
        texts = contributed_texts()
        self.assertGreaterEqual(len(texts), 100)
        self.assertTrue(all(pg.text_hash(t) in blocked for t in texts))

    def test_complete_shards_are_not_rerun(self):
        shards = pg.plan_shards(("hi",), 4, 1, 42, ["http://unused"], self.tmp / "shards")
        for s in shards:
            write_jsonl(s["out"], [self.row(f"x{i}", s["sector"], f"line {i} {s['name']}") for i in range(s["records"])])
        self.assertEqual(pg.run_shards(shards, "qwen3:14b", 4, self.tmp / "logs"), [])
        self.assertFalse((self.tmp / "logs" / f"{shards[0]['name']}.log").exists())

    def test_failing_shard_is_reported(self):
        shards = pg.plan_shards(("hi",), 1, 1, 42, ["http://127.0.0.1:9"], self.tmp / "shards")
        old = pg.shard_command
        pg.shard_command = lambda s, m, python=sys.executable: [python, "-c", "import sys; sys.exit(3)"]
        try:
            self.assertEqual(pg.run_shards(shards, "qwen3:14b", 1, self.tmp / "logs"), [shards[0]["name"]])
        finally:
            pg.shard_command = old

    def test_merge_only_cli_writes_manifest(self):
        wd = self.tmp / "run"
        shards = pg.plan_shards(("hi", "ta"), 2, 1, 42, ["http://127.0.0.1:9"], wd / "data" / "shards")
        for s in shards:
            write_jsonl(s["out"], [{"id": "x", "lang": s["lang"], "sector": s["sector"], "text": f"reply {s['name']}"}])
        run_module("parallel_generate", ["--records", "2", "--merge-only", "--ollama-urls", "http://127.0.0.1:9"], wd)
        man = json.loads((wd / "data" / "messy_v5_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(man["outputs"]["hi"]["rows"], 2)
        self.assertEqual(man["outputs"]["ta"]["rows"], 2)
        self.assertEqual(man["model"], "qwen3:14b")
        self.assertIsNone(man["ollama_digest"])            # server unreachable: recorded as unknown, not invented
        self.assertGreater(man["contributed_hashes_blocked"], 0)


class OfflineHandoffTest(unittest.TestCase):
    """Steps 2 -> 2b -> 4 -> 5 -> 7 on fixture replies: every token keeps one of the 11 labels and ids survive."""

    @classmethod
    def setUpClass(cls):
        cls.wd = Path(tempfile.mkdtemp())
        (cls.wd / "data").mkdir()
        (cls.wd / "lookup_tables").mkdir()
        shutil.copy(FIX / "messy_hi_v5.jsonl", cls.wd / "data")
        shutil.copy(FIX / "messy_ta_v5.jsonl", cls.wd / "data")
        (cls.wd / "lookup_tables" / "english_words.txt").write_text(
            "\n".join(["account", "update", "check", "login", "lock", "wrong", "attempts", "refund", "months",
                       "fixed", "deposit", "close", "balance", "card", "block", "status", "process", "me", "to"]) + "\n",
            encoding="utf-8")
        shutil.copy(PKG_DIR / "seed_data" / "ambig_clean.jsonl", cls.wd / "ambig_final.jsonl")
        run_module("generate_mappings_v5", ["--n", "100"], cls.wd)
        for lang in ("hi", "ta"):
            r = run_module("review_labels", [f"mappings_v5_{lang}.jsonl", "--fix", f"fixed_{lang}.jsonl"], cls.wd)
            cls.review = r.stdout
            os.replace(cls.wd / f"fixed_{lang}.jsonl", cls.wd / f"mappings_v5_{lang}.jsonl")
        run_module("build_labeller_data_1_relabel", [], cls.wd)
        run_module("build_labeller_data_2_short", ["train_fixed.jsonl", "mappings_v6_hi.jsonl"], cls.wd)
        run_module("build_aug_formats", ["mappings_v6_hi.jsonl", "mappings_v7_fmt.jsonl"], cls.wd)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.wd)

    def assert_fully_labelled(self, rows):
        for r in rows:
            for tok in r["text"].split():
                lab = r["mapping"].get(tok, r["mapping"].get(tok.strip(P)))
                self.assertIn(lab, LABELS, f"{r['id']}: {tok!r} -> {lab!r}")

    def by_text(self, name, prefix):
        return next(r for r in read_jsonl(self.wd / name) if r["text"].startswith(prefix))

    def test_first_labels_cover_every_input_reply(self):
        # The HP4 trial fixture repeats ids (two appended serial runs), so rows are matched as (id, text) pairs.
        for lang in ("hi", "ta"):
            src = sorted((r["id"], r["text"]) for r in read_jsonl(self.wd / "data" / f"messy_{lang}_v5.jsonl"))
            out = read_jsonl(self.wd / f"mappings_v5_{lang}.jsonl")
            self.assertEqual(sorted((r["id"], r["text"]) for r in out), src)
            self.assert_fully_labelled(out)

    def test_entities_get_entity_labels(self):
        m = self.by_text("mappings_v5_hi.jsonl", "Naveen ji")["mapping"]
        self.assertEqual(m["REF218196"], "ID")
        self.assertEqual(m["4:15"], "Time")
        self.assertEqual(m["AM"], "Abbrev")
        self.assertEqual(m["Naveen"], "Name")
        ta = self.by_text("mappings_v5_ta.jsonl", "Kavitha")["mapping"]
        self.assertEqual(ta["உங்கள்"], "T")
        self.assertEqual(ta["₹2,750"], "Amount")
        self.assertEqual(ta["REF551203"], "ID")

    def test_relabel_crops_and_formats_keep_full_labels(self):
        fixed = read_jsonl(self.wd / "train_fixed.jsonl")
        v6 = read_jsonl(self.wd / "mappings_v6_hi.jsonl")
        v7 = read_jsonl(self.wd / "mappings_v7_fmt.jsonl")
        self.assertGreaterEqual(len(fixed), 15 + 128 - 5)    # fixture replies + seed rows, minus junk/dup rows
        self.assertGreater(len(v6), len(fixed))              # crops are added, originals kept
        self.assertGreaterEqual(len(v7), len(v6))
        self.assertTrue({r["id"] for r in fixed} <= {r["id"] for r in v6})
        for rows in (fixed, v6, v7):
            self.assert_fully_labelled(rows)
        self.assertTrue(all(r["lang"] == "hi" for r in v7))

    def test_context_rules_make_account_me_hindi(self):
        first = self.by_text("mappings_v5_hi.jsonl", "Ramesh ji")["mapping"]
        fixed = self.by_text("train_fixed.jsonl", "Ramesh ji")["mapping"]
        self.assertEqual(first["me"], "E")      # first labels: 'me' is in the English list
        self.assertEqual(fixed["me"], "H")      # step 4 context rule: 'account me balance' = में


class SeedDataTest(unittest.TestCase):
    def test_seed_rows_are_labelled_and_not_contributed(self):
        rows = read_jsonl(PKG_DIR / "seed_data" / "ambig_clean.jsonl")
        self.assertEqual(len(rows), 128)
        self.assertEqual(len({r["id"] for r in rows}), 128)
        blocked = pg.load_contributed_hashes([str(p) for p in CONTRIBUTED])
        for r in rows:
            self.assertNotIn(pg.text_hash(r["text"]), blocked)
            self.assertTrue(set(r["mapping"].values()) <= set(LABELS), r["id"])

    def test_fixture_replies_are_not_contributed(self):
        blocked = pg.load_contributed_hashes([str(p) for p in CONTRIBUTED])
        for name in ("messy_hi_v5.jsonl", "messy_ta_v5.jsonl"):
            for r in read_jsonl(FIX / name):
                self.assertNotIn(pg.text_hash(r["text"]), blocked)


class ShellScriptTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("bash"), "bash not available")
    def test_shell_scripts_parse(self):
        for p in (PKG_DIR / "make_labeller_v4.sh", REPO / "scripts/training/part3_labeller_cluster.sh"):
            with self.subTest(script=p.name):
                r = subprocess.run(["bash", "-n", p.relative_to(REPO).as_posix()], cwd=REPO, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_pipeline_uses_package_modules_and_repo_seed(self):
        text = (PKG_DIR / "make_labeller_v4.sh").read_text(encoding="utf-8")
        self.assertIn("-m rime.part3_reader.labeller", text)
        self.assertIn("$HERE/seed_data/ambig_clean.jsonl", text)
        self.assertNotIn("hp4_bundle", text)


class GoldEntryPointTest(unittest.TestCase):
    SCRIPT = REPO / "scripts/data/gold_labels_finetuned_v4.py"

    def load(self):
        spec = importlib.util.spec_from_file_location("gold_entry", self.SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_work_flag_is_removed_and_the_rest_passed_through(self):
        mod = self.load()
        default = Path("default_run")
        self.assertEqual(mod.split_work(["--n", "5"], default), (default, ["--n", "5"]))
        self.assertEqual(mod.split_work(["--work", "w", "--n", "5"], default), (Path("w"), ["--n", "5"]))
        self.assertEqual(mod.split_work(["--text", "x", "--work=w2"], default), (Path("w2"), ["--text", "x"]))
        with self.assertRaises(SystemExit):
            mod.split_work(["--work"], default)

    def test_runs_the_packaged_gold_module(self):
        mod = self.load()
        self.assertEqual(mod.MODULE, "rime.part3_reader.labeller.create_gold_labels_finetuned_v4")
        self.assertTrue((PKG_DIR / "create_gold_labels_finetuned_v4.py").exists())

    def test_missing_run_folder_fails_before_loading_models(self):
        r = subprocess.run([sys.executable, "-B", str(self.SCRIPT), "--work", str(REPO / "runs/__no_such_run__")],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("run folder not found", r.stderr)


class RunRecordTest(unittest.TestCase):
    RECORD = REPO / "configs/part3_reader/labeller_v4_run_200.json"
    LOCAL = REPO / "runs/part3_reader/labeller_v4_cluster_200_full"

    def test_record_is_consistent(self):
        rec = json.loads(self.RECORD.read_text(encoding="utf-8"))
        c = rec["counts"]
        self.assertEqual(c["messy_hi"] + c["messy_ta"], 400)
        self.assertEqual(sum(c["esense_kept_per_word"].values()), c["esense_rows_kept"])
        self.assertEqual(c["contributed_matches_dropped"], 0)
        self.assertIn("not part of the frozen system", rec["status"])
        for name, digest in rec["sha256"].items():
            self.assertRegex(digest, r"^[0-9a-f]{64}$", name)

    def test_local_copies_match_recorded_hashes(self):
        rec = json.loads(self.RECORD.read_text(encoding="utf-8"))
        checked = 0
        for name, digest in rec["sha256"].items():
            p = self.LOCAL / name
            if p.exists():
                self.assertEqual(pg.sha256(p), digest, name)
                checked += 1
        if not checked:
            self.skipTest("run outputs not on this machine (runs/ is git-ignored)")


@unittest.skipUnless(HAS_GPU_STACK, "torch / torchcrf / transformers not installed")
class LabellerModelTest(unittest.TestCase):
    def test_module_imports(self):
        mod = importlib.import_module("rime.part3_reader.labeller.labeller_model")
        self.assertTrue(hasattr(mod, "load_labeller"))


if __name__ == "__main__":
    unittest.main()
