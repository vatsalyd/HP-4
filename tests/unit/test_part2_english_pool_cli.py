"""English pool CLI: join + select end to end on fake stage CSVs, VAD trim/clipping helpers, gate GPU plan."""
import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.part1_data import english_pool as ep  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CLI = _load("part2_english_pool", "scripts/data/part2_english_pool.py")
CFG = json.loads((ROOT / "configs/part2_voice/english_pool_v1.json").read_text(encoding="utf-8"))


def write(path, cols, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)


def item(sid, transcript="", state="Assam", p="0.9"):
    return dict(source_id=sid, shard="train-00000-of-00150.parquet", row=0, speaker_id="spk" + sid[-1], gender="F",
                state=state, district="D", duration="5", p_eng=p, human_transcript=transcript,
                source_audio_sha256="x", audio_path=f"audio/{sid}.wav", audio_sha256="y")


def vad(sid, status="complete", sec="4.000"):
    return dict(source_id=sid, segment_id=f"{sid}#seg_0", status=status, failure_reason="", start_ms=100,
                end_ms=4100, speech_seconds=sec, speech_regions=1, clip_frac=0.0, segment_path="s", segment_sha256="z")


class SelectEndToEndTest(unittest.TestCase):
    def test_manifest_tiers_reasons_and_states(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            write(out / "items.csv", CLI.ITEM_COLS, [
                item("c1"), item("c2", "There is a red car on the road.", state="Sikkim"), item("c3"),
                item("c4"), item("c5", "కాట్ {cat} అండ్ {and}")])
            write(out / "vad.csv", CLI.VAD_COLS, [vad("c1"), vad("c2"), vad("c3"), vad("c4", "vad_empty", "0")])
            write(out / "asr.csv", CLI.ASR_COLS, [
                dict(source_id="c1", whisper_text="A boy is standing near the gate.",
                     sravaani_text="a boy is standing near the gate", status="ok"),
                dict(source_id="c2", whisper_text="There is a red car on the road.",
                     sravaani_text="there is a red car on the road", status="ok"),
                dict(source_id="c3", whisper_text="There are some words here now on the screen.", sravaani_text="totally other sentence",
                     status="ok")])
            s = CLI.select(CFG, out)
            manifest = list(csv.DictReader(open(out / "selection/manifest_final.csv", encoding="utf-8")))
        self.assertEqual({r["source_id"]: r["tier"] for r in manifest}, {"c1": "A", "c2": "H+"})
        self.assertEqual(s["tiers"]["C"]["clips"], 1)                       # c3: recognisers disagree
        self.assertEqual(s["reasons"]["vad:vad_empty"], 1)                  # c4
        self.assertEqual(s["reasons"]["vad:missing"], 1)                    # c5 has no VAD row: not dropped silently
        self.assertEqual(s["manifest"]["clips"], 2)
        self.assertEqual(set(s["hours_by_state"]), {"Assam", "Sikkim"})
        self.assertEqual(manifest[0]["segment_id"].endswith("#seg_0"), True)  # gate joins on segment_id
        self.assertEqual(set(CLI.MANIFEST_COLS) >= {"segment_id", "audio_path", "start_ms", "end_ms"}, True)

    def test_empty_pool_stops(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
            CLI.select(CFG, Path(d))


class AsrTwoPassTest(unittest.TestCase):
    """stage_asr with fake recognisers: one model loaded at a time, length-skipped clips, resume per pass."""

    def test_two_passes_resume_and_join(self):
        import types
        from unittest import mock
        loaded, live = [], []

        class FakeSrv:
            def to(self, _):
                return self

            def eval(self):
                return self

            def transcribe(self, paths, batch_size, return_hypotheses):
                return [types.SimpleNamespace(text=f" s:{Path(p).stem} ") for p in paths]

        def fake_pipeline(*a, **k):
            loaded.append("whisper"); live.append("whisper")  # noqa: E702
            return lambda waves, batch_size, generate_kwargs: [{"text": f" w{len(w['raw'])} "} for w in waves]

        def fake_srv(*a, **k):
            self.assertNotIn("whisper", live)                    # whisper was freed before sravaani loads
            loaded.append("sravaani")
            return FakeSrv()

        def empty_cache():
            live.clear()

        mods = {"torch": types.SimpleNamespace(float16="fp16", cuda=types.SimpleNamespace(empty_cache=empty_cache)),
                "soundfile": types.SimpleNamespace(read=lambda p, dtype: ([0.0] * 3, 16000)),
                "transformers": types.SimpleNamespace(pipeline=fake_pipeline,
                                                      AutoModel=types.SimpleNamespace(from_pretrained=fake_srv))}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(sys.modules, mods):
            out = Path(d)
            (out / "segments").mkdir()
            rows = []
            for i, sec in enumerate([3.0, 20.0, 1.0, 5.0]):                  # 20 s and 1 s are never transcribed
                p = out / "segments" / f"c{i}__seg_0.wav"
                p.write_bytes(f"wav{i}".encode())
                rows.append(dict.fromkeys(CLI.VAD_COLS, "") | dict(
                    source_id=f"c{i}", status="complete", speech_seconds=str(sec),
                    segment_path=f"segments/{p.name}", segment_sha256=CLI.sha256_file(p)))
            write(out / "vad.csv", CLI.VAD_COLS, rows)
            write(out / "asr_whisper.csv", ["source_id", "text"], [dict(source_id="c0", text="w-old")])  # resumed
            CLI.stage_asr(None, CFG, out)
            asr = {r["source_id"]: r for r in csv.DictReader(open(out / "asr.csv", encoding="utf-8"))}
            self.assertEqual(sorted(asr), ["c0", "c3"])
            self.assertEqual((asr["c0"]["whisper_text"], asr["c3"]["whisper_text"]), ("w-old", "w3"))
            self.assertEqual(asr["c3"]["sravaani_text"], "s:c3__seg_0")
            self.assertEqual(loaded, ["whisper", "sravaani"])
            CLI.stage_asr(None, CFG, out)                                     # rerun: nothing left, no model load
            self.assertEqual(loaded, ["whisper", "sravaani"])


class VadHelpersTest(unittest.TestCase):
    def test_trim_span(self):
        self.assertEqual(ep.trim_span([(1.0, 2.0), (0.5, 0.8)], 0.1, 100, 1000), (40, 210))
        self.assertEqual(ep.trim_span([(0.0, 9.99)], 0.1, 100, 1000), (0, 1000))   # clamped to the clip
        self.assertIsNone(ep.trim_span([], 0.1, 100, 1000))
        self.assertIsNone(ep.trim_span([(2.0, 2.0)], 0.1, 100, 1000))            # zero-length regions ignored

    @unittest.skipIf(np is None, "numpy not available")
    def test_clipped_run_fraction(self):
        x = np.zeros(100)
        x[10:13] = 1.0          # run of 3 at full scale: counts
        x[50:52] = -1.0         # run of 2: does not
        self.assertAlmostEqual(ep.clipped_run_fraction(x), 0.03)
        self.assertEqual(ep.clipped_run_fraction(np.zeros(0)), 0.0)


class GateGpuPlanTest(unittest.TestCase):
    def test_round_robin(self):
        gate = _load("run_quality_gate_manifest", "scripts/data/run_quality_gate_manifest.py")
        self.assertEqual(gate.gpu_plan(4, [0, 1]), {0: [0, 2], 1: [1, 3]})
        self.assertEqual(gate.gpu_plan(4, [0]), {0: [0, 1, 2, 3]})
        self.assertEqual(gate.gpu_plan(1, [0, 1]), {0: [0]})


@unittest.skipIf(__import__("shutil").which("bash") is None, "bash not available")
class RunbookTest(unittest.TestCase):
    def dry(self, stage):
        import os, subprocess, shutil
        env = dict(os.environ, DRY_RUN="1", SHARDS="0 4", HOME="/home/u", MSYS_NO_PATHCONV="1")
        return subprocess.run([shutil.which("bash"), str(ROOT / "scripts/reproduce/part2_english_pool.sh"), stage],
                              cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)

    def test_order_logging_and_usage(self):
        r = self.dry("all")
        self.assertEqual(r.returncode, 0, r.stderr)
        import re
        self.assertEqual(re.findall(r"== stage (\w+)", r.stdout), ["lid", "extract", "vad", "asr", "select", "gate"])
        for name in ("english_pool_lid", "english_pool_vad", "english_pool_asr", "english_pool_gate"):
            self.assertIn("gpu_log.sh " + name, r.stdout)        # every GPU stage goes through the ledger
        self.assertIn("train-00004-of-00150.parquet", r.stdout)
        self.assertEqual(self.dry("bogus").returncode, 2)


if __name__ == "__main__":
    unittest.main()
