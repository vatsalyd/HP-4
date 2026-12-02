"""Best-of-N selection (scripts/evaluation/best_of_n.py) and the seed_offset arms that feed it."""
import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT / "configs/part2_voice/best_of_5.json").read_text(encoding="utf-8"))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BON = _load("best_of_n", "scripts/evaluation/best_of_n.py")


def cand(n=0.0, c=0.0, r=0.0, z=0.0, p=0.0, s=0.97):
    return dict(natural=n, clear=c, robotic=r, noisy=z, pacing=p, speaker=s)


class RankTest(unittest.TestCase):
    def test_ranks_match_pandas_average(self):
        self.assertEqual(BON.ranks_desc([3.0, 1.0, 2.0]), [1.0, 3.0, 2.0])
        self.assertEqual(BON.ranks_desc([5.0, 5.0, 1.0]), [1.5, 1.5, 3.0])  # tie shares the mean rank

    def test_rank_selector_weights_speaker_double(self):
        # cand 0 best on 3 Qwen checks, cand 1 best on 2 Qwen checks + speaker: (3*1+2*2+2*2)/7 vs (3*2+2*1+2*1)/7
        cands = [cand(n=2, c=2, r=2, z=0, p=0, s=0.90), cand(n=1, c=1, r=1, z=1, p=1, s=0.95)]
        self.assertEqual(BON.pick(cands, "rank"), 1)

    def test_sum_selector_and_ties(self):
        cands = [cand(n=1.0, s=0.9), cand(n=0.5, s=1.0)]          # 1.0 + 4.5 vs 0.5 + 5.0 -> tie -> lower seed
        self.assertEqual(BON.pick(cands, "sum"), 0)
        self.assertEqual(BON.pick([cand(n=0.0), cand(n=3.0)], "sum"), 1)
        with self.assertRaises(ValueError):
            BON.pick(cands, "median")

    def test_rounding_as_notebook(self):
        # 0.971 vs 0.9714 round to the same speaker value, so the Qwen margins decide
        self.assertEqual(BON.pick([cand(n=0.0, s=0.9714), cand(n=1.0, s=0.971)], "sum"), 1)


def _rows(arms, items, spk):
    rows, qwen = [], []
    for a in arms:
        for i in items:
            base = dict(arm=a, item_id=i, language=i.split("/")[1][:2], status="ok", speaker_similarity=spk[(a, i)],
                        cer=0.03, utmos=3.9, lid_source=0.0, lid_target=0.9, syllables_per_second=5.0)
            rows.append(base)
            qwen.append(dict(arm=a, item_id=i, natural=0, clear=0, robotic=0, noisy=0, pacing=0, nll=1.0))
    return rows, qwen


class SelectAllTest(unittest.TestCase):
    def test_picks_and_rows(self):
        arms = ["seed0", "seed1"]
        items = ["spk/hi_01", "spk/ta_01", "spk/en_01"]
        spk = {(a, i): (0.95 if a == "seed1" and i == "spk/hi_01" else 0.90) for a in arms for i in items}
        rows, picks = BON.select_all(*_rows(arms, items, spk), arms)
        self.assertEqual(picks["rank"]["spk/hi_01"], "seed1")
        self.assertEqual(picks["sum"]["spk/ta_01"], "seed0")      # full tie -> lower seed
        best = [r for r in rows if r["arm"] == "best_rank"]
        self.assertEqual(len(best), 3)
        self.assertEqual(next(r for r in best if r["item_id"] == "spk/hi_01")["picked_arm"], "seed1")

    def test_missing_or_failed_candidate_stops(self):
        arms = ["seed0", "seed1"]
        items = ["spk/hi_01"]
        rows, qwen = _rows(arms, items, {(a, i): 0.9 for a in arms for i in items})
        with self.assertRaises(ValueError):
            BON.select_all(rows, qwen[:1], arms)
        rows[1]["status"] = "failed"
        with self.assertRaises(ValueError):
            BON.select_all(rows, qwen, arms)


class ConfigTest(unittest.TestCase):
    def test_five_seed_arms(self):
        self.assertEqual([a["seed_offset"] for a in CFG["arms"]], [0, 1, 2, 3, 4])
        self.assertEqual(CFG["base_arm"], "seed0")
        v3 = json.loads((ROOT / "configs/part2_voice/native_tempo_v3.json").read_text(encoding="utf-8"))
        shrink = next(a for a in v3["arms"] if a["name"] == "native_shrink")
        for a in CFG["arms"]:
            self.assertEqual((a["duration_from"], a["clamp"]), (shrink["duration_from"], shrink["clamp"]))
        self.assertEqual((CFG["items"], CFG["native_tempo"]), (v3["items"], v3["native_tempo"]))
        gen = _load("probe_gen", "scripts/inference/omnivoice_anchor_probe.py")
        gen.check_arms(CFG["arms"], False, CFG["native_tempo"], ("hi", "ta", "en"))
        with self.assertRaises(SystemExit):
            gen.check_arms([dict(CFG["arms"][1], seed_offset=-1)], False, CFG["native_tempo"], ("hi",))


class QwenContractTest(unittest.TestCase):
    def test_scorer_writes_what_the_selector_reads(self):
        qs = _load("qwen_audio_scores", "scripts/evaluation/qwen_audio_scores.py")
        self.assertEqual(tuple(qs.QUESTIONS), BON.QWEN)
        self.assertEqual(qs.COLUMNS, ["arm", "item_id", *BON.QWEN, "nll"])
        self.assertEqual({k: s for k, (_, s) in qs.QUESTIONS.items()},
                         {"natural": 1, "clear": 1, "robotic": -1, "noisy": -1, "pacing": -1})


if __name__ == "__main__":
    unittest.main()
