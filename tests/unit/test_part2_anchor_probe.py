"""Anchor-schedule probe: tempo counter, unmasking schedule, anchor choice, report/decision, config, shell script."""
import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rime.common import tempo  # noqa: E402
from rime.part2_voice import anchor_schedule as asch  # noqa: E402
from rime.part2_voice import probe_report as pr  # noqa: E402

CONFIG = json.loads((ROOT / "configs/part2_voice/anchor_probe.json").read_text(encoding="utf-8"))
SCRIPT = ROOT / "scripts/reproduce/part2_anchor_probe.sh"
BASH = shutil.which("bash")


class TempoTest(unittest.TestCase):
    def test_devanagari_tamil_latin(self):
        self.assertEqual(tempo.syllables("नमस्ते"), 3)        # na-mas-te
        self.assertEqual(tempo.syllables("कमल"), 2)           # ka-mal: final schwa deleted
        self.assertEqual(tempo.syllables("घर"), 1)            # ghar
        self.assertEqual(tempo.syllables("न"), 1)             # one-syllable word keeps its vowel
        self.assertEqual(tempo.syllables("வணக்கம்"), 3)       # va-ṇak-kam (Tamil pulli = virama)
        self.assertEqual(tempo.syllables("hello world"), 3)
        self.assertEqual(tempo.syllables("हमर घर Darbhanga मे अछि।"), 2 + 1 + 3 + 1 + 2)

    def test_rate_and_empty(self):
        self.assertAlmostEqual(tempo.syllable_rate("नमस्ते", 1.5), 2.0)
        self.assertEqual(tempo.syllables("  "), 0)
        with self.assertRaises(ValueError):
            tempo.syllable_rate("x", 0)


class ScheduleTest(unittest.TestCase):
    def test_schedule_sums_to_all_tokens(self):
        ts = asch.time_steps(32, 0.1)
        sched = asch.unmask_schedule(150, 8, ts)
        self.assertEqual(len(sched), 32)
        self.assertEqual(sum(sched), 150 * 8)
        self.assertTrue(all(k >= 1 for k in sched))

    def test_most_tokens_commit_late_with_default_shift(self):
        sched = asch.unmask_schedule(150, 8, asch.time_steps(32, 0.1))
        f = [asch.committed_fraction(sched, k) for k in (0, 16, 22, 26, 29, 32)]
        self.assertEqual(f[0], 0.0)
        self.assertEqual(f[-1], 1.0)
        self.assertEqual(f, sorted(f))
        self.assertLess(f[1], 0.15)      # step 16: about 9% committed
        self.assertGreater(f[4], 0.4)    # step 29: about half

    def test_validate(self):
        asch.validate(0, 32, "enroll", has_anchor=False)
        for args in ((33, 32, "enroll", True), (-1, 32, "enroll", True), (0, 32, "speaker", True),
                     (8, 32, "enroll", False), (0, 32, "anchor", False)):
            with self.assertRaises(ValueError):
                asch.validate(*args)

    def test_two_pass_validate_and_schedule(self):
        asch.validate(0, 32, "generic", has_anchor=False, keep_layers=1)
        for args in ((0, 32, "generic", False, 0), (0, 32, "enroll", False, 1), (8, 32, "generic", True, 1),
                     (0, 32, "enroll", False, -1)):
            with self.subTest(args), self.assertRaises(ValueError):
                asch.validate(*args)
        sched = asch.unmask_schedule(150, 8 - 1, asch.time_steps(32, 0.1))  # pass 2 fills only layers 1..7
        self.assertEqual(sum(sched), 150 * 7)
        self.assertEqual(len(sched), 32)

    def test_native_target_tokens(self):
        # 22 syllables at 5.5 syl/s = 4 s of speech; 0.032 speech seconds per token -> 125 tokens
        self.assertEqual(asch.native_target_tokens(22, 5.5, 0.032), 125)
        self.assertEqual(asch.native_target_tokens(0, 5.5, 0.032), 1)
        for bad in ((10, 0, 0.03), (10, 5.0, 0)):
            with self.assertRaises(ValueError):
                asch.native_target_tokens(*bad)
        asch.validate(0, 32, "native", has_anchor=False)

    def test_clamp_tokens(self):
        self.assertEqual(asch.clamp_tokens(50, 200, (0.75, 1.5)), 150)   # too short -> 0.75x
        self.assertEqual(asch.clamp_tokens(400, 200, (0.75, 1.5)), 300)  # too long -> 1.5x
        self.assertEqual(asch.clamp_tokens(180, 200, (0.75, 1.5)), 180)  # inside: unchanged
        self.assertEqual(asch.clamp_tokens(50, 200, None), 50)
        for bad in ((0.0, 1.5), (1.2, 1.5), (0.75, 0.9)):
            with self.assertRaises(ValueError):
                asch.clamp_tokens(100, 200, bad)

    def test_choose_anchor(self):
        self.assertEqual(asch.choose_anchor({"open_hi_2": 0.8, "open_hi_1": 0.9}), "open_hi_1")
        self.assertEqual(asch.choose_anchor({"b": 0.5, "a": 0.5}), "a")
        with self.assertRaises(ValueError):
            asch.choose_anchor({})


def _rows(shift=0.0, lid_shift=0.0):
    rows = []
    for arm, s, l in (("raw", 0.0, 0.0), ("x", shift, lid_shift)):
        for lang in pr.LANGUAGES:
            for i in range(12):
                rows.append(dict(arm=arm, item_id=f"spk{i % 3}/{lang}_{i:02d}", language=lang, status="ok",
                                 speaker_similarity=0.97 + s + i * 1e-4, cer=0.03 + i * 1e-3, utmos=3.9,
                                 lid_source=0.10 + l, lid_target=0.8, syllables_per_second=5.0))
    return rows


class ReportTest(unittest.TestCase):
    def test_identical_arm_has_zero_delta(self):
        d = pr.paired_deltas(_rows(), ["raw", "x"], "raw", 7)
        for row in d:
            self.assertEqual((row["delta"], row["ci_lo"], row["ci_hi"]), (0.0, 0.0, 0.0))

    def test_constant_shift_is_recovered(self):
        d = pr.paired_deltas(_rows(shift=-0.002, lid_shift=-0.03), ["raw", "x"], "raw", 7)
        m = {(r["measure"], r["language"]): r for r in d}
        self.assertAlmostEqual(m[("speaker_similarity", "mean")]["delta"], -0.002, places=6)
        self.assertAlmostEqual(m[("lid_source", "hi")]["ci_hi"], -0.03, places=6)

    def test_decision_uses_preregistered_rules(self):
        good = pr.decide(pr.paired_deltas(_rows(lid_shift=-0.03), ["raw", "x"], "raw", 7), CONFIG["rules"])
        self.assertTrue(good["x"]["go"])
        bad = pr.decide(pr.paired_deltas(_rows(shift=-0.05, lid_shift=-0.03), ["raw", "x"], "raw", 7), CONFIG["rules"])
        self.assertFalse(bad["x"]["go"])
        self.assertFalse(bad["x"]["checks"]["speaker_similarity.ci_lo >= -0.015"])

    def test_missing_item_or_value_fails(self):
        rows = _rows()
        with self.assertRaises(ValueError):
            pr.paired_deltas(rows[:-1], ["raw", "x"], "raw", 7)
        rows[-1]["cer"] = ""
        with self.assertRaises(ValueError):
            pr.paired_deltas(rows, ["raw", "x"], "raw", 7)

    def test_language_absent_from_probe_is_skipped(self):
        rows = [r for r in _rows(shift=-0.002) if r["language"] == "en"]
        d = pr.paired_deltas(rows, ["raw", "x"], "raw", 7)
        self.assertEqual({r["language"] for r in d}, {"en", "mean"})
        m = {(r["measure"], r["language"]): r for r in d}
        self.assertAlmostEqual(m[("speaker_similarity", "mean")]["delta"], -0.002, places=6)

    def test_summary(self):
        s = pr.summarize(_rows(), ["raw"])
        self.assertEqual([r["language"] for r in s], list(pr.LANGUAGES))
        self.assertEqual(s[0]["n_ok"], 12)


class ConfigTest(unittest.TestCase):
    def test_arms(self):
        for f in ("anchor_probe.json", "anchor_probe_v2.json", "accent_instruct.json", "two_pass.json",
                  "native_tempo.json", "native_tempo_v2.json", "native_tempo_v3.json", "native_tempo_v4.json",
                  "reclone.json"):
            with self.subTest(f):
                self._check(json.loads((ROOT / "configs/part2_voice" / f).read_text(encoding="utf-8")))

    def _check(self, CONFIG):
        names = [a["name"] for a in CONFIG["arms"]]
        self.assertEqual(len(names), len(set(names)))
        self.assertIn(CONFIG["base_arm"], names)
        raw = next(a for a in CONFIG["arms"] if a["name"] == CONFIG["base_arm"])
        self.assertEqual((raw["switch_step"], raw["duration_from"]), (0, "enroll"))
        for a in CONFIG["arms"]:
            asch.validate(a["switch_step"], 32, a["duration_from"], has_anchor=True,
                          keep_layers=a.get("keep_layers", 0))

    def test_rules_refer_to_known_measures(self):
        for kind in ("accent", "tempo"):
            for r in CONFIG["rules"][kind]:
                self.assertIn(r["measure"], pr.MEASURES)
                self.assertIn(r["bound"], ("ci_lo", "ci_hi", "delta"))
                self.assertIn(r["op"], (">=", "<=", "<"))
        for v in (CONFIG["scoring"]["whisper"][1], CONFIG["scoring"]["wavlm"][1], CONFIG["scoring"]["lid"][1],
                  CONFIG["model"]["revision"]):
            self.assertRegex(v, r"^[0-9a-f]{40}$")


def _load_probe_script():
    import importlib.util
    spec = importlib.util.spec_from_file_location("probe_gen", ROOT / "scripts/inference/omnivoice_anchor_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class InstructArmTest(unittest.TestCase):
    """Accent-instruct arms: OmniVoice.generate(..., instruct=...) with the enrolled prompt; other arms unchanged."""

    def setUp(self):
        self.gen = _load_probe_script()

    def test_instruct_arm_calls_generate_with_instruct(self):
        calls = []

        class FakeModel:
            def generate(self, **kw):
                calls.append(kw)
                return ["AUDIO"]

        arm = {"name": "american", "switch_step": 0, "duration_from": "enroll", "instruct": "american accent"}
        y, diag = self.gen.generate_arm(FakeModel(), "Hello.", "en", arm, "PROMPT")
        self.assertEqual((y, diag), ("AUDIO", {"instruct": "american accent"}))
        self.assertEqual(calls, [dict(text="Hello.", language="en", voice_clone_prompt="PROMPT",
                                      instruct="american accent")])

    def test_plain_arm_goes_through_scheduler(self):
        seen = []
        orig = self.gen.generate_scheduled
        self.gen.generate_scheduled = lambda *a, **k: seen.append((a, k)) or ("Y", {})
        try:
            self.gen.generate_arm("M", "t", "hi", {"name": "raw", "switch_step": 0, "duration_from": "enroll"}, "P")
        finally:
            self.gen.generate_scheduled = orig
        self.assertEqual(seen, [(("M", "t", "hi", "P", None),
                                 dict(switch_step=0, duration_from="enroll", keep_layers=0, target_tokens=None,
                                      target_clamp=None, tail_s=0.0, instruct=None))])

    def test_native_floor(self):
        nt = {"rate": {"mai": 4.51}, "speech_seconds_per_token": {"mai": 0.04}}
        fl = {"min_word_s": 0.25, "pause_s": 0.15}
        text = "कृपया 'ज्ञ' आ 'त्र' जेकाँ कठिन ध्वनि, धीरे-धीरे उच्चारण करू।"
        base = self.gen.native_tokens(text, "mai", nt)
        floored = self.gen.native_tokens(text, "mai", nt, fl)
        self.assertGreater(floored, base)                       # short words and the comma pause add time
        self.assertEqual(self.gen.native_tokens("कठिन", "mai", nt, {"min_word_s": 0, "pause_s": 0}),
                         self.gen.native_tokens("कठिन", "mai", nt))   # a zero floor changes nothing
        self.assertEqual(self.gen.phone_units("त्र"), 3)          # t, r, a
        self.assertEqual(self.gen.phone_units("check"), 5)
        long_words = "उच्चारण उच्चारण"
        self.assertGreater(self.gen.native_tokens(long_words, "mai", nt, {"min_phone_s": 0.2, "pause_s": 0}),
                           self.gen.native_tokens(long_words, "mai", nt, {"min_word_s": 0.25, "pause_s": 0}))
        self.gen.check_arms([{"name": "p", "switch_step": 0, "duration_from": "native", "clamp": [0.75, 1.0],
                              "floor": {"min_phone_s": 0.07, "pause_s": 0.15}}], False, nt, ("mai",))
        arm = {"name": "f", "switch_step": 0, "duration_from": "native", "clamp": [0.75, 1.0], "floor": fl}
        self.gen.check_arms([arm], False, nt, ("mai",))
        for bad in (dict(arm, duration_from="enroll", clamp=None), dict(arm, floor={"min_word_s": 2, "pause_s": 0}),
                    dict(arm, floor={"min_word_s": 0.2})):
            bad = {k: v for k, v in bad.items() if v is not None}
            with self.subTest(bad), self.assertRaises(SystemExit):
                self.gen.check_arms([bad], False, nt, ("mai",))

    def test_accent_instruct_with_pad_tail(self):
        seen = []
        orig = self.gen.generate_scheduled
        self.gen.generate_scheduled = lambda *a, **k: seen.append(k) or ("Y", {})
        try:
            arm = {"name": "a", "switch_step": 0, "duration_from": "enroll", "accent_instruct": "indian accent",
                   "tail_s": 0.3}
            self.gen.check_arms([arm], False)
            self.gen.generate_arm("M", "t", "en", arm, "P")
        finally:
            self.gen.generate_scheduled = orig
        self.assertEqual((seen[0]["instruct"], seen[0]["tail_s"]), ("indian accent", 0.3))
        for bad in (dict(arm, accent_instruct=""), dict(arm, instruct="x")):
            with self.subTest(bad), self.assertRaises(SystemExit):
                self.gen.check_arms([bad], False)

    def test_tail_and_prompt_path(self):
        from pathlib import Path
        seen = []
        orig = self.gen.generate_scheduled
        self.gen.generate_scheduled = lambda *a, **k: seen.append(k) or ("Y", {})
        try:
            arm = {"name": "t", "switch_step": 0, "duration_from": "enroll", "tail_s": 0.3}
            self.gen.generate_arm("M", "t", "hi", arm, "P")
        finally:
            self.gen.generate_scheduled = orig
        self.assertEqual(seen[0]["tail_s"], 0.3)
        for bad in (dict(arm, tail_s=2), dict(arm, tail_s="0.3")):
            with self.subTest(bad), self.assertRaises(SystemExit):
                self.gen.check_arms([bad], False)
        dt, enr = Path("/dt"), Path("/enr")
        self.assertEqual(self.gen.prompt_wav(dt, enr, {"enrollment_path": "s/e.wav", "prompt_path": "prompts/s.wav"}),
                         dt / "prompts/s.wav")
        self.assertEqual(self.gen.prompt_wav(dt, enr, {"enrollment_path": "s/e.wav"}), enr / "s/e.wav")

    def test_pad_duration_arm(self):
        import sys
        import types
        from unittest import mock

        class Cfg:
            def __init__(self, **kw):
                self.kw = kw

        fake = types.ModuleType("omnivoice.models.omnivoice")
        fake.OmniVoiceGenerationConfig = Cfg
        seen = []
        orig = self.gen.generate_scheduled
        self.gen.generate_scheduled = lambda *a, **k: seen.append(k) or ("Y", {})
        try:
            with mock.patch.dict(sys.modules, {"omnivoice": types.ModuleType("omnivoice"),
                                               "omnivoice.models": types.ModuleType("omnivoice.models"),
                                               "omnivoice.models.omnivoice": fake}):
                arm = {"name": "raw_pad", "switch_step": 0, "duration_from": "enroll", "pad_duration": 0.2}
                self.gen.generate_arm("M", "t", "mai", arm, "P")
        finally:
            self.gen.generate_scheduled = orig
        self.assertEqual(seen[0]["gen_config"].kw, {"pad_duration": 0.2})
        for bad in (dict(arm, pad_duration=2), dict(arm, pad_duration="0.2"), dict(arm, instruct="indian accent")):
            with self.subTest(bad), self.assertRaises(SystemExit):
                self.gen.check_arms([bad], False)

    def test_clamp_arm(self):
        seen = []
        orig = self.gen.generate_scheduled
        self.gen.generate_scheduled = lambda *a, **k: seen.append(k) or ("Y", {})
        try:
            arm = {"name": "native_clamp", "switch_step": 0, "duration_from": "native", "clamp": [0.75, 1.5]}
            self.gen.generate_arm("M", "t", "hi", arm, "P", target_tokens=90)
        finally:
            self.gen.generate_scheduled = orig
        self.assertEqual((seen[0]["target_tokens"], seen[0]["target_clamp"]), (90, (0.75, 1.5)))
        nt = {"rate": {"hi": 5.5}, "speech_seconds_per_token": {"hi": 0.032}}
        for bad in (dict(arm, clamp=[1.2, 1.5]), dict(arm, clamp=[0.75]), dict(arm, duration_from="enroll")):
            with self.subTest(bad), self.assertRaises(SystemExit):
                self.gen.check_arms([bad], False, nt, ("hi",))

    def test_native_arm_length_and_checks(self):
        nt = {"rate": {"hi": 5.5}, "speech_seconds_per_token": {"hi": 0.032}}
        self.assertEqual(self.gen.native_tokens("नमस्ते", "hi", nt), round(3 / 5.5 / 0.032))
        arm = {"name": "native_dur", "switch_step": 0, "duration_from": "native"}
        self.gen.check_arms([arm], False, nt, ("hi",))
        for arms, langs in (([arm], ("hi", "ta")),                       # no values for ta
                            ([dict(arm, switch_step=8)], ("hi",)),       # native arms are plain cloning
                            ([dict(arm, instruct="indian accent")], ("hi",))):
            with self.subTest(arms=arms, langs=langs), self.assertRaises(SystemExit):
                self.gen.check_arms(arms, True, nt, langs)
        with self.assertRaises(SystemExit):
            self.gen.check_arms([arm], False, None, ("hi",))

    def test_two_pass_arm_passes_keep_layers(self):
        seen = []
        orig = self.gen.generate_scheduled
        self.gen.generate_scheduled = lambda *a, **k: seen.append(k) or ("Y", {})
        try:
            arm = {"name": "twopass_l0", "switch_step": 0, "duration_from": "generic", "keep_layers": 1}
            self.gen.generate_arm("M", "t", "hi", arm, "P")
        finally:
            self.gen.generate_scheduled = orig
        self.assertEqual(seen, [dict(switch_step=0, duration_from="generic", keep_layers=1, target_tokens=None,
                                     target_clamp=None, tail_s=0.0, instruct=None)])

    def test_two_pass_config(self):
        cfg = json.loads((ROOT / "configs/part2_voice/two_pass.json").read_text(encoding="utf-8"))
        self.assertEqual((cfg["items"], cfg["model"], cfg["scoring"]), (CONFIG["items"], CONFIG["model"],
                                                                         CONFIG["scoring"]))
        self.assertEqual([a["name"] for a in cfg["arms"]], ["raw", "twopass_l0"])
        self.gen.check_arms(cfg["arms"], False)  # two-pass needs no anchors

    def test_native_tempo_config(self):
        cfg = json.loads((ROOT / "configs/part2_voice/native_tempo.json").read_text(encoding="utf-8"))
        self.assertEqual((cfg["items"], cfg["model"], cfg["scoring"]), (CONFIG["items"], CONFIG["model"],
                                                                         CONFIG["scoring"]))
        self.assertEqual([a["name"] for a in cfg["arms"]], ["raw", "native_dur"])
        self.gen.check_arms(cfg["arms"], False, cfg["native_tempo"], tuple(cfg["items"]["languages"]))
        no_change = [dict(arm="native_dur", measure=r["measure"], language="mean", delta=0.0, ci_lo=0.0, ci_hi=0.0)
                     for r in cfg["rules"]["tempo"]]
        verdict = pr.decide(no_change, cfg["rules"])
        self.assertEqual(verdict["native_dur"]["kind"], "tempo")
        self.assertTrue(verdict["native_dur"]["go"])  # no change at all passes every safety rule
        # a typical Hindi sentence (~40 syllables) gets a few seconds, not a degenerate length
        self.assertTrue(150 < self.gen.native_tokens("क" * 40, "hi", cfg["native_tempo"]) < 250)

    def test_native_tempo_v2_keeps_v1_values(self):
        v1 = json.loads((ROOT / "configs/part2_voice/native_tempo.json").read_text(encoding="utf-8"))
        for name, clamp in (("native_tempo_v2.json", [0.75, 1.5]), ("native_tempo_v3.json", [0.75, 1.0])):
            v = json.loads((ROOT / "configs/part2_voice" / name).read_text(encoding="utf-8"))
            for k in ("items", "model", "scoring", "native_tempo"):
                self.assertEqual(v[k], v1[k], (name, k))
            self.assertEqual(v["rules"]["tempo"], v1["rules"]["tempo"])
            self.assertEqual(v["arms"][1]["clamp"], clamp)
            self.assertEqual(v["rules"]["tempo_arms"], [v["arms"][1]["name"]])
            self.gen.check_arms(v["arms"], False, v["native_tempo"], tuple(v["items"]["languages"]))
        self.assertEqual(asch.clamp_tokens(400, 200, (0.75, 1.0)), 200)  # v3 never lengthens

    def test_reclone_prompt_uses_pass1_clip_and_sentence(self):
        import hashlib
        import tempfile

        class FakeModel:
            def __init__(self):
                self.calls = []

            def create_voice_clone_prompt(self, **kw):
                self.calls.append(kw)
                return "PASS1_PROMPT"

        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "raw"
            src.mkdir()
            (src / "spk__hi_01.wav").write_bytes(b"RIFF-fake")
            sha = hashlib.sha256(b"RIFF-fake").hexdigest()
            (src / "spk__hi_01.json").write_text(json.dumps(dict(status="ok", audio_sha256=sha)), encoding="utf-8")
            m = FakeModel()
            prompt, extra = self.gen.reclone_prompt(m, src, "spk__hi_01", "नमस्ते दुनिया")
            self.assertEqual(prompt, "PASS1_PROMPT")
            self.assertEqual(m.calls, [dict(ref_audio=str(src / "spk__hi_01.wav"), ref_text="नमस्ते दुनिया")])
            self.assertEqual(extra, dict(pass1_arm="raw", pass1_audio_sha256=sha))
            # failed pass 1, changed audio, missing clip: errors, never a fallback to the enrollment prompt
            (src / "spk__hi_01.json").write_text(json.dumps(dict(status="failed", error="x")), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.gen.reclone_prompt(m, src, "spk__hi_01", "t")
            (src / "spk__hi_01.json").write_text(json.dumps(dict(status="ok", audio_sha256="0" * 64)),
                                                 encoding="utf-8")
            with self.assertRaises(ValueError):
                self.gen.reclone_prompt(m, src, "spk__hi_01", "t")
            with self.assertRaises(FileNotFoundError):
                self.gen.reclone_prompt(m, src, "spk__hi_02", "t")
            self.assertEqual(len(m.calls), 1)

    def test_reclone_config_and_arm_checks(self):
        cfg = json.loads((ROOT / "configs/part2_voice/reclone.json").read_text(encoding="utf-8"))
        two = json.loads((ROOT / "configs/part2_voice/two_pass.json").read_text(encoding="utf-8"))
        for k in ("items", "model", "scoring", "rules", "base_arm"):
            self.assertEqual(cfg[k], two[k], k)
        self.assertEqual(cfg["arms"][1], {"name": "reclone", "switch_step": 0, "duration_from": "enroll",
                                          "reclone_from": "raw"})
        self.gen.check_arms(cfg["arms"], False)
        rc = cfg["arms"][1]
        for arms in ([rc, cfg["arms"][0]],                        # pass 1 arm must come first
                     [cfg["arms"][0], dict(rc, reclone_from="x")],
                     [cfg["arms"][0], dict(rc, switch_step=8)],
                     [cfg["arms"][0], dict(rc, instruct="indian accent")]):
            with self.subTest(arms=arms), self.assertRaises(SystemExit):
                self.gen.check_arms(arms, True)

    def test_bad_arms_stop_before_model_load(self):
        bad_instruct = [{"name": "a", "switch_step": 16, "duration_from": "enroll", "instruct": "british accent"}]
        needs_anchor = [{"name": "b", "switch_step": 0, "duration_from": "anchor"}]
        bad_two_pass = [{"name": "c", "switch_step": 0, "duration_from": "enroll", "keep_layers": 1}]
        for arms, have in ((bad_instruct, True), (needs_anchor, False), (bad_two_pass, True)):
            with self.subTest(arms[0]["name"]), self.assertRaises(SystemExit):
                self.gen.check_arms(arms, have)
        self.gen.check_arms(json.loads((ROOT / "configs/part2_voice/accent_instruct.json")
                                       .read_text(encoding="utf-8"))["arms"], False)

    def test_accent_config_is_english_only_and_keeps_raw(self):
        cfg = json.loads((ROOT / "configs/part2_voice/accent_instruct.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["items"]["languages"], ["en"])
        self.assertEqual(cfg["model"], CONFIG["model"])
        self.assertEqual(cfg["scoring"], CONFIG["scoring"])
        raw = next(a for a in cfg["arms"] if a["name"] == cfg["base_arm"])
        self.assertNotIn("instruct", raw)
        for a in cfg["arms"]:
            if "instruct" in a:
                self.assertTrue(a["instruct"].endswith(" accent"), a)


@unittest.skipIf(BASH is None, "bash not available")
class ScriptTest(unittest.TestCase):
    def dry(self, stage):
        env = dict(os.environ, DRY_RUN="1", DATA_ROOT="/data/HP-4", GPUS="0,1", MSYS_NO_PATHCONV="1")
        return subprocess.run([BASH, str(SCRIPT), stage], cwd=ROOT, env=env, capture_output=True, text=True,
                              encoding="utf-8", timeout=60)

    def test_syntax_and_order(self):
        self.assertEqual(subprocess.run([BASH, "-n", str(SCRIPT)]).returncode, 0)
        r = self.dry("all")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(re.findall(r"== stage (\w+)", r.stdout),
                         ["check", "anchors", "selfcheck", "generate", "verify_raw", "score", "report"])
        self.assertIn("--self-check 3", r.stdout)
        self.assertEqual(len(re.findall(r"--rank (\d) --world 2", r.stdout)), 2)

    def test_unknown_stage(self):
        self.assertEqual(self.dry("bogus").returncode, 2)


if __name__ == "__main__":
    unittest.main()
