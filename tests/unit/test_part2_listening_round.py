"""Blind listening round: build (pages, opaque names, key, sampling, stops) and score (rates, CI, paired delta)."""
import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/evaluation"))

import listening_round as lr  # noqa: E402


def _fixture(d: Path, en_arm_items: int | None = None) -> list[str]:
    """3 items per language; raw for all, 'american' for English (all, or the first en_arm_items)."""
    rows, refs = [], {}
    for sub in ("A", "am", "enr"):
        (d / sub).mkdir()
    for lang in ("hi", "ta", "en"):
        for k in range(1, 4):
            sid = f"open_{lang}_{k}"
            iid = f"{sid}/{lang}_{k:02d}"
            stem = iid.replace("/", "__")
            rows.append(dict(item_id=iid, speaker_id=sid, enrollment_language="xx", target_language=lang,
                             text=f"text {iid}", seed=k))
            refs[sid] = {"enrollment_path": f"{sid}.wav", "ref_text": "x"}
            (d / "enr" / f"{sid}.wav").write_bytes(b"REF" + sid.encode())
            (d / "A" / f"{stem}.wav").write_bytes(b"RAW" + stem.encode())
            if lang == "en" and (en_arm_items is None or k <= en_arm_items):
                (d / "am" / f"{stem}.wav").write_bytes(b"AM" + stem.encode())
    with open(d / "m.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (d / "refs.json").write_text(json.dumps(refs), encoding="utf-8")
    return [f"--manifest={d / 'm.csv'}", f"--refs={d / 'refs.json'}", f"--enr-dir={d / 'enr'}",
            f"--arm=raw={d / 'A'}", f"--arm=american={d / 'am'}", "--seed=20261119"]


def _fixture_args(d: Path) -> list[str]:
    """Build args for a fixture that already exists in d."""
    return [f"--manifest={d / 'm.csv'}", f"--refs={d / 'refs.json'}", f"--enr-dir={d / 'enr'}",
            f"--arm=raw={d / 'A'}", f"--arm=american={d / 'am'}", "--seed=20261119"]


def _build(argv):
    with redirect_stdout(io.StringIO()):
        lr.main(["build", *argv])


def _key(out: Path) -> list[dict]:
    with open(out / "key.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pages_key_and_blindness(self):
        out = self.d / "round"
        _build([*_fixture(self.d), "--sample=en=2", f"--out={out}"])
        key = _key(out)
        by_lang = {lang: [k for k in key if k["target_language"] == lang] for lang in ("hi", "ta", "en")}
        self.assertEqual({k: len(v) for k, v in by_lang.items()}, {"hi": 3, "ta": 3, "en": 4})
        self.assertEqual({k["arm"] for k in by_lang["hi"]}, {"raw"})
        en_items = {k["item_id"] for k in by_lang["en"]}
        self.assertEqual(len(en_items), 2)
        for arm in ("raw", "american"):  # both arms on the same sampled sentences
            self.assertEqual({k["item_id"] for k in by_lang["en"] if k["arm"] == arm}, en_items)
        for lang in ("hi", "ta", "en"):
            html = (out / f"page_{lang}.html").read_text(encoding="utf-8")
            data = json.loads(html.split("const ITEMS = ", 1)[1].split(";\n", 1)[0])
            self.assertEqual([x["rid"] for x in data], [f"{lang}{n:03d}" for n in range(1, len(data) + 1)])
            for x in data:  # every referenced file exists, and names reveal nothing
                self.assertTrue((out / x["gen"]).is_file() and (out / x["ref"]).is_file())
            for secret in ("open_", "american", "raw", "_01"):
                self.assertNotIn(secret, json.dumps([[x["gen"], x["ref"]] for x in data]))
            with open(out / f"sheet_{lang}.csv", encoding="utf-8") as f:
                self.assertEqual(next(csv.reader(f)), lr.SHEET_COLS)
        for k in key:  # key points at the right source audio
            src = (self.d / ("am" if k["arm"] == "american" else "A") / (k["item_id"].replace("/", "__") + ".wav"))
            self.assertEqual(k["audio_sha256"], lr.sha256_file(src))

    def test_blocks_keep_each_sentence_in_one_contiguous_run(self):
        out = self.d / "round"
        _build([*_fixture(self.d), "--sample=en=2", "--blocks=en=2", f"--out={out}"])
        en = sorted((k for k in _key(out) if k["target_language"] == "en"), key=lambda k: k["rid"])
        first, second = {k["item_id"] for k in en[:2]}, {k["item_id"] for k in en[2:]}
        self.assertEqual((len(first), len(second)), (1, 1))  # clips 1-2 = one sentence (both arms), 3-4 = other
        self.assertNotEqual(first, second)
        with self.assertRaises(SystemExit):  # more blocks than sentences
            _build([*_fixture_args(self.d), "--blocks=hi=9", f"--out={self.d / 'r9'}"])

    def test_page_names_the_language(self):
        page = lr.render_page("mai", [], 1)
        self.assertIn("<title>Maithili Listening Check</title>", page)
        self.assertIn("Native-like Maithili?", page)
        self.assertNotIn("__", page.replace("listen___", ""))  # every placeholder filled

    def test_same_seed_same_round(self):
        argv = _fixture(self.d)
        _build([*argv, f"--out={self.d / 'r1'}"])
        _build([*argv, f"--out={self.d / 'r2'}"])
        self.assertEqual(_key(self.d / "r1"), _key(self.d / "r2"))
        self.assertEqual((self.d / "r1/page_en.html").read_bytes(), (self.d / "r2/page_en.html").read_bytes())

    def test_partial_arm_stops(self):
        argv = _fixture(self.d, en_arm_items=2)
        with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()):
            lr.main(["build", *argv, f"--out={self.d / 'r'}"])

    def test_raw_required_and_non_empty_out_stops(self):
        argv = _fixture(self.d)
        no_raw = [x for x in argv if not x.startswith("--arm=raw")]
        with self.assertRaises(SystemExit):
            _build([*no_raw, f"--out={self.d / 'r'}"])
        (self.d / "full").mkdir()
        (self.d / "full" / "x").write_text("x")
        with self.assertRaises(SystemExit):
            _build([*argv, f"--out={self.d / 'full'}"])


def _key_rows():
    """English: 4 items x (raw, american); Hindi: 4 items raw."""
    key = {}
    for lang, arms in (("en", ("raw", "american")), ("hi", ("raw",))):
        for arm in arms:
            for i in range(4):
                rid = f"{lang}{arm[0]}{i}"
                key[rid] = dict(rid=rid, target_language=lang, arm=arm, item_id=f"s{i}/{lang}_{i}")
    return key


def _sheet(path: Path, rater: str, answers: dict[str, tuple[str, str]]):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rid", "native_like", "same_speaker", "notes", "rater"])
        for rid, (n, s) in answers.items():
            w.writerow([rid, n, s, "", rater])


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.key = _key_rows()

    def tearDown(self):
        self.tmp.cleanup()

    def test_rates_delta_and_agreement(self):
        # raw English native for both raters; american native for R1 only; same speaker always yes
        r1 = {rid: ("1", "1") for rid in self.key}
        r2 = {rid: ("0" if rid.startswith("ena") else "1", "1") for rid in self.key}
        _sheet(self.d / "a.csv", "R1", r1)
        _sheet(self.d / "b.csv", "R2", r2)
        rows = lr.score_rows(self.key, lr.read_sheets([self.d / "a.csv", self.d / "b.csv"], self.key), 7)
        m = {(r["target_language"], r["arm"], r["check"], r["vs"]): r for r in rows}
        self.assertEqual(m[("en", "raw", "native_like", "")]["value"], 1.0)
        self.assertEqual(m[("en", "american", "native_like", "")]["value"], 0.5)
        self.assertEqual(m[("en", "american", "native_like", "")]["agreement"], 0.0)
        self.assertEqual(m[("en", "raw", "native_like", "")]["agreement"], 1.0)
        d = m[("en", "american", "native_like", "raw")]
        self.assertEqual((d["value"], d["ci_lo"], d["ci_hi"], d["n_items"]), (-0.5, -0.5, -0.5, 4))
        self.assertEqual(m[("hi", "raw", "same_speaker", "")]["n_raters"], 2)
        self.assertNotIn(("hi", "raw", "native_like", "raw"), m)

    def test_blank_answers_not_counted(self):
        _sheet(self.d / "a.csv", "R1", {"hir0": ("1", ""), "hir1": ("0", ""), "hir2": ("", ""), "hir3": ("", "")})
        rows = lr.score_rows(self.key, lr.read_sheets([self.d / "a.csv"], self.key), 7)
        m = {(r["target_language"], r["arm"], r["check"]): r for r in rows}
        self.assertEqual((m[("hi", "raw", "native_like")]["value"], m[("hi", "raw", "native_like")]["n_items"]),
                         (0.5, 2))
        self.assertNotIn(("hi", "raw", "same_speaker"), m)

    def test_bad_sheets_stop(self):
        cases = {"unknown rid": ("R1", {"zz": ("1", "1")}), "bad value": ("R1", {"hir0": ("yes", "1")}),
                 "no rater": ("", {"hir0": ("1", "1")})}
        for name, (rater, ans) in cases.items():
            with self.subTest(name), self.assertRaises(SystemExit):
                _sheet(self.d / "x.csv", rater, ans)
                lr.read_sheets([self.d / "x.csv"], self.key)
        _sheet(self.d / "x.csv", "R1", {"hir0": ("1", "1")})
        with self.assertRaises(SystemExit):  # same rater twice
            lr.read_sheets([self.d / "x.csv", self.d / "x.csv"], self.key)


if __name__ == "__main__":
    unittest.main()
