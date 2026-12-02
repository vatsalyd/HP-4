#!/usr/bin/env python3
"""Blind cross-lingual listening round for Part 2 (development only; not a PS measure).

build: one self-contained page per target language. Each clip shows the speaker's enrollment clip
(reference) and one generated clip; raters answer two yes/no checks (native-like for this language,
same speaker as the reference). Clip and reference files get opaque names, the arm is hidden, and
the answer key goes to key.csv (do not share it with raters).

python -B scripts/evaluation/listening_round.py build --manifest <devtest_v2>/devtest_manifest.csv \
  --refs <devtest_v2>/enrollment_ref_text.json --enr-dir <part2_dev_open_v1> \
  --arm raw=<devtest_v2>/out/A --arm american=<probe>/american ... \
  --langs hi ta en --sample en=20 --seed 20261119 --out <round dir>

score: rate per language/arm/check (rater-mean per item, 95% CI by item bootstrap) + paired delta vs raw.

python -B scripts/evaluation/listening_round.py score --key <round>/key.csv --sheets listen_*.csv \
  --seed 20261119 --out <round>/listening_results.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rime.common.protocol import bootstrap_replicates, ci_from_replicates, select, selection_order  # noqa: E402

LANG_NAMES = {"hi": "Hindi", "ta": "Tamil", "en": "English", "mai": "Maithili"}
CHECKS = ["native_like", "same_speaker"]
SHEET_COLS = ["rid", *CHECKS, "notes"]
KEY_COLS = ["rid", "target_language", "arm", "item_id", "speaker_id", "enrollment_language", "audio_sha256"]
RESULT_COLS = ["target_language", "arm", "check", "vs", "n_items", "n_raters", "value", "ci_lo", "ci_hi", "agreement"]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def opaque(seed: int, kind: str, name: str) -> str:
    """Short stable file name that does not reveal speaker, language or arm."""
    return hashlib.sha256(f"{seed}|{kind}|{name}".encode()).hexdigest()[:12]


def plan(items: list[dict], arms: dict[str, Path], langs: list[str], sample: dict[str, int],
         seed: int, blocks: dict[str, int] | None = None) -> dict[str, list[dict]]:
    """Clips per language, in blind order. Arm 'raw' must cover every chosen item; any other arm
    must cover all of them or none (partial coverage stops the build). blocks[lang] = k splits the
    page into k contiguous runs of whole sentences (every arm of a sentence in the same run), so
    raters can split the page by clip number and still compare arms within one rater."""
    if "raw" not in arms:
        sys.exit("STOP: an arm named 'raw' is required")
    out = {}
    for lang in langs:
        by_id = {r["item_id"]: r for r in items if r["target_language"] == lang}
        if not by_id:
            sys.exit(f"STOP: no items for {lang}")
        chosen = select(seed, f"listen_items_{lang}", by_id, sample.get(lang))
        clips = []
        for arm, d in arms.items():
            have = [i for i in chosen if (d / f"{i.replace('/', '__')}.wav").is_file()]
            if not have and arm != "raw":
                continue
            if len(have) != len(chosen):
                missing = sorted(set(chosen) - set(have))[:3]
                sys.exit(f"STOP: arm {arm} has {len(have)}/{len(chosen)} {lang} clips, e.g. missing {missing}")
            clips += [dict(arm=arm, src=d / f"{i.replace('/', '__')}.wav", **by_id[i]) for i in chosen]
        order = selection_order(seed, f"listen_order_{lang}", [f"{c['arm']}|{c['item_id']}" for c in clips])
        pos = {k: n for n, k in enumerate(order)}
        k = (blocks or {}).get(lang, 1)
        if not 1 <= k <= len(chosen):
            sys.exit(f"STOP: --blocks {lang}={k} must be between 1 and {len(chosen)}")
        block = {i: n * k // len(chosen) for n, i in enumerate(chosen)}
        clips.sort(key=lambda c: (block[c["item_id"]], pos[f"{c['arm']}|{c['item_id']}"]))
        for n, c in enumerate(clips, 1):
            c["rid"] = f"{lang}{n:03d}"
        out[lang] = clips
    return out


def build(a: argparse.Namespace) -> None:
    arms = {}
    for spec in a.arm:
        name, _, d = spec.partition("=")
        if not name or not d or name in arms:
            sys.exit(f"STOP: bad or repeated --arm {spec!r} (use NAME=DIR)")
        arms[name] = Path(d)
    sample = {s.partition("=")[0]: int(s.partition("=")[2]) for s in a.sample}
    blocks = {s.partition("=")[0]: int(s.partition("=")[2]) for s in a.blocks}
    with open(a.manifest, encoding="utf-8", newline="") as f:
        items = list(csv.DictReader(f))
    refs = json.loads(Path(a.refs).read_text(encoding="utf-8"))
    if a.out.exists() and any(a.out.iterdir()):
        sys.exit(f"STOP: {a.out} is not empty; use a new --out")
    audio = a.out / "audio"
    audio.mkdir(parents=True, exist_ok=True)

    key_rows = []
    for lang, clips in plan(items, arms, a.langs, sample, a.seed, blocks).items():
        page_items = []
        for c in clips:
            gen = f"g_{opaque(a.seed, 'gen', c['arm'] + '|' + c['item_id'])}.wav"
            shutil.copyfile(c["src"], audio / gen)
            sid = c["speaker_id"]
            if sid not in refs:
                sys.exit(f"STOP: no enrollment clip for speaker {sid}")
            ref = f"r_{opaque(a.seed, 'ref', sid)}.wav"
            if not (audio / ref).exists():
                shutil.copyfile(Path(a.enr_dir) / refs[sid]["enrollment_path"], audio / ref)
            page_items.append(dict(rid=c["rid"], gen=f"audio/{gen}", ref=f"audio/{ref}", text=c["text"]))
            key_rows.append(dict(rid=c["rid"], target_language=lang, arm=c["arm"], item_id=c["item_id"],
                                 speaker_id=sid, enrollment_language=c["enrollment_language"],
                                 audio_sha256=sha256_file(audio / gen)))
        with open(a.out / f"sheet_{lang}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(SHEET_COLS)
            w.writerows([[p["rid"], "", "", ""] for p in page_items])
        (a.out / f"page_{lang}.html").write_text(render_page(lang, page_items, a.seed), encoding="utf-8")
        print(f"{lang}: {len(page_items)} clips -> page_{lang}.html")
    with open(a.out / "key.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=KEY_COLS)
        w.writeheader()
        w.writerows(key_rows)
    print(f"key.csv: {len(key_rows)} rows (keep private until all sheets are back)")


def read_sheets(paths: list[Path], key: dict[str, dict]) -> dict[str, dict[str, dict[str, int]]]:
    """answers[rid][check][rater] = 0/1. Blank answers are skipped (not counted as fail)."""
    answers: dict = {}
    for p in paths:
        rows = list(csv.DictReader(p.read_text(encoding="utf-8-sig").splitlines()))
        for r in rows:
            rid, rater = r.get("rid", ""), (r.get("rater") or "").strip()
            if rid not in key:
                sys.exit(f"STOP: {p.name}: rid {rid!r} is not in key.csv")
            if not rater:
                sys.exit(f"STOP: {p.name}: row {rid} has no rater code")
            for c in CHECKS:
                v = (r.get(c) or "").strip()
                if v not in ("", "0", "1"):
                    sys.exit(f"STOP: {p.name}: {rid}.{c} = {v!r} (allowed: blank, 0, 1)")
                if v == "":
                    continue
                slot = answers.setdefault(rid, {}).setdefault(c, {})
                if rater in slot:
                    sys.exit(f"STOP: rater {rater} answered {rid} twice")
                slot[rater] = int(v)
    return answers


def score_rows(key: dict[str, dict], answers: dict, seed: int) -> list[dict]:
    """Per language, arm and check: mean over items of the rater-mean yes rate, 95% CI by resampling items
    (rime.common.protocol). Arms other than raw also get a paired delta vs raw on the same items.
    agreement = share of items with 2+ answers where all raters gave the same answer."""
    groups: dict = {}
    for rid, k in key.items():
        groups.setdefault((k["target_language"], k["arm"]), {})[k["item_id"]] = rid
    out = []
    for (lang, arm), by_item in sorted(groups.items()):
        for c in CHECKS:
            votes = {i: answers.get(rid, {}).get(c, {}) for i, rid in by_item.items()}
            val = {i: sum(v.values()) / len(v) for i, v in votes.items() if v}
            if not val:
                continue
            multi = [v for v in votes.values() if len(v) >= 2]
            agree = round(sum(len(set(v.values())) == 1 for v in multi) / len(multi), 4) if multi else ""
            raters = {r for v in votes.values() for r in v}
            stat = lambda ids, d=val: sum(d[i] for i in ids) / len(ids)  # noqa: E731
            lo, hi = ci_from_replicates(bootstrap_replicates(seed, f"listen/{lang}/{arm}/{c}", list(val), stat))
            out.append(dict(target_language=lang, arm=arm, check=c, vs="", n_items=len(val), n_raters=len(raters),
                            value=round(stat(list(val)), 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                            agreement=agree))
            base = groups.get((lang, "raw"))
            if arm == "raw" or base is None:
                continue
            bvotes = {i: answers.get(rid, {}).get(c, {}) for i, rid in base.items()}
            both = [i for i in val if bvotes.get(i)]
            if not both:
                continue
            diff = {i: val[i] - sum(bvotes[i].values()) / len(bvotes[i]) for i in both}
            dstat = lambda ids, d=diff: sum(d[i] for i in ids) / len(ids)  # noqa: E731
            lo, hi = ci_from_replicates(bootstrap_replicates(seed, f"listen/{lang}/{arm}-raw/{c}", both, dstat))
            out.append(dict(target_language=lang, arm=arm, check=c, vs="raw", n_items=len(both),
                            n_raters=len(raters), value=round(dstat(both), 4), ci_lo=round(lo, 4),
                            ci_hi=round(hi, 4), agreement=""))
    return out


def score(a: argparse.Namespace) -> None:
    with open(a.key, encoding="utf-8", newline="") as f:
        key = {r["rid"]: r for r in csv.DictReader(f)}
    rows = score_rows(key, read_sheets(a.sheets, key), a.seed)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["target_language"], r["arm"], r["check"], f"vs {r['vs']}" if r["vs"] else "",
              r["value"], f"[{r['ci_lo']}, {r['ci_hi']}]", f"n={r['n_items']}", f"agree={r['agreement']}")


def render_page(lang: str, items: list[dict], seed: int) -> str:
    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    store = f"listen_{lang}_{opaque(seed, 'page', data)}"
    return (TEMPLATE.replace("__LANG__", LANG_NAMES.get(lang, lang)).replace("__CODE__", lang)
            .replace("__N__", str(len(items))).replace("__STORE__", store).replace("__ITEMS__", data))


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__LANG__ Listening Check</title>
<style>
:root{--bg:#fafafa;--card:#fff;--ink:#1d1d1f;--muted:#5b5b60;--line:#dcdce2;--acc:#1f5fbf;--ok:#1d7a3e;--bad:#a12a2a}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#141416;--card:#1e1e22;--ink:#ececf0;--muted:#a0a0a8;--line:#34343b;--acc:#7aa7ff;--ok:#5cc583;--bad:#ff7b7b}}
:root[data-theme="dark"]{--bg:#141416;--card:#1e1e22;--ink:#ececf0;--muted:#a0a0a8;--line:#34343b;--acc:#7aa7ff;--ok:#5cc583;--bad:#ff7b7b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,Segoe UI,Helvetica,Arial,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:10px 0}
.wrap{max-width:980px;margin:0 auto;padding:0 16px}
h1{font-size:18px;margin:0 0 6px}.bar{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.bar input{padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);width:170px}
button{padding:7px 12px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);cursor:pointer;font:inherit}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff}
.prog{font-weight:600}.muted{color:var(--muted);font-size:13px}
details{margin:12px 0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:12px 0}
.card.done{border-left:4px solid var(--ok)}
.rid{font-weight:700;font-size:16px}
.players{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:8px 0}
.pl{display:flex;flex-direction:column;gap:4px}.pl span{font-size:13px;color:var(--muted)}audio{width:100%}
.tx{font-size:18px;line-height:1.6;margin:8px 0;padding:8px 10px;background:var(--bg);border-radius:6px;word-break:break-word}
.q{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center;margin:6px 0}
.q .lab{min-width:300px}.seg{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}
.seg button{border:0;border-radius:0;padding:5px 16px}.seg button.on.y{background:var(--ok);color:#fff}.seg button.on.n{background:var(--bad);color:#fff}
textarea{width:100%;min-height:32px;padding:6px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);font:inherit}
.hidden{display:none}
@media (max-width:640px){.players{grid-template-columns:1fr}.q .lab{min-width:0;width:100%}}
</style></head><body>
<header><div class="wrap">
<h1>__LANG__ listening check: __N__ clips (blind)</h1>
<div class="bar">
<span class="prog" id="prog"></span>
<input id="rater" placeholder="Rater code (e.g. R1)" aria-label="Rater code">
<label class="muted"><input type="checkbox" id="onlyOpen"> show unrated only</label>
<button class="primary" id="export">Export CSV</button>
<button id="importBtn">Import CSV</button><input type="file" id="importFile" accept=".csv" class="hidden">
<button id="theme" title="Toggle light/dark">&#9680;</button>
</div></div></header>
<div class="wrap">
<details open><summary><b>How to rate</b></summary>
<p>Each clip has two players. <b>Reference</b> is the real speaker in their own language. <b>Generated</b> is a computer voice that tries to sound like that speaker while speaking __LANG__. The sentence it should say is shown below the players.</p>
<ol>
<li><b>Native-like __LANG__?</b> Does the generated clip sound like a native __LANG__ speaker? Answer <b>No</b> if you hear a foreign accent, wrong sounds, or stress or rhythm that a native speaker would not use. Ignore the voice itself; judge only how the __LANG__ sounds.</li>
<li><b>Same speaker?</b> Does the generated clip sound like the same person as the reference (voice, pitch, age, gender)? Ignore the language and the accent here.</li>
</ol>
<p>Rate every clip on your own; do not discuss clips with other raters until everyone has exported. Do not try to guess how a clip was made. Use headphones and a quiet room.</p>
<p class="muted">Answers are saved in this browser as you go. When you finish, type your rater code and click <b>Export CSV</b>, then send the file. Unanswered checks are left blank and are not counted.</p>
</details>
<div id="list"></div>
<p class="muted">Page __CODE__ / __STORE__</p>
</div>
<script>
const ITEMS = __ITEMS__;
const STORE = "__STORE__";
const CHECKS = [["native_like", "1. Native-like __LANG__?"], ["same_speaker", "2. Same speaker as reference?"]];
let S = {};
try { S = JSON.parse(localStorage.getItem(STORE) || "{}"); } catch (e) { S = {}; }
function persist() { try { localStorage.setItem(STORE, JSON.stringify(S)); } catch (e) {} }
function st(rid) { return S[rid] || (S[rid] = { native_like: "", same_speaker: "", notes: "" }); }
function complete(s) { return CHECKS.every(c => s[c[0]] !== ""); }
function el(t, a, kids) { const e = document.createElement(t); Object.assign(e, a || {}); (kids || []).forEach(k => e.append(k)); return e; }
function player(label, src) { return el("div", { className: "pl" }, [el("span", { textContent: label }), el("audio", { controls: true, preload: "none", src: src })]); }
const list = document.getElementById("list");
function build() {
  ITEMS.forEach(it => {
    const card = el("div", { className: "card", id: "c_" + it.rid });
    card.append(el("div", { className: "rid", textContent: it.rid }));
    card.append(el("div", { className: "players" }, [player("Reference (real speaker)", it.ref), player("Generated", it.gen)]));
    card.append(el("div", { className: "tx", textContent: it.text, lang: "__CODE__" }));
    CHECKS.forEach(([k, label]) => {
      const seg = el("span", { className: "seg", role: "group", "aria-label": label });
      [["1", "Yes", "y"], ["0", "No", "n"]].forEach(([v, t, c]) => {
        const b = el("button", { textContent: t, type: "button" }); b.dataset.k = k; b.dataset.v = v; b.classList.add(c);
        b.onclick = () => { const s = st(it.rid); s[k] = s[k] === v ? "" : v; persist(); render(); };
        seg.append(b);
      });
      card.append(el("div", { className: "q" }, [el("span", { className: "lab", textContent: label }), seg]));
    });
    const notes = el("textarea", { placeholder: "Notes (optional): what sounded wrong?" });
    notes.oninput = () => { st(it.rid).notes = notes.value; persist(); };
    card.append(notes); card._notes = notes;
    list.append(card);
  });
}
function render() {
  let done = 0;
  ITEMS.forEach(it => {
    const s = st(it.rid), card = document.getElementById("c_" + it.rid), c = complete(s);
    card.querySelectorAll(".seg button").forEach(b => { const on = s[b.dataset.k] === b.dataset.v; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); });
    if (document.activeElement !== card._notes) card._notes.value = s.notes || "";
    if (c) done++;
    card.classList.toggle("done", c);
    card.classList.toggle("hidden", document.getElementById("onlyOpen").checked && c);
  });
  document.getElementById("prog").textContent = done + " / " + ITEMS.length + " rated";
}
function csvCell(v) { v = String(v ?? ""); return /[",\r\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
document.getElementById("export").onclick = () => {
  const rater = (document.getElementById("rater").value || "").replace(/[^A-Za-z0-9_-]/g, "");
  if (!rater) { document.getElementById("rater").focus(); document.getElementById("prog").textContent = "Type a rater code first"; return; }
  const cols = ["rid", "native_like", "same_speaker", "notes", "rater"];
  const rows = [cols.join(",")].concat(ITEMS.map(it => { const s = st(it.rid); return [it.rid, s.native_like, s.same_speaker, s.notes, rater].map(csvCell).join(","); }));
  const blob = new Blob(["﻿" + rows.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" });
  const a = el("a", { href: URL.createObjectURL(blob), download: "listen___CODE___" + rater + ".csv" }); document.body.append(a); a.click(); a.remove();
};
function parseLine(l) { const out = []; let cur = "", q = false;
  for (let i = 0; i < l.length; i++) { const ch = l[i];
    if (q) { if (ch === '"' && l[i + 1] === '"') { cur += '"'; i++; } else if (ch === '"') q = false; else cur += ch; }
    else if (ch === '"') q = true; else if (ch === ",") { out.push(cur); cur = ""; } else cur += ch; }
  out.push(cur); return out; }
document.getElementById("importBtn").onclick = () => document.getElementById("importFile").click();
document.getElementById("importFile").onchange = e => {
  const f = e.target.files[0]; if (!f) return;
  f.text().then(t => {
    const lines = t.replace(/^﻿/, "").split(/\r?\n/).filter(Boolean), head = parseLine(lines[0]), ix = n => head.indexOf(n);
    lines.slice(1).forEach(l => { const v = parseLine(l), rid = v[ix("rid")]; if (!ITEMS.some(it => it.rid === rid)) return;
      const s = st(rid); ["native_like", "same_speaker", "notes"].forEach(k => { if (ix(k) >= 0) s[k] = v[ix(k)] || ""; }); });
    persist(); render();
  });
};
document.getElementById("onlyOpen").onchange = render;
document.getElementById("theme").onclick = () => { const r = document.documentElement; r.dataset.theme = r.dataset.theme === "dark" ? "light" : "dark"; };
try { document.getElementById("rater").value = localStorage.getItem(STORE + "_rater") || ""; } catch (e) {}
document.getElementById("rater").oninput = e => { try { localStorage.setItem(STORE + "_rater", e.target.value); } catch (x) {} };
build(); render();
</script></body></html>
"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--manifest", required=True, type=Path)
    b.add_argument("--refs", required=True, type=Path)
    b.add_argument("--enr-dir", required=True, type=Path)
    b.add_argument("--arm", action="append", required=True, help="NAME=DIR of generated wavs (repeat)")
    b.add_argument("--langs", nargs="+", default=["hi", "ta", "en"])
    b.add_argument("--sample", action="append", default=[], help="LANG=N items (default: all)")
    b.add_argument("--blocks", action="append", default=[],
                   help="LANG=K: K contiguous rater blocks of whole sentences (default 1)")
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--out", required=True, type=Path)
    s = sub.add_parser("score")
    s.add_argument("--key", required=True, type=Path)
    s.add_argument("--sheets", nargs="+", required=True, type=Path, help="exported listen_<lang>_<rater>.csv files")
    s.add_argument("--seed", type=int, required=True, help="bootstrap seed")
    s.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    build(a) if a.cmd == "build" else score(a)


if __name__ == "__main__":
    main()
