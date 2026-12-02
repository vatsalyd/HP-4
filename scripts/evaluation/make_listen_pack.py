#!/usr/bin/env python3
"""Blind listening pack: for every item of a probe manifest, the enrollment clip plus each system's output under a
shuffled letter, so the listener cannot tell which arm made which clip. The letter -> system map goes to key.csv
(open it only after rating).

  python3 -B scripts/evaluation/make_listen_pack.py --manifest ~/omnivoice_probe_runs/mai_last20/devtest_manifest.csv \
      --enr-dir ~/HP-4/part2_devopen/part2_dev_open_v1 --system A=~/arms/A/eval_mai/out ... --out ~/listen_pack_abc

Each --system NAME=DIR needs DIR/<mode>/<item_id with / as __>.wav for every mode (default raw, native_shrink).
Writes <out>/NN_0_enrollment.wav, <out>/NN_<letter>.wav, sentences.csv (NN, item, text), key.csv and ratings.csv
(blank: NN, letter, sounds_maithili, same_speaker, natural_pace, notes). Stops if any clip is missing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import string
import sys
from pathlib import Path


def letters_for(seed: int, item: str, systems: list[str]) -> dict[str, str]:
    """system -> letter, a seeded shuffle per item."""
    order = sorted(systems, key=lambda s: hashlib.sha256(f"{seed}|{item}|{s}".encode()).hexdigest())
    return {s: string.ascii_lowercase[i] for i, s in enumerate(order)}


def one_per_sentence(items: list[dict]) -> list[dict]:
    """Each sentence once, speakers in rotation (sentence k -> k-th of the speakers who have it, cycling), so every
    speaker appears and no sentence is lost when a speaker lacks it (e.g. no same-language targets)."""
    by = {tuple(i["item_id"].split("/")): i for i in items}
    have: dict[str, list[str]] = {}
    for spk, s in sorted(by):
        have.setdefault(s, []).append(spk)
    return [by[(have[s][k % len(have[s])], s)] for k, s in enumerate(sorted(have))]


def html_page(sents: list[dict], letters: dict[str, list[str]], lang: str = "Maithili") -> str:
    """Self-contained rating page for the pack folder (open index.html; clips load from the same folder). Holds no
    system names. Autosaves in the browser; 'Download ratings' writes ratings_filled.csv."""
    import html
    import json
    blocks = []
    for s in sents:
        nn = s["nn"]
        clips = "".join(
            f'<div class="clip"><b>{L}</b><audio controls preload="none" src="{nn}_{L}.wav"></audio>'
            + "".join(f'<label><input type="checkbox" data-k="{nn}|{L}|{q}">{t}</label>' for q, t in
                      (("sounds_maithili", f"sounds {lang}"), ("same_speaker", "same speaker"),
                       ("natural_pace", "natural pace")))
            + f'<input class="note" placeholder="note" data-k="{nn}|{L}|notes"></div>' for L in letters[nn])
        prefer = "".join(f'<label><input type="radio" name="p{nn}" value="{v}" data-k="{nn}|pref">{v}</label>'
                         for v in [*letters[nn], "same"])
        blocks.append(f'<section><h2>{nn}</h2><p class="txt">{html.escape(s["text"])}</p>'
                      f'<div class="clip"><b>voice</b><audio controls preload="none" src="{nn}_0_enrollment.wav"></audio></div>'
                      f'{clips}<div class="pref">More natural {lang}: {prefer}</div></section>')
    return """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>""" + lang + """ Listening Round</title><style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a66;--card:#fff;--line:#e3e0d8;--acc:#2f5d8a}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--muted:#a3a19a;--card:#1f1f1d;--line:#33322f;--acc:#8db4dc}}
body{background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif;margin:0;padding:16px}
main{max-width:760px;margin:auto}section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:14px 0}
h1{font-size:1.4rem}h2{font-size:1rem;color:var(--muted);margin:0}.txt{font-size:1.15rem}
.clip{display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:8px 0;border-top:1px solid var(--line)}
.clip b{width:3.2em}audio{height:34px;max-width:100%}label{white-space:nowrap}.note{flex:1;min-width:120px;padding:4px;
background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:6px}.pref{padding-top:8px;border-top:1px solid var(--line)}
.pref label{margin-left:12px}button{background:var(--acc);color:#fff;border:0;border-radius:8px;padding:10px 16px;font-size:1rem}
.help{color:var(--muted)}</style></head><body><main>
<h1>""" + lang + """ listening round</h1><p class="help">Each sentence has the real voice and two generated clips (a, b) of that
voice reading the text. Tick a box when it is true: <b>sounds """ + lang + """</b> (natural """ + lang + """ pronunciation),
<b>same speaker</b> (sounds like the real voice), <b>natural pace</b> (not rushed or dragged). Then pick the more
natural one. Order is random. Your answers stay in this browser; press <b>Download ratings</b> at the end and send the file back.</p>
""" + "".join(blocks) + """<p><button id="dl">Download ratings</button> <span id="st" class="help"></span></p></main><script>
const KEY=""" + json.dumps("round_" + lang) + """;let s={};try{s=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
const els=[...document.querySelectorAll("[data-k]")];
els.forEach(e=>{const k=e.dataset.k;if(e.type==="checkbox")e.checked=s[k]===1;else if(e.type==="radio")e.checked=s[k]===e.value;else e.value=s[k]||"";
e.addEventListener("input",()=>{s[k]=e.type==="checkbox"?(e.checked?1:0):e.value;try{localStorage.setItem(KEY,JSON.stringify(s))}catch(x){}})});
const LET=""" + json.dumps(letters) + """;const Q=["sounds_maithili","same_speaker","natural_pace"];
const q=v=>'"'+String(v??"").replace(/"/g,'""')+'"';
document.getElementById("dl").onclick=()=>{let rows=["nn,letter,sounds_maithili,same_speaker,natural_pace,notes,preferred"];
for(const nn in LET)for(const L of LET[nn])rows.push([nn,L,...Q.map(x=>s[nn+"|"+L+"|"+x]??0),q(s[nn+"|"+L+"|notes"]),s[nn+"|pref"]||""].join(","));
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\\ufeff"+rows.join("\\n")],{type:"text/csv"}));
a.download="ratings_filled.csv";a.click();document.getElementById("st").textContent="Saved ratings_filled.csv"};
</script></body></html>"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--enr-dir", required=True, type=Path)
    ap.add_argument("--system", required=True, action="append", help="NAME=DIR, repeat per arm")
    ap.add_argument("--modes", nargs="+", default=["raw", "native_shrink"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--language-label", default="Maithili", help="language named on the rating page")
    ap.add_argument("--one-per-sentence", action="store_true", help="each sentence once, speakers in rotation")
    a = ap.parse_args(argv)
    arms = dict(s.split("=", 1) for s in a.system)
    arms = {k: Path(os.path.expanduser(v)) for k, v in arms.items()}
    with open(a.manifest, encoding="utf-8-sig", newline="") as f:
        items = list(csv.DictReader(f))
    if a.one_per_sentence:
        items = one_per_sentence(items)
    systems = [f"{arm}_{mode}" for arm in arms for mode in a.modes]
    if len(systems) > 26:
        sys.exit("STOP: too many systems for single letters")
    src = {}
    for it in items:
        name = it["item_id"].replace("/", "__") + ".wav"
        for arm, d in arms.items():
            for mode in a.modes:
                src[(it["item_id"], f"{arm}_{mode}")] = d / mode / name
    missing = [str(p) for p in src.values() if not p.is_file()]
    missing += [str(a.enr_dir / it["enrollment_path"]) for it in items if not (a.enr_dir / it["enrollment_path"]).is_file()]
    if missing:
        sys.exit(f"STOP: {len(missing)} clips missing, first {missing[0]}")
    if a.out.exists():
        sys.exit(f"STOP: {a.out} exists; use a new --out")
    a.out.mkdir(parents=True)
    key, sents, ratings = [], [], []
    for n, it in enumerate(items, 1):
        nn = f"{n:02d}"
        shutil.copy2(a.enr_dir / it["enrollment_path"], a.out / f"{nn}_0_enrollment.wav")
        sents.append(dict(nn=nn, item_id=it["item_id"], text=it["text"]))
        for s, letter in sorted(letters_for(a.seed, it["item_id"], systems).items(), key=lambda x: x[1]):
            shutil.copy2(src[(it["item_id"], s)], a.out / f"{nn}_{letter}.wav")
            arm, mode = s.split("_", 1)
            key.append(dict(nn=nn, letter=letter, arm=arm, mode=mode, item_id=it["item_id"]))
            ratings.append(dict(nn=nn, letter=letter, sounds_maithili="", same_speaker="", natural_pace="", notes=""))
    for name, rows in (("sentences.csv", sents), ("key.csv", key), ("ratings.csv", ratings)):
        with open(a.out / name, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    letters: dict[str, list[str]] = {}
    for k in key:
        letters.setdefault(k["nn"], []).append(k["letter"])
    (a.out / "index.html").write_text(html_page(sents, letters, a.language_label), encoding="utf-8")
    print(f"LISTEN_PACK_DONE {len(items)} items x {len(systems)} systems -> {a.out}")


if __name__ == "__main__":
    main()
