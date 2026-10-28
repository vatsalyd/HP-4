"""Package only selected precision-review clips for offline native listening."""
import argparse
import json
import zipfile
from pathlib import Path

from rime_dev import read_csv, sha256_file


def review_page(rows, reviewer, key):
    data = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
    page = '''<!doctype html><meta charset="utf-8"><title>Maithili precision review</title>
<style>body{font:17px system-ui;margin:24px;color:#17212b}header{position:sticky;top:0;background:white;padding:12px 0;border-bottom:2px solid #ddd}button{padding:10px;font:inherit}table{width:100%;border-collapse:collapse}th,td{padding:12px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}select,textarea{font:inherit;padding:6px}small{display:block;font-size:10px;overflow-wrap:anywhere;max-width:180px}audio{width:230px}textarea{width:140px}</style>
<header><h1>Maithili baseline precision</h1><button id="download">Download completed reviewer CSV</button> <span id="progress"></span></header>
<p>Listen to each clip. Select Yes or No for all three checks. Correct means: clean audio, exactly matching spoken words, and a Maithili sentence rather than Hindi. Accepted spellings and Hindi/English words inside otherwise valid Maithili speech are allowed. Notes are optional.</p>
<p>Extract the whole ZIP before opening this page. Answers are saved in this browser when supported; download the CSV periodically. Blank answers remain blank. This is a development spot-check, not the official seeded test.</p>
<table><thead><tr><th>Pair / transcript</th><th>Audio</th><th>Clean audio?</th><th>Words match?</th><th>Maithili?</th><th>Notes</th></tr></thead><tbody id="rows"></tbody></table>
<script>
const rows = __ROWS__;
const fields = Object.keys(rows[0]);
const checks = ['audio_clean','words_match','language_maithili'];
const storageKey = __KEY__;
let saved = {};
try { saved = JSON.parse(localStorage.getItem(storageKey) || '{}'); } catch (_) {}
function update() {
 document.getElementById('progress').textContent = rows.filter(r=>checks.every(k=>r[k]==='1'||r[k]==='0')).length + '/' + rows.length + ' pairs completed';
 try { localStorage.setItem(storageKey, JSON.stringify(Object.fromEntries(rows.map(r=>[r.pair_id,Object.fromEntries([...checks,'notes'].map(k=>[k,r[k]]))])))); } catch (_) {}
}
for (const row of rows) {
 for (const key of [...checks,'notes']) if (saved[row.pair_id] && key in saved[row.pair_id]) row[key]=saved[row.pair_id][key];
 const tr=document.createElement('tr');
 const text=document.createElement('td'); text.textContent=row.transcript;
 const id=document.createElement('small'); id.textContent=row.pair_id; text.appendChild(id); tr.appendChild(text);
 const cell=document.createElement('td'); const audio=document.createElement('audio'); audio.controls=true; audio.preload='none'; audio.src=row.audio_path; cell.appendChild(audio); tr.appendChild(cell);
 for (const key of checks) {
  const td=document.createElement('td'), select=document.createElement('select');
  for (const [value,label] of [['','Choose'],['1','Yes'],['0','No']]) {const option=document.createElement('option');option.value=value;option.textContent=label;select.appendChild(option);}
  const previous=String(row[key]||'').toLowerCase(); select.value=['yes','y','true','1'].includes(previous)?'1':['no','n','false','0'].includes(previous)?'0':'';
  row[key]=select.value; select.onchange=()=>{row[key]=select.value;update();}; td.appendChild(select);tr.appendChild(td);
 }
 const td=document.createElement('td'), notes=document.createElement('textarea'); notes.value=row.notes||'';notes.oninput=()=>{row.notes=notes.value;update();};td.appendChild(notes);tr.appendChild(td);
 document.getElementById('rows').appendChild(tr);
}
document.getElementById('download').onclick=()=>{
 const escape=value=>'"'+String(value??'').replace(/"/g,'""')+'"';
 const csv=[fields.map(escape).join(','),...rows.map(r=>fields.map(k=>escape(r[k])).join(','))].join('\\r\\n')+'\\r\\n';
 const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
 const a=document.createElement('a');a.href=url;a.download=__FILENAME__;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
update();
</script>'''
    return (page.replace("__KEY__", json.dumps(key))
            .replace("__FILENAME__", json.dumps(f"reviewer_{reviewer}.csv"))
            .replace("__ROWS__", data))


def export_review(baseline_dir, output, review_name="dev_review"):
    root, output = Path(baseline_dir).resolve(), Path(output).resolve()
    if review_name not in ("dev_review", "pair_review"):
        raise ValueError("Choose the existing dev_review or pair_review directory")
    review = root / review_name
    manifest = root / "baseline_pipeline_manifest.csv"
    selection = json.loads((review / "selection.json").read_text(encoding="utf-8"))
    if sha256_file(manifest) != selection["manifest_sha256"]:
        raise ValueError("The source manifest changed after review selection")
    by_id = {r["pair_id"]: r for r in read_csv(manifest)}
    ids = selection["pair_ids"]
    if len(ids) != len(set(ids)) or selection["count"] != len(ids):
        raise ValueError("Invalid review selection")
    audio_files = []
    for pair in ids:
        row = by_id[pair]
        audio = (root / row["audio_path"]).resolve()
        if not audio.is_relative_to(root) or sha256_file(audio) != row["audio_sha256"]:
            raise ValueError("A selected source recording is missing or changed")
        audio_files.append((audio, row["audio_path"]))
    reviewers = selection.get("reviewers", ["A", "B"])
    if not reviewers or any(r not in ("A", "B") for r in reviewers):
        raise ValueError("Invalid reviewer names")
    sheets = {}
    for reviewer in reviewers:
        sheet = read_csv(review / f"reviewer_{reviewer}.csv")
        if {r["pair_id"] for r in sheet} != set(ids) or len(sheet) != len(ids):
            raise ValueError("Review CSV does not match its selection")
        for row in sheet:
            if row["transcript"] != by_id[row["pair_id"]]["transcript"] or row["audio_path"] != by_id[row["pair_id"]]["audio_path"]:
                raise ValueError("Review CSV reference fields changed")
        sheets[reviewer] = sheet
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_STORED) as archive:
        archive.write(review / "selection.json", f"{review_name}/selection.json")
        for reviewer, sheet in sheets.items():
            key = f"rime_precision_{sha256_file(review / 'selection.json')}_{reviewer}"
            archive.writestr("review.html" if reviewer == "A" else "review_B.html", review_page(sheet, reviewer, key))
            archive.write(review / f"reviewer_{reviewer}.csv", f"{review_name}/reviewer_{reviewer}.csv")
        for source, relative in audio_files:
            archive.write(source, relative)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--review-name", default="dev_review")
    args = p.parse_args()
    print(export_review(args.baseline_dir, args.output, args.review_name))


if __name__ == "__main__":
    main()
