"""
parallel_generate.py - step 1 of make_labeller_v4.sh split over several Ollama servers / workers.

generate_messy_diverse_v4_fast.py is unchanged; this runs one copy per shard (language x sector x part), each with
its own seed, output file and Ollama server (round-robin over --ollama-urls), then merges the shards:

  * deterministic order: language, sector (generator order), part, line;
  * exact duplicates across shards dropped (same normalisation as the generator: lowercase, non-word -> space);
  * any reply equal to a contributed Part 3 test reply dropped (held-out material must not enter training);
  * ids renumbered per sector as ``{lang}_{sector}_{n:06d}`` (the generator's own id format) and the shard row kept
    in ``gen_shard`` / ``gen_id``;
  * a manifest (``data/messy_v5_manifest.json``) with model, Ollama digest, seeds, shard counts and file sha256.

Every shard resumes from its own file, so an interrupted run continues where it stopped.

    python -m rime.part3_reader.labeller.parallel_generate --records 10000 --parts 2 \
        --ollama-urls http://localhost:11434,http://localhost:11435
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from rime.part3_reader.labeller import work_dir
from rime.part3_reader.labeller.generate_messy_diverse_v4_fast import SECTORS

LANGS = ("hi", "ta")
GENERATOR = "rime.part3_reader.labeller.generate_messy_diverse_v4_fast"


def norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def text_hash(text: str) -> str:
    return hashlib.md5(norm(text).encode()).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def plan_shards(langs, records_per_lang: int, parts: int, seed: int, urls: list[str], shard_dir: Path) -> list[dict]:
    """One shard per (lang, sector, part). Records are split evenly; the remainder goes to the first shards."""
    if records_per_lang < 1 or parts < 1 or not urls:
        raise ValueError("records_per_lang, parts and urls must be positive")
    shards, n = [], 0
    for li, lang in enumerate(langs):
        total = len(SECTORS) * parts
        base, extra = divmod(records_per_lang, total)
        for si, sector in enumerate(SECTORS):
            for part in range(parts):
                k = si * parts + part
                count = base + (1 if k < extra else 0)
                if count == 0:
                    continue
                name = f"{lang}_{sector.lower()}_p{part}"
                shards.append({"name": name, "lang": lang, "sector": sector, "part": part, "records": count,
                               "seed": seed + 1000 * li + 10 * si + part, "url": urls[n % len(urls)],
                               "out": str(shard_dir / f"messy_{name}.jsonl")})
                n += 1
    return shards


def shard_command(shard: dict, model: str, python: str = sys.executable) -> list[str]:
    out_flag = "--out-hi" if shard["lang"] == "hi" else "--out-ta"
    return [python, "-B", "-m", GENERATOR, "--lang", shard["lang"], "--sector", shard["sector"],
            "--records", str(shard["records"]), "--seed", str(shard["seed"]), "--model", model, out_flag, shard["out"]]


def count_lines(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def run_shards(shards: list[dict], model: str, max_procs: int, log_dir: Path) -> list[str]:
    """Run the pending shards, at most max_procs at a time. Returns the names of shards that failed."""
    log_dir.mkdir(parents=True, exist_ok=True)
    pending = [s for s in shards if count_lines(s["out"]) < s["records"]]
    running: list[tuple[dict, subprocess.Popen, object]] = []
    failed = []
    while pending or running:
        while pending and len(running) < max_procs:
            s = pending.pop(0)
            env = dict(os.environ, OLLAMA_URL=s["url"], PYTHONDONTWRITEBYTECODE="1")
            log = open(log_dir / f"{s['name']}.log", "a", encoding="utf-8")
            running.append((s, subprocess.Popen(shard_command(s, model), env=env, stdout=log, stderr=subprocess.STDOUT), log))
            print(f"[start] {s['name']} -> {s['url']} ({count_lines(s['out'])}/{s['records']})", flush=True)
        time.sleep(5)
        still = []
        for s, p, log in running:
            if p.poll() is None:
                still.append((s, p, log)); continue
            log.close()
            have = count_lines(s["out"])
            ok = p.returncode == 0 and have >= s["records"]
            print(f"[{'done' if ok else 'FAIL'}] {s['name']} rc={p.returncode} rows={have}/{s['records']}", flush=True)
            if not ok:
                failed.append(s["name"])
        running = still
    return failed


def load_contributed_hashes(paths) -> set[str]:
    """Normalised hashes of the contributed Part 3 test replies (CSV with a ``text`` column)."""
    out = set()
    for p in paths:
        if p and os.path.exists(p):
            with open(p, encoding="utf-8", newline="") as f:
                out.update(text_hash(r["text"]) for r in csv.DictReader(f) if r.get("text"))
    return out


def merge(shards: list[dict], out_path: Path, blocked: set[str]) -> dict:
    """Merge one language's shards in plan order. Returns counts for the manifest."""
    seen, rows, dup, held_out = set(), [], 0, 0
    per_sector: dict[str, int] = {}
    for s in shards:
        if not os.path.exists(s["out"]):
            continue
        with open(s["out"], encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                h = text_hash(r["text"])
                if h in blocked:
                    held_out += 1; continue
                if h in seen:
                    dup += 1; continue
                seen.add(h)
                k = per_sector.get(s["sector"], 0); per_sector[s["sector"]] = k + 1
                r["gen_id"], r["gen_shard"] = r["id"], s["name"]
                r["id"] = f"{r['lang']}_{s['sector'].lower()}_{k:06d}"
                rows.append(r)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out_path)
    return {"rows": len(rows), "cross_shard_duplicates_dropped": dup, "contributed_matches_dropped": held_out,
            "per_sector": per_sector, "sha256": sha256(out_path)}


def ollama_digest(url: str, model: str) -> str | None:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=10) as r:
            for m in json.loads(r.read()).get("models", []):
                if m.get("name") == model or m.get("model") == model:
                    return m.get("digest")
    except Exception:
        return None
    return None


def main(argv=None) -> int:
    wd = Path(work_dir())
    repo = Path(__file__).resolve().parents[4]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=["hi", "ta", "both"], default="both")
    ap.add_argument("--records", type=int, required=True, help="accepted replies per language")
    ap.add_argument("--parts", type=int, default=1, help="shards per (language, sector)")
    ap.add_argument("--ollama-urls", default=os.environ.get("OLLAMA_URLS", "http://localhost:11434"))
    ap.add_argument("--max-procs", type=int, default=0, help="concurrent shards (default: all)")
    ap.add_argument("--model", default="qwen3:14b")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard-dir", default=str(wd / "data" / "shards"))
    ap.add_argument("--out-hi", default=str(wd / "data" / "messy_hi_v5.jsonl"))
    ap.add_argument("--out-ta", default=str(wd / "data" / "messy_ta_v5.jsonl"))
    ap.add_argument("--contributed", default=",".join(str(repo / f"contributed/part_3/inputs/replies_{l}.csv") for l in LANGS))
    ap.add_argument("--merge-only", action="store_true")
    a = ap.parse_args(argv)

    langs = LANGS if a.lang == "both" else (a.lang,)
    urls = [u.strip() for u in a.ollama_urls.split(",") if u.strip()]
    shards = plan_shards(langs, a.records, a.parts, a.seed, urls, Path(a.shard_dir))
    failed = [] if a.merge_only else run_shards(shards, a.model, a.max_procs or len(shards), Path(a.shard_dir) / "logs")
    blocked = load_contributed_hashes(a.contributed.split(","))
    manifest = {"step": "1 messy replies (parallel)", "generator": GENERATOR, "model": a.model,
                "ollama_digest": ollama_digest(urls[0], a.model), "ollama_urls": urls, "seed": a.seed,
                "records_per_lang": a.records, "parts": a.parts, "contributed_hashes_blocked": len(blocked),
                "shards": [dict(s, rows=count_lines(s["out"])) for s in shards], "failed_shards": failed, "outputs": {}}
    for lang in langs:
        out = Path(a.out_hi if lang == "hi" else a.out_ta)
        manifest["outputs"][lang] = dict(path=str(out), **merge([s for s in shards if s["lang"] == lang], out, blocked))
    man_path = Path(a.out_hi).parent / "messy_v5_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v["rows"] for k, v in manifest["outputs"].items()}), "->", man_path)
    if failed:
        print(f"FAILED shards: {failed} (re-run the same command to resume)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
