"""Part 2 dev set from open (ungated) Hugging Face datasets.

  scan  : read the cheap columns of every source and print speakers per source
  build : scan, download only the row groups holding candidate clips, write --out

Sources are listed in the config; no dataset terms need accepting. HF_TOKEN is
optional (it only raises rate limits).
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rime.part2_voice.dev_set_open import (  # noqa: E402
    LANGS, build, choose_fetch, fetch_rows, load_config, resolve_revision, scan_source,
)


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def scan_all(config: dict, token: str | None, cache: Path | None = None) -> tuple[dict, dict, dict]:
    """Scan every source. With --scan-cache, reuse a previous scan if it was made
    from the same source definitions and the same pinned revisions."""
    src_of = {s["key"]: s for lang in LANGS for s in config["sources"][lang]}
    sources_sig = json.dumps(config["sources"], sort_keys=True)
    if cache is not None and cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        current = {k: resolve_revision(s, token) for k, s in src_of.items()}
        if saved.get("sources") == sources_sig and saved.get("revisions") == current:
            log(f"reusing scan from {cache}")
            return saved["revisions"], saved["rows_by_lang"], src_of
        log(f"{cache} is stale (sources or revisions changed); rescanning")
    revisions, rows_by_lang, src_of = {}, {}, {}
    for lang in LANGS:
        rows_by_lang[lang] = []
        for src in config["sources"][lang]:
            revisions[src["key"]] = resolve_revision(src, token)
            rows = scan_source(src, revisions[src["key"]], token)
            spk = Counter(r["speaker"] for r in rows)
            log(f"{lang}/{src['key']}: {len(rows)} rows, {len(spk)} speakers @ {revisions[src['key']][:12]}")
            rows_by_lang[lang] += rows
            src_of[src["key"]] = src
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"sources": sources_sig, "revisions": revisions,
                                     "rows_by_lang": rows_by_lang}, ensure_ascii=False), encoding="utf-8")
    return revisions, rows_by_lang, src_of


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("scan", "build"))
    parser.add_argument("--config", type=Path, default=REPO / "configs/part2_voice/dev_set_open_v1.json")
    parser.add_argument("--out", type=Path, help="New output folder for build")
    parser.add_argument("--scan-cache", type=Path, help="JSON file to save / reuse the cheap scan")
    args = parser.parse_args()
    if args.command == "build" and args.out is None:
        parser.error("build needs --out")
    if args.out is not None and args.out.exists():
        parser.error(f"{args.out} already exists; choose a new output folder")
    config = load_config(args.config)
    token = os.environ.get("HF_TOKEN") or None

    revisions, rows_by_lang, src_of = scan_all(config, token, args.scan_cache)
    if args.command == "scan":
        for lang in LANGS:
            spk = Counter((r["speaker"], r["gender"], r["pool_only"]) for r in rows_by_lang[lang])
            print(f"== {lang}")
            for (s, g, pool), n in sorted(spk.items()):
                if not pool:
                    print(f"  {s} [{g}] {n} rows")
            print(f"  + {sum(1 for k in spk if k[2])} pool-only rows")
        return 0

    sentences = json.loads((REPO / config["sentences_from"]).read_text(encoding="utf-8"))["sentences"]
    meta, cache = {}, {}
    for lang in LANGS:
        wanted = choose_fetch(rows_by_lang[lang], config, lang)
        rows = [r for r in rows_by_lang[lang] if r["row_id"] in wanted]
        for key in sorted({r["row_id"].split(":", 1)[0] for r in rows}):
            part = [r for r in rows if r["row_id"].startswith(key + ":")]
            groups = len({(r["file"], r["group"]) for r in part})
            log(f"{lang}/{key}: fetching {len(part)} clips from {groups} row groups")
            cache.update(fetch_rows(src_of[key], revisions[key], part, config["sample_rate"], token))
        meta[lang] = [dict(r, seconds=cache[r["row_id"]][1], rms=float(np.sqrt(np.mean(cache[r["row_id"]][0] ** 2))))
                      for r in rows if r["row_id"] in cache]

    def loader(lang, wanted):
        return {rid: cache[rid][0] for rid in wanted if rid in cache}

    try:
        report = build(config, sentences, meta, loader, args.out, revisions)
    except ValueError as exc:
        log(str(exc))
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
