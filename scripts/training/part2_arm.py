#!/usr/bin/env python3
"""Data and config steps for a Part 2 LoRA arm (configs/part2_voice/arm_<X>.json); the GPU steps are OmniVoice's own
tools, called by scripts/reproduce/part2_arm.sh. Recipe = the team's 37 h LoRA run (configs/part2_voice/
omnivoice_lora_train_v100.json), with the arm's init model, data mix and overrides.

  en-jsonl       quality-gated English manifest -> train.jsonl + dev.jsonl (dev = whole held-out speakers)
  filter-tokens  keep only the listed ids of an existing token set (data.lst), optionally a seeded subset
  configs        effective train_config.json + data_config.json for the arm
  pick           best checkpoint from score_checkpoints.py output (lowest mean fixed-seed dev loss)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def expand(p: str) -> Path:
    return Path(os.path.expanduser(p))


def rank(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def english_split(rows: list[dict], pool: Path, dev_clips: int, seed: int) -> tuple[list[dict], list[dict]]:
    """OmniVoice JSONL rows (id, audio_path, text, language_id). Dev = whole speakers, taken in seeded order until
    it has >= dev_clips clips, so no dev speaker is in train. Most Vaani English clips have speaker_id "NA"; those
    are grouped by state + district + gender (a speaker records from one place), so a speaker cannot straddle the
    split. A group bigger than 2 x dev_clips is never put in dev."""
    def group(r):
        if r["speaker_id"] not in ("", "NA"):
            return r["speaker_id"]
        return "NA:" + ":".join(r.get(k, "") for k in ("state", "district", "gender"))

    by_spk: dict[str, list[dict]] = {}
    for r in rows:
        if not r["text"].strip():
            raise ValueError(f"empty text: {r['source_id']}")
        by_spk.setdefault(group(r), []).append(r)
    dev_spk, n = set(), 0
    for spk in sorted(by_spk, key=lambda s: rank(seed, s)):
        if n >= dev_clips:
            break
        if len(by_spk[spk]) <= 2 * dev_clips:
            dev_spk.add(spk)
            n += len(by_spk[spk])
    if len(dev_spk) == len(by_spk):
        raise ValueError("dev would take every speaker; lower dev_clips")
    if not dev_clips <= n <= 3 * dev_clips:
        raise ValueError(f"dev has {n} clips for dev_clips={dev_clips}; speaker groups too coarse")

    def line(r):
        seg = pool / "segments" / f"{r['source_id']}__seg_0.wav"
        return dict(id=r["source_id"], audio_path=str(seg), text=r["text"].strip(), language_id="en")

    train = [line(r) for r in rows if group(r) not in dev_spk]
    dev = [line(r) for r in rows if group(r) in dev_spk]
    return train, dev


def filter_shards(data_lst: Path, keep: set[str] | dict[str, str] | None, max_items: int | None, seed: int, out: Path,
                  min_found: float = 0.95) -> dict:
    """Copy the samples whose id is in `keep` (all if None), at most `max_items` in seeded order, into new
    tar + jsonl shards under `out`, and write out/data.lst. `keep` may map id -> text: an id missing from the token
    set is then matched by its text when exactly one token sample has that text. Stops if fewer than min_found
    of `keep` are matched."""
    def local(p: str) -> str:
        # a token set copied from another server keeps that server's absolute paths; the files sit in the same
        # <data.lst dir>/<audios|txts>/<shard> layout, so look there and stop if neither exists
        if Path(p).exists():
            return p
        q = data_lst.parent / Path(p).parent.name / Path(p).name
        if not q.exists():
            raise ValueError(f"{p} not found, nor {q}")
        return str(q)

    shards = [[local(tp), local(jp), *rest] for tp, jp, *rest in
              (line.split() for line in data_lst.read_text(encoding="utf-8").splitlines() if line.strip())]
    meta = {}
    for tar_path, jsonl_path, *_ in shards:
        for ln in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                meta[json.loads(ln)["id"]] = (tar_path, ln)
    by_id = by_text = 0
    if keep is None:
        ids = sorted(meta)
    else:
        keep = keep if isinstance(keep, dict) else dict.fromkeys(keep, "")
        texts: dict[str, list[str]] = {}
        for i, (_, ln) in meta.items():
            texts.setdefault(json.loads(ln)["text"].strip(), []).append(i)
        found = set()
        for i, txt in keep.items():
            if i in meta:
                found.add(i); by_id += 1  # noqa: E702
            elif txt.strip() and len(texts.get(txt.strip(), [])) == 1:
                found.add(texts[txt.strip()][0]); by_text += 1  # noqa: E702
        ids = sorted(found)
        if by_id + by_text < min_found * len(keep):
            raise ValueError(f"only {by_id} + {by_text} (by text) of {len(keep)} ids found in {data_lst}; "
                             "wrong id column or token set?")
    ids = sorted(ids, key=lambda i: rank(seed, i))[:max_items] if max_items else ids
    chosen = set(ids)
    if (out / "data.lst").exists():
        raise FileExistsError(f"{out}/data.lst exists; use a new folder")
    (out / "audios").mkdir(parents=True, exist_ok=True)
    (out / "txts").mkdir(parents=True, exist_ok=True)
    lst, total = [], 0
    for k, (tar_path, jsonl_path, n, dur) in enumerate(shards):
        lines = [ln for ln in Path(jsonl_path).read_text(encoding="utf-8").splitlines()
                 if ln.strip() and json.loads(ln)["id"] in chosen]
        if not lines:
            continue
        want = {json.loads(ln)["id"] for ln in lines}
        t_out, j_out = out / "audios" / f"shard-{k:06d}.tar", out / "txts" / f"shard-{k:06d}.jsonl"
        got = set()
        with tarfile.open(tar_path) as src, tarfile.open(t_out, "w") as dst:
            for m in src.getmembers():
                key = m.name.split(".", 1)[0]
                if key in want:
                    dst.addfile(m, src.extractfile(m))
                    got.add(key)
        if got != want:
            raise ValueError(f"{tar_path}: {len(want - got)} ids in the jsonl have no tar member")
        j_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        # shortcut: shard duration scaled by the kept share; per-sample durations are not in the jsonl
        lst.append(f"{t_out.resolve()} {j_out.resolve()} {len(lines)} {float(dur) * len(lines) / int(n):.3f}")
        total += len(lines)
    (out / "data.lst").write_text("\n".join(lst) + "\n", encoding="utf-8")
    return dict(kept=total, shards=len(lst), requested=None if keep is None else len(keep), matched_by_id=by_id,
                matched_by_text=by_text)


def effective_configs(arm: dict, base_train: dict, paths: dict[str, Path]) -> tuple[dict, dict]:
    """Train config = the base recipe + the arm's init model and overrides; data config = the arm's mix."""
    unknown = set(arm["train_overrides"]) - set(base_train)
    if unknown:
        raise ValueError(f"overrides not in the base recipe: {sorted(unknown)}")
    train = dict(base_train, **arm["train_overrides"], init_from_checkpoint=str(expand(arm["init_model"])))
    data = {"train": [], "dev": []}
    for name, src in arm["data"].items():
        data["train"].append(dict(language_id=src["language_id"], manifest_path=[str(paths[f"{name}_train"])],
                                  repeat=src.get("repeat", 1)))
        data["dev"].append(dict(language_id=src["language_id"], manifest_path=[str(paths[f"{name}_dev"])], repeat=1))
    return train, data


def pick_best(rows: list[dict]) -> dict:
    """Lowest mean dev loss over seeds among checkpoints (the 'init' row is the reference, never picked)."""
    by: dict[str, list[float]] = {}
    for r in rows:
        by.setdefault(r["checkpoint"], []).append(float(r["dev_loss"]))
    cands = {k: sum(v) / len(v) for k, v in by.items() if k != "init"}
    if not cands:
        raise ValueError("no checkpoint scored")
    best = min(cands, key=lambda k: (cands[k], k))
    init = sum(by["init"]) / len(by["init"]) if "init" in by else None
    return dict(checkpoint=best, mean_dev_loss=round(cands[best], 6), init_mean_dev_loss=init and round(init, 6),
                all={k: round(v, 6) for k, v in sorted(cands.items())})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("en-jsonl", "filter-tokens", "configs", "pick"))
    ap.add_argument("--arm", required=True, type=Path, help="configs/part2_voice/arm_<X>.json")
    ap.add_argument("--source", help="filter-tokens: data source name in the arm config (e.g. mai)")
    ap.add_argument("--split", choices=("train", "dev"), default="train")
    a = ap.parse_args(argv)
    arm = json.loads(a.arm.read_text(encoding="utf-8"))
    d = expand(arm["arm_dir"])
    d.mkdir(parents=True, exist_ok=True)
    if a.step == "en-jsonl":
        en = arm["data"]["en"]
        pool = expand(en["pool_dir"])
        district = {r["source_id"]: r["district"] for r in read_csv(pool / "items.csv")}
        rows = [dict(r, district=district[r["source_id"]])
                for r in read_csv(pool / "quality_gated" / "manifest_quality_gated.csv")]
        train, dev = english_split(rows, pool, en["dev_clips"], arm["seed"])
        for name, part in (("train", train), ("dev", dev)):
            p = d / "data" / f"en_{name}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(jsonl(part), encoding="utf-8")
            print(f"en {name}: {len(part)} clips -> {p}")
    elif a.step == "filter-tokens":
        src = arm["data"][a.source][a.split]
        keep = None
        if src.get("keep_manifest"):
            keep = {src.get("keep_id_prefix", "") + r[src["keep_id_col"]]: (r["text"] if src.get("text_fallback") else "")
                    for r in read_csv(expand(src["keep_manifest"]))}
        out = d / "tokens" / f"{a.source}_{a.split}"
        try:
            r = filter_shards(expand(src["data_lst"]), keep, src.get("max_items"), arm["seed"], out)
        except (ValueError, FileExistsError) as e:
            sys.exit(f"STOP: {e}")
        print(f"{a.source} {a.split}: {r}")
    elif a.step == "configs":
        base = json.loads((ROOT / arm["base_train_config"]).read_text(encoding="utf-8"))
        paths = {f"{n}_{s}": d / "tokens" / f"{n}_{s}" / "data.lst" for n in arm["data"] for s in ("train", "dev")}
        missing = [str(p) for p in paths.values() if not p.exists()]
        if missing:
            sys.exit(f"STOP: token sets missing: {missing}")
        train, data = effective_configs(arm, base, paths)
        (d / "train_config.json").write_text(json.dumps(train, indent=1), encoding="utf-8")
        (d / "data_config.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
        print(f"configs -> {d}/train_config.json, data_config.json")
    else:
        best = pick_best(read_csv(d / "eval" / "devloss_fixed_seed.csv"))
        (d / "eval" / "best.json").write_text(json.dumps(best, indent=1), encoding="utf-8")
        print(json.dumps(best, indent=1))
    print("ARM_STEP_DONE", a.step)


if __name__ == "__main__":
    main()
