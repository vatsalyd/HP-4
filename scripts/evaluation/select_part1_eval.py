#!/usr/bin/env python3
"""Official Appendix A selection for Part 1 evaluation (team 9984).

Subcommands:
  pairs  Select 200 pairs from pipeline_manifest.csv (`part1_pipeline_pairs`) and
         200 pairs from baseline_pipeline_manifest.csv (`part1_baseline_pairs`),
         keeping original fields and pipeline identity.
  voice  Select 30 held-out sentences (`part1_sentences`) and 1 pooled Part 2
         speaker (`part1_speaker`), and write `sentences.csv` for
         `scripts/evaluation/build_probe_items.py`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.common.protocol import pooled_id, select  # noqa: E402

DEFAULT_PIPELINE = ROOT / "submission/endterm/part1/pipeline_manifest.csv"
DEFAULT_BASELINE = ROOT / "submission/endterm/part1/baseline_pipeline_manifest.csv"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader), list(reader.fieldnames or [])


def _write_csv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def select_manifest_pairs(
    rows: list[dict[str, str]],
    id_col: str,
    selection_name: str,
    seed: int,
    m: int = 200,
) -> list[dict[str, str]]:
    """Select `m` rows deterministically by `id_col` via Clarified PS Appendix A."""
    if not rows:
        return []
    if id_col not in rows[0]:
        raise ValueError(f"missing ID column {id_col!r}")
    by_id: dict[str, dict[str, str]] = {}
    for row in rows:
        item_id = row[id_col]
        if not item_id:
            raise ValueError(f"empty {id_col!r} value in manifest")
        if item_id in by_id:
            raise ValueError(f"duplicate {id_col!r}: {item_id}")
        by_id[item_id] = row
    chosen_ids = select(seed, selection_name, list(by_id.keys()), m)
    return [by_id[item_id] for item_id in chosen_ids]


def run_pairs(
    seed: int,
    pipeline_path: Path,
    baseline_path: Path,
    out_dir: Path,
    count: int = 200,
) -> dict:
    """Select 200+200 pairs from the two frozen manifests and write outputs + receipt."""
    pipe_rows, pipe_cols = _read_csv(pipeline_path)
    base_rows, base_cols = _read_csv(baseline_path)
    pipe_id_col = "pair_id" if "pair_id" in pipe_cols else "segment_id"
    base_id_col = "pair_id" if "pair_id" in base_cols else "segment_id"

    picked_pipe = select_manifest_pairs(pipe_rows, pipe_id_col, "part1_pipeline_pairs", seed, count)
    picked_base = select_manifest_pairs(base_rows, base_id_col, "part1_baseline_pairs", seed, count)

    _write_csv(out_dir / "selected_pipeline_200.csv", picked_pipe, pipe_cols)
    _write_csv(out_dir / "selected_baseline_200.csv", picked_base, base_cols)

    combined: list[dict[str, str]] = []
    for pipeline_name, subset, id_col, text_col in (
        ("pipeline", picked_pipe, pipe_id_col, "text"),
        ("baseline", picked_base, base_id_col, "transcript"),
    ):
        for rank, r in enumerate(subset):
            combined.append({
                "pipeline": pipeline_name,
                "sample_rank": str(rank),
                "pair_id": r[id_col],
                "transcript": r.get(text_col, r.get("text", "")),
                "audio_path": r["audio_path"],
                "audio_sha256": r["audio_sha256"],
            })
    combined_cols = ["pipeline", "sample_rank", "pair_id", "transcript", "audio_path", "audio_sha256"]
    _write_csv(out_dir / "part1_400_pairs.csv", combined, combined_cols)

    receipt = {
        "seed": seed,
        "count_requested_per_pipeline": count,
        "pipeline_manifest": {"path": str(pipeline_path), "sha256": sha256_file(pipeline_path),
                              "total_rows": len(pipe_rows), "selected_rows": len(picked_pipe),
                              "id_column": pipe_id_col},
        "baseline_manifest": {"path": str(baseline_path), "sha256": sha256_file(baseline_path),
                              "total_rows": len(base_rows), "selected_rows": len(picked_base),
                              "id_column": base_id_col},
        "outputs": {
            "selected_pipeline_200.csv": sha256_file(out_dir / "selected_pipeline_200.csv"),
            "selected_baseline_200.csv": sha256_file(out_dir / "selected_baseline_200.csv"),
            "part1_400_pairs.csv": sha256_file(out_dir / "part1_400_pairs.csv"),
        },
    }
    (out_dir / "selection_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _row_pooled_id(row: dict[str, str], local_key: str) -> tuple[str, str]:
    if "item_id" in row and "/" in row["item_id"]:
        team, local = row["item_id"].split("/", 1)
        return team, row["item_id"]
    if "team_id" in row and local_key in row:
        return row["team_id"], pooled_id(row["team_id"], row[local_key])
    raise ValueError(f"row must have 'item_id' (<team>/<id>) or ('team_id', {local_key!r})")


def run_voice(
    seed: int,
    sentences_csv: Path,
    speakers_csv: Path,
    out_dir: Path,
    exclude_team: str | None = "9984",
    same_lang_teams: set[str] | None = None,
    n_sentences: int = 30,
) -> dict:
    """Select 30 pooled sentences and 1 pooled speaker per Clarified PS Appendix A."""
    sent_rows, _ = _read_csv(sentences_csv)
    spk_rows, _ = _read_csv(speakers_csv)

    sent_by_id: dict[str, dict[str, str]] = {}
    for row in sent_rows:
        team, pid = _row_pooled_id(row, "sentence_id")
        if exclude_team and team == exclude_team:
            continue
        if pid in sent_by_id:
            raise ValueError(f"duplicate pooled sentence ID: {pid}")
        sent_by_id[pid] = dict(row, _team=team, _pid=pid)
    if not sent_by_id:
        raise ValueError("no eligible pooled sentences found")

    chosen_sent_ids = select(seed, "part1_sentences", list(sent_by_id.keys()), n_sentences)
    chosen_sents = []
    seen_local: set[str] = set()
    has_collision = len({sent_by_id[p].get("sentence_id", p.split("/", 1)[1]) for p in chosen_sent_ids}) != len(chosen_sent_ids)
    for pid in chosen_sent_ids:
        r = sent_by_id[pid]
        team, local = pid.split("/", 1)
        sid = f"{team}__{local}" if has_collision else local
        if sid in seen_local:
            sid = pid.replace("/", "__")
        seen_local.add(sid)
        chosen_sents.append({"sentence_id": sid, "text": r["text"].strip(), "pooled_id": pid})

    # Clarified PS Appendix A: Part 1 speaker comes from teams not working in our Part 1 language,
    # or from every pooled speaker if there is none.
    exclude_set = set(same_lang_teams or set())
    if exclude_team:
        exclude_set.add(exclude_team)

    all_spks: dict[str, dict[str, str]] = {}
    eligible_spks: dict[str, dict[str, str]] = {}
    for row in spk_rows:
        team, pid = _row_pooled_id(row, "speaker_id")
        if pid in all_spks:
            raise ValueError(f"duplicate pooled speaker ID: {pid}")
        rec = dict(row, _team=team, _pid=pid)
        all_spks[pid] = rec
        if team not in exclude_set and row.get("part1_language", "").lower() != "maithili":
            eligible_spks[pid] = rec

    pool_used = eligible_spks if eligible_spks else {k: v for k, v in all_spks.items() if v["_team"] != exclude_team} or all_spks
    if not pool_used:
        raise ValueError("no pooled speakers available")
    chosen_spk_id = select(seed, "part1_speaker", list(pool_used.keys()), 1)[0]
    chosen_spk = pool_used[chosen_spk_id]

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        out_dir / "selected_30_sentences.csv",
        [{"sentence_id": r["sentence_id"], "text": r["text"]} for r in chosen_sents],
        ["sentence_id", "text"],
    )
    _write_csv(out_dir / "selected_30_sentences_with_ids.csv", chosen_sents, ["sentence_id", "text", "pooled_id"])
    (out_dir / "selected_speaker.json").write_text(
        json.dumps({k: v for k, v in chosen_spk.items() if not k.startswith("_")}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    receipt = {
        "seed": seed,
        "n_sentences": len(chosen_sents),
        "selected_sentence_ids": [r["pooled_id"] for r in chosen_sents],
        "selected_speaker_id": chosen_spk_id,
        "speaker_fallback_used": not bool(eligible_spks),
    }
    (out_dir / "voice_selection_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pairs = sub.add_parser("pairs", help="Select 200+200 pairs from the frozen Part 1 manifests")
    p_pairs.add_argument("--seed", required=True, type=int)
    p_pairs.add_argument("--pipeline-manifest", type=Path, default=DEFAULT_PIPELINE)
    p_pairs.add_argument("--baseline-manifest", type=Path, default=DEFAULT_BASELINE)
    p_pairs.add_argument("--count", type=int, default=200)
    p_pairs.add_argument("--out", required=True, type=Path)

    p_voice = sub.add_parser("voice", help="Select 30 held-out sentences and 1 pooled speaker")
    p_voice.add_argument("--seed", required=True, type=int)
    p_voice.add_argument("--sentences", required=True, type=Path)
    p_voice.add_argument("--speakers", required=True, type=Path)
    p_voice.add_argument("--exclude-team", default="9984")
    p_voice.add_argument("--same-lang-teams", nargs="*", default=[])
    p_voice.add_argument("--count", type=int, default=30)
    p_voice.add_argument("--out", required=True, type=Path)

    a = ap.parse_args(argv)
    if a.cmd == "pairs":
        r = run_pairs(a.seed, a.pipeline_manifest, a.baseline_manifest, a.out, a.count)
        print(f"PAIRS_DONE pipeline={r['pipeline_manifest']['selected_rows']} baseline={r['baseline_manifest']['selected_rows']} -> {a.out}")
    else:
        r = run_voice(a.seed, a.sentences, a.speakers, a.out, a.exclude_team or None, set(a.same_lang_teams), a.count)
        print(f"VOICE_DONE sentences={r['n_sentences']} speaker={r['selected_speaker_id']} -> {a.out}")


if __name__ == "__main__":
    main()
