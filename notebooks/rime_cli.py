"""Gather the complete prescribed Maithili baseline and measure first dev precision.

Data-only: no ASR, model training, voice generation or CUDA requirement.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
from pathlib import Path

from rime_dev import (
    VAANI_REPO, VAANI_REVISION, VAANI_PREFIX, build_manifest, create_pair_review,
    score_pair_review, validate_complete_baseline, write_baseline_dev_report, write_json,
)
from vaani_source import iter_source_records, retry_network_call, validate_shard_list


def authenticate():
    from huggingface_hub import HfApi
    if not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = getpass.getpass("Hugging Face read token (hidden): ").strip()
    if not os.environ["HF_TOKEN"]:
        raise ValueError("Accept Vaani access and supply a Hugging Face read token")
    api = HfApi(token=os.environ["HF_TOKEN"])
    retry_network_call(api.whoami, label="Hugging Face token check")
    return api


def review_path(manifest, name):
    if name in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError("review-name must be a simple folder name")
    return Path(manifest).resolve().parent / name


def prepare_review(manifest, args):
    rows = validate_complete_baseline(manifest)
    review = review_path(manifest, args.review_name)
    if review.exists():
        selection = json.loads((review / "selection.json").read_text(encoding="utf-8"))
        from rime_dev import sha256_file
        requested = (min(args.review_pairs, len(rows)), args.reviewers, args.review_seed)
        existing = (selection["count"], len(selection.get("reviewers", ["A", "B"])), selection["seed"])
        if existing != requested or selection["manifest_sha256"] != sha256_file(manifest):
            raise ValueError("Review settings changed. Preserve existing judgements and use a new --review-name.")
        print("Reusing review sheets without overwriting labels:", review)
    else:
        create_pair_review(manifest, count=args.review_pairs, seed=args.review_seed,
                           reviewers=args.reviewers, review_dir=review)
    write_baseline_dev_report(manifest, review_dir=review)
    print(f"Development review: {min(args.review_pairs, len(rows))} pairs, {args.reviewers} native reviewer(s).")
    print("This sample does not reduce the complete baseline dataset and is not a Week-1 quota.")
    print("Sheets:", review)
    print("Report:", Path(manifest).resolve().parent / "baseline_dev_report.md")
    return review


def build(args):
    output = Path(args.output).resolve()
    manifest = output / "baseline_pipeline_manifest.csv"
    if manifest.exists():
        validate_complete_baseline(manifest)
        summary = json.loads(manifest.with_suffix(".summary.json").read_text(encoding="utf-8"))
        if summary.get("source_revision") != VAANI_REVISION:
            raise ValueError("Existing manifest has a different source revision")
        print("Reusing complete verified manifest; no download needed:", manifest)
    else:
        api = authenticate()
        source_path = output / "source.json"
        if source_path.exists():
            cached = json.loads(source_path.read_text(encoding="utf-8"))
            if cached.get("repo") != VAANI_REPO or cached.get("revision") != VAANI_REVISION:
                raise ValueError("Cached source metadata differs from the prescribed pool")
            files = validate_shard_list(cached["files"])
            expected = cached["expected_rows"]
            print("Reusing pinned source listing:", source_path)
        else:
            info = retry_network_call(lambda: api.dataset_info(VAANI_REPO, revision=VAANI_REVISION),
                                      label="Pinned dataset metadata")
            if info.sha != VAANI_REVISION:
                raise ValueError("Unexpected dataset revision")
            card = info.card_data.to_dict()
            metadata = next(c for c in card["dataset_info"] if c["config_name"] == "audio/Maithili")
            expected = next(s["num_examples"] for s in metadata["splits"] if s["name"] == "train")
            files = retry_network_call(lambda: sorted(
                p for p in api.list_repo_files(VAANI_REPO, repo_type="dataset", revision=VAANI_REVISION)
                if p.startswith(VAANI_PREFIX + "train-") and p.endswith(".parquet")),
                label="Pinned source shard listing")
            files = validate_shard_list(files)
        write_json(output / "source.json", dict(repo=VAANI_REPO, revision=VAANI_REVISION,
                   expected_rows=expected, files=files,
                   loader="sequential cached hf_hub_download; local PyArrow batches"))
        print(f"Complete baseline: {len(files)} pinned shards, {expected:,} source clips.", flush=True)
        source = iter_source_records(files, os.environ["HF_TOKEN"])
        manifest, summary = build_manifest(source, output, expected_source_rows=expected, source_files=files)
        validate_complete_baseline(manifest)
    print(json.dumps({k: v for k, v in summary.items() if k != "source_files"}, indent=2))
    prepare_review(manifest, args)


def score(args):
    manifest = Path(args.manifest).resolve()
    result = score_pair_review(manifest, review_dir=review_path(manifest, args.review_name))
    print(json.dumps(result, indent=2))
    print("Updated:", manifest.parent / "baseline_dev_results.csv")
    print("Updated:", manifest.parent / "baseline_dev_report.md")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build-baseline", help="Build every eligible pair and prepare a dev review")
    b.add_argument("--output", required=True)
    b.set_defaults(handler=build)
    r = commands.add_parser("prepare-dev-review", help="Use an already-built complete baseline; no redownload")
    r.add_argument("--manifest", required=True)
    r.set_defaults(handler=lambda a: prepare_review(Path(a.manifest).resolve(), a))
    for command in (b, r):
        command.add_argument("--review-pairs", type=int, default=50,
                             help="Own dev review budget only (default 50), not a dataset cap or PS quota")
        command.add_argument("--reviewers", type=int, choices=(1, 2), default=1,
                             help="Default: one native reviewer for a preliminary dev score; two is optional")
        command.add_argument("--review-seed", type=int, default=20261025)
        command.add_argument("--review-name", default="dev_review",
                             help="New folder name when changing review settings; preserves old labels")
    s = commands.add_parser("score-pairs", help="Calculate actual precision after native labels are filled")
    s.add_argument("--manifest", required=True)
    s.add_argument("--review-name", default="dev_review")
    s.set_defaults(handler=score)
    r = commands.add_parser("dev-report", help="Export dataset statistics and measured/pending dev precision")
    r.add_argument("--manifest", required=True)
    r.add_argument("--review-name", default="dev_review")
    r.set_defaults(handler=lambda a: print(json.dumps(write_baseline_dev_report(
        a.manifest, review_dir=review_path(a.manifest, a.review_name)), indent=2)))
    return p


def main():
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    args = parser().parse_args()
    if getattr(args, "review_pairs", 1) <= 0:
        raise ValueError("review-pairs must be positive")
    args.handler(args)


if __name__ == "__main__":
    main()
