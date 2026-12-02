"""Offline SSH entry point: the Part 1 v1.4 recipe on a fixed clip list (first target: the 10,031 baseline-manifest
clips), to measure stage outcomes and throughput before the full pool.

Stage order and environment:
  items --baseline-manifest PATH    any environment
  vad-fetch                         .cache/venvs/p1-vad      (HF_TOKEN set for this shell only)
  dfn  [--limit N]                  .cache/venvs/p1-denoise
  vad  [--limit N]                  .cache/venvs/p1-vad
  asr  [--limit N]                  .cache/venvs/p1-asr
  lm                                .cache/venvs/p1-asr
  export                            any environment

Every stage resumes where it stopped and prints counts only. The output is candidates, not the training
manifest: Hindi/unknown-language selection is not implemented yet.

Each stage process (except vad-fetch) writes a compute record under <run>/compute/ before any model loads
and refreshes it every 60 s: GPU type/driver, GPU hours, sampled peak VRAM, environment and code hashes.
export turns the records into compute_ledger.csv (spec 5.4), including failed and interrupted jobs.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rime.part1_data import batch, denoise


def run_stage(args, config, denoising):
    if args.stage == "items":
        return batch.build_items(args.repo, config, denoising, args.baseline_manifest)
    if args.stage == "vad-fetch":
        return batch.fetch_vad_model(args.repo, config)
    if args.stage == "dfn":
        return batch.dfn_stage(args.repo, config, denoising, denoise.dfn_transform(args.repo, denoising),
                               limit=args.limit)
    if args.stage == "vad":
        return batch.vad_stage(args.repo, config, denoising, batch.pyannote_detector(args.repo, config),
                               limit=args.limit)
    if args.stage == "asr":
        recognizer = denoise.indicconformer(args.repo, batch.asr_config(config, denoising))
        return batch.asr_stage(args.repo, config, denoising, recognizer, limit=args.limit)
    if args.stage == "lm":
        return batch.lm_stage(args.repo, config, denoising)
    return batch.export_stage(args.repo, config, denoising)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO / "configs/part1_data/batch_baseline10k_v1.json")
    parser.add_argument("--repo", type=Path, default=REPO)
    stages = parser.add_subparsers(dest="stage", required=True)
    items = stages.add_parser("items", help="Build items.csv from the frozen baseline manifest")
    items.add_argument("--baseline-manifest", type=Path, required=True)
    stages.add_parser("vad-fetch", help="Download the pinned pyannote segmentation model")
    for name, text in (("dfn", "DeepFilterNet3 on the original audio"),
                       ("vad", "pyannote VAD gate + trim on the DFN audio"),
                       ("asr", "IndicConformer RNNT on each VAD segment")):
        stage = stages.add_parser(name, help=text)
        stage.add_argument("--limit", type=int, help="Process at most N more clips in this run")
    stages.add_parser("lm", help="Score the transcripts with the verified calibration KenLM")
    stages.add_parser("export", help="Parse, join and write candidates.csv and summary.json")
    args = parser.parse_args()
    try:
        config, denoising = batch.load_config(args.config, args.repo)
        # The compute clock starts here, before any model loads, and is kept even if the stage fails.
        with batch.compute_record(args.repo, config, denoising, args.stage):
            result = run_stage(args, config, denoising)
    except ImportError as exc:
        print(f"Batch run stopped: {exc}. Use the environment listed for this stage.", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"Batch run stopped: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
