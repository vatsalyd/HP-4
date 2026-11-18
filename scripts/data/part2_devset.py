"""Part 2 internal dev set: write recording sheets, or validate recordings and build the manifest."""
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rime.part2_voice.dev_set import build_manifest, load_config, recording_sheets, write_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("sheets", "build"))
    parser.add_argument("--config", type=Path, default=REPO / "configs/part2_voice/dev_set_v1.json")
    parser.add_argument("--audio-dir", type=Path, help="Folder holding one subfolder per dev speaker (build)")
    parser.add_argument("--out", type=Path, required=True, help="Output folder for sheets or manifest")
    args = parser.parse_args()
    config = load_config(args.config)

    if args.command == "sheets":
        args.out.mkdir(parents=True, exist_ok=True)
        for spk, text in recording_sheets(config).items():
            (args.out / f"recording_sheet_{spk}.txt").write_text(text + "\n", encoding="utf-8")
        print(f"wrote {len(config['speakers'])} recording sheets to {args.out}")
        return 0

    if args.audio_dir is None:
        parser.error("build needs --audio-dir")
    try:
        rows = build_manifest(config, args.audio_dir)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(write_manifest(rows, args.out, config, args.audio_dir), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
