"""Render one public, unadapted TTS source per Hindi/Tamil/English dev text."""
import argparse
import sys
from pathlib import Path

from part2_common import LANGUAGES, PINS, snapshot, freeze_json, record_pins
from rime_dev import run_logged, sha256_file

DESCRIPTION = ("A female speaker delivers a slightly expressive and animated speech with a moderate speed and pitch. "
               "The recording is very high quality, with the speaker's voice sounding clear and very close up.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="artifacts/part2_week1")
    p.add_argument("--render", choices=tuple(LANGUAGES))
    p.add_argument("--model")
    p.add_argument("--description-tokenizer")
    args = p.parse_args()
    root = Path(args.root).resolve()
    if args.render:
        # A fresh process releases each TTS model before the next inference stage.
        import synthesize_dev
        synthesize_dev.DESCRIPTION = DESCRIPTION
        sys.argv = ["synthesize_dev", "--model", args.model,
            "--description-tokenizer", args.description_tokenizer,
            "--sentences", str(root / f"text_{args.render}.csv"),
            "--run-dir", str(root / "tts" / args.render), "--system", "public_parler",
            "--generation-mode", "checkpoint", "--seed", "42"]
        synthesize_dev.main()
        return
    for language in LANGUAGES:
        if not (root / f"text_{language}.csv").is_file():
            raise FileNotFoundError("Run prepare_part2_dev.py first")
    freeze_json(root / "tts_protocol.json", dict(model=PINS["tts"],
        tokenizer=PINS["description_tokenizer"], description=DESCRIPTION,
        synthesis_sha256=sha256_file(Path(__file__).parent / "synthesize_dev.py"),
        wrapper_sha256=sha256_file(__file__), generation_mode="checkpoint", seed=42,
        part1_finetuned_weights_used=False))
    # Development references may have been prepared before the TTS pin changed.
    record_pins(root)
    model = snapshot("tts", ["*.json", "*.model", "*.safetensors", "*.txt"])
    tokenizer = snapshot("description_tokenizer", ["*.json", "spiece.model", "*.txt"])
    for language in LANGUAGES:
        run_logged([sys.executable, str(Path(__file__).resolve()), "--root", str(root),
            "--render", language, "--model", str(model), "--description-tokenizer", str(tokenizer)],
            root / "tts" / f"{language}.log")
    print("Three public TTS sources ready. No TTS training was run.")


if __name__ == "__main__":
    main()
