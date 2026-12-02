"""Gold (messy -> spoken-form) pairs with Labeller_v4: thin entry point for
rime.part3_reader.labeller.create_gold_labels_finetuned_v4.

The run folder (--work, default runs/part3_reader/labeller_v4) holds Labeller_v4/, data/messy_{hi,ta}_v5.jsonl,
lookup_tables/ and, optionally, indicxlit_ct2_finetune/finetuned_ct2_v2 + reranker/ for Hindi transliteration.
Every other argument is passed to the module unchanged:

    python -B scripts/data/gold_labels_finetuned_v4.py --work runs/part3_reader/labeller_v4 --n 200 --out-dir gold_v4
    python -B scripts/data/gold_labels_finetuned_v4.py --text "Rahul ji, aapka OTP 482913 hai." --lang hi
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODULE = "rime.part3_reader.labeller.create_gold_labels_finetuned_v4"


def split_work(argv: list[str], default: Path) -> tuple[Path, list[str]]:
    """Take --work DIR / --work=DIR out of argv; return (work dir, remaining args)."""
    work, rest, i = default, [], 0
    while i < len(argv):
        a = argv[i]
        if a == "--work":
            if i + 1 >= len(argv):
                raise SystemExit("--work needs a directory")
            work, i = Path(argv[i + 1]), i + 2
            continue
        if a.startswith("--work="):
            work = Path(a.split("=", 1)[1])
        else:
            rest.append(a)
        i += 1
    return work, rest


def main(argv: list[str] | None = None) -> None:
    work, rest = split_work(list(sys.argv[1:] if argv is None else argv), REPO / "runs/part3_reader/labeller_v4")
    work = work.resolve()
    if not work.is_dir():
        raise SystemExit(f"run folder not found: {work}")
    os.environ["RIME_P3_WORK"] = str(work)          # read by the module at import: Labeller_v4/, data/, reranker/
    os.chdir(work)
    sys.path.insert(0, str(REPO / "src"))
    sys.argv = [MODULE, *rest]
    runpy.run_module(MODULE, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
