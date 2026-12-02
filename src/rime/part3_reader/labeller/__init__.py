"""Part 3 token labeller (Labeller_v4) and gold-label pipeline, ported from the team's HP4 workspace.

Labeller_v4 is MuRIL-base-cased + character CNN + script embeddings -> MLP -> CRF over 11 labels
(Abbrev Amount Date E Email H ID Name Num T Time). It is the H3b token tagger approved by the user on
2026-12-02 in place of the fine-tuned MixLID named in the mid-term plan; off-the-shelf MixLID stays the
comparison arm.

The modules are a faithful port of the HP4 scripts (see TRAINING_GUIDE.md). Only imports and default paths were
changed: every script reads and writes relative to ``work_dir()``, the folder it is run from (or ``RIME_P3_WORK``),
instead of the folder that holds the code. Run them as ``python -m rime.part3_reader.labeller.<script>`` from a
run folder such as ``runs/part3_reader/labeller_v4``; ``make_labeller_v4.sh`` does this.
"""
from __future__ import annotations

import os

LABELS = ("Abbrev", "Amount", "Date", "E", "Email", "H", "ID", "Name", "Num", "T", "Time")


def work_dir() -> str:
    """Run folder for data, lookup tables, models and outputs: ``$RIME_P3_WORK`` or the current directory."""
    return os.path.abspath(os.environ.get("RIME_P3_WORK") or os.getcwd())
