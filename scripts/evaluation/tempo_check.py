#!/usr/bin/env python3
"""Does the cloned output copy the enrolled speaker's speaking rate? (development check; not a PS measure)

For every hi/ta/en devtest item and every given arm folder, speech rate = syllables(text) / speech seconds
(rime.common.tempo: edge silence and pauses >= 0.25 s are not counted, so OmniVoice's silence trimming and the
enrollment clips' long pauses do not distort the comparison). Each speaker's own rate comes from its enrollment clip
and stored Whisper transcript; the native rate of a language is the mean over the dev speakers of that language.

copy index (per arm) = Pearson r over (speaker, target language) cells between the speaker's enrollment rate and the
mean output rate (both syllables per speech second). r near 1: the output keeps the speaker's own rate (copied).
rate error (per arm) = mean over cells of |ln(out_rate / native rate of the target language)|; 0 = native tempo,
0.29 = 33% too fast or 25% too slow on average. A native-tempo fix should lower both.

  python -B scripts/evaluation/tempo_check.py --dt-dir <devtest_v2> --enr-dir <part2_dev_open_v1> \
      --arm raw=<probe>/out/raw --arm twopass_l0=<probe>/out/twopass_l0 --out <probe>/tempo_check.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.common import tempo  # noqa: E402

LANGUAGES = ("hi", "ta", "en")


def native_rates(enroll_rate: dict[str, float], lang_of: dict[str, str]) -> dict[str, float]:
    out = {}
    for lang in LANGUAGES:
        rates = [r for s, r in enroll_rate.items() if lang_of[s] == lang]
        if not rates:
            raise ValueError(f"no dev speaker of {lang}")
        out[lang] = st.mean(rates)
    return out


def summarize(rows: list[dict], enroll_rate: dict[str, float], lang_of: dict[str, str]) -> tuple[list[dict], dict]:
    """Per (arm, speaker, target) cells and the copy index per arm."""
    native = native_rates(enroll_rate, lang_of)
    groups: dict[tuple[str, str, str], list[float]] = {}
    for r in rows:
        groups.setdefault((r["arm"], r["speaker_id"], r["target_language"]), []).append(r["out_rate"])
    cells = []
    for (arm, spk, tgt), rates in sorted(groups.items()):
        cells.append(dict(arm=arm, speaker_id=spk, enrollment_language=lang_of[spk], target_language=tgt,
                          n=len(rates), out_rate=round(st.mean(rates), 3), enroll_rate=round(enroll_rate[spk], 3),
                          native_target_rate=round(native[tgt], 3),
                          speaker_rel=round(enroll_rate[spk] / native[lang_of[spk]], 3),
                          out_rel=round(st.mean(rates) / native[tgt], 3)))
    copy = {}
    for arm in sorted({c["arm"] for c in cells}):
        xs = [c["enroll_rate"] for c in cells if c["arm"] == arm]
        ys = [c["out_rate"] for c in cells if c["arm"] == arm]
        varies = len(xs) > 2 and len(set(xs)) > 1 and len(set(ys)) > 1  # r is undefined for a constant input
        copy[arm] = round(st.correlation(xs, ys), 3) if varies else None
    return cells, copy


def rate_error(cells: list[dict]) -> dict[str, float]:
    """Mean |ln(out_rate / native target rate)| per arm (0 = native tempo)."""
    return {arm: round(st.mean(abs(math.log(c["out_rate"] / c["native_target_rate"]))
                               for c in cells if c["arm"] == arm), 4)
            for arm in sorted({c["arm"] for c in cells})}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dt-dir", required=True, type=Path)
    ap.add_argument("--enr-dir", required=True, type=Path)
    ap.add_argument("--arm", required=True, action="append", help="NAME=DIR with <item_id with / as __>.wav files")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    arms = dict(x.split("=", 1) for x in a.arm)

    import soundfile as sf

    def rate(text: str, path: Path) -> tuple[float, float]:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        sec = tempo.speech_seconds(x.mean(axis=1), sr)
        if sec <= 0:
            raise ValueError(f"no speech found in {path}")
        return tempo.syllables(text) / sec, sec

    refs = json.loads((a.dt_dir / "enrollment_ref_text.json").read_text(encoding="utf-8"))
    lang_of = {s: r["language"] for s, r in refs.items()}
    enroll_rate = {}
    for s, r in refs.items():
        enroll_rate[s], sec = rate(r["ref_text"], a.enr_dir / r["enrollment_path"])
        print(f"enroll {s:10s} {r['language']} {sec:6.2f}s speech of {r['seconds']}s -> {enroll_rate[s]:.2f} syl/s")

    with open(a.dt_dir / "devtest_manifest.csv", encoding="utf-8", newline="") as f:
        items = [r for r in csv.DictReader(f) if r["target_language"] in LANGUAGES]
    rows = []
    for arm, d in arms.items():
        missing = [it["item_id"] for it in items if not (Path(d) / f"{it['item_id'].replace('/', '__')}.wav").exists()]
        if missing:
            sys.exit(f"STOP: arm {arm}: {len(missing)} of {len(items)} wavs missing in {d}, first {missing[0]}")
        for it in items:
            r, sec = rate(it["text"], Path(d) / f"{it['item_id'].replace('/', '__')}.wav")
            rows.append(dict(arm=arm, item_id=it["item_id"], speaker_id=it["speaker_id"],
                             target_language=it["target_language"], speech_seconds=round(sec, 3),
                             out_rate=round(r, 4)))

    cells, copy = summarize(rows, enroll_rate, lang_of)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for path, data in ((a.out, rows), (a.out.with_name(a.out.stem + "_cells.csv"), cells)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(data[0]))
            w.writeheader()
            w.writerows(data)
    print("\nnative rate:", {k: round(v, 2) for k, v in native_rates(enroll_rate, lang_of).items()})
    print(f"{'arm':12s} {'speaker':10s} {'tgt':3s} {'n':>3s} {'out':>6s} {'own':>6s} {'native':>6s} "
          f"{'spk_rel':>7s} {'out_rel':>7s}")
    for c in cells:
        print(f"{c['arm']:12s} {c['speaker_id']:10s} {c['target_language']:3s} {c['n']:3d} {c['out_rate']:6.2f} "
              f"{c['enroll_rate']:6.2f} {c['native_target_rate']:6.2f} {c['speaker_rel']:7.2f} {c['out_rel']:7.2f}")
    err = rate_error(cells)
    for arm, r in copy.items():
        print(f"{arm:12s} copy index r = {r}   rate error = {err[arm]}")
    print("TEMPO_CHECK_DONE", len(rows))


if __name__ == "__main__":
    main()
