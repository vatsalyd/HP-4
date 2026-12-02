"""Summaries, paired deltas and the pre-registered decision for the anchor-schedule probe (pure Python).

Paired deltas use the clarified-PS Appendix A bootstrap (rime.common.protocol): items sorted by ID, 1,000
replicates, identical draws for every arm of a language (one measure key per measure and language), and the
three languages are averaged replicate by replicate, as in Part 2.
"""
from __future__ import annotations

import statistics as st
from typing import Iterable

from rime.common import protocol

LANGUAGES = ("hi", "ta", "en")
MEASURES = ("speaker_similarity", "cer", "utmos", "lid_source", "lid_target", "syllables_per_second")


def _num(x) -> float | None:
    return None if x in ("", None) else float(x)


def index(rows: Iterable[dict]) -> dict[tuple[str, str], dict]:
    out = {}
    for r in rows:
        key = (r["arm"], r["item_id"])
        if key in out:
            raise ValueError(f"duplicate row {key}")
        out[key] = r
    return out


def summarize(rows: list[dict], arms: list[str]) -> list[dict]:
    out = []
    for arm in arms:
        for lang in LANGUAGES:
            g = [r for r in rows if r["arm"] == arm and r["language"] == lang and r.get("status") == "ok"]
            d = dict(arm=arm, language=lang, n_ok=len(g))
            for m in MEASURES:
                vals = [_num(r.get(m)) for r in g if _num(r.get(m)) is not None]
                d[m] = round(st.mean(vals), 4) if vals else ""
            out.append(d)
    return out


def paired_deltas(rows: list[dict], arms: list[str], base: str, seed: int) -> list[dict]:
    """Mean (arm - base) per measure, per language and averaged over languages, with 95% CI."""
    idx = index(rows)
    out = []
    for arm in arms:
        if arm == base:
            continue
        for m in MEASURES:
            reps, points = [], []
            for lang in LANGUAGES:
                items = sorted({i for (a, i), r in idx.items() if a == base and r["language"] == lang})
                if not items:  # language not in this probe (e.g. English-only accent probe)
                    continue
                missing = [i for i in items if (arm, i) not in idx]
                if missing:
                    raise ValueError(f"{arm}: {len(missing)} items missing, first {missing[0]}")
                diff = {}
                for i in items:
                    a, b = _num(idx[(arm, i)].get(m)), _num(idx[(base, i)].get(m))
                    if a is None or b is None:
                        raise ValueError(f"{arm}/{i}: no value for {m}")
                    diff[i] = a - b
                stat = lambda ids, d=diff: sum(d[i] for i in ids) / len(ids)  # noqa: E731
                r = protocol.bootstrap_replicates(seed, f"anchor_probe/{m}/{lang}", items, stat)
                lo, hi = protocol.ci_from_replicates(r)
                point = stat(items)
                out.append(dict(arm=arm, measure=m, language=lang, delta=round(point, 5), ci_lo=round(lo, 5),
                                ci_hi=round(hi, 5), n=len(items)))
                reps.append(r)
                points.append(point)
            lo, hi = protocol.ci_from_replicates(protocol.mean_replicates(*reps))
            out.append(dict(arm=arm, measure=m, language="mean", delta=round(sum(points) / len(points), 5),
                            ci_lo=round(lo, 5), ci_hi=round(hi, 5), n=sum(1 for _ in points)))
    return out


def decide(deltas: list[dict], rules: dict) -> dict:
    """Apply the pre-registered rules (language-mean deltas vs the base arm). A GO only nominates an arm for a
    blind listening check; it is not a result by itself."""
    mean = {(d["arm"], d["measure"]): d for d in deltas if d["language"] == "mean"}
    verdicts = {}
    for arm in sorted({a for a, _ in mean}):
        kind = "tempo" if arm in rules.get("tempo_arms", []) else "accent"
        checks = {}
        for rule in rules[kind]:
            d = mean[(arm, rule["measure"])]
            value = d[rule["bound"]]
            checks[f"{rule['measure']}.{rule['bound']} {rule['op']} {rule['value']}"] = (
                value >= rule["value"] if rule["op"] == ">=" else value <= rule["value"] if rule["op"] == "<=" else
                value < rule["value"] if rule["op"] == "<" else _bad_op(rule["op"]))
        verdicts[arm] = dict(kind=kind, go=all(checks.values()), checks=checks)
    return verdicts


def _bad_op(op):
    raise ValueError(f"unknown comparison {op!r}")
