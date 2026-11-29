"""Clarified PS Appendix A: seeded selection and bootstrap, with no random-number library.

Every hash input is UTF-8 text joined with literal "|" and no spaces, BOM or newline.
A digest is read as an unsigned hexadecimal integer.
"""
from __future__ import annotations

import hashlib
from typing import Callable, Iterable, Sequence

REPLICATES = 1000
CI_LOW_POS = 24
CI_HIGH_POS = 974


def _check_seed(seed: int) -> str:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a nonnegative int, got {seed!r}")
    return str(seed)


def hash_int(text: str) -> int:
    """SHA-256 of the exact UTF-8 text, read as an unsigned hex integer."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def pooled_id(team_id: str, item_id: str) -> str:
    """ID of a pooled item: team_id/item_id."""
    return f"{team_id}/{item_id}"


def selection_order(seed: int, selection: str, ids: Iterable[str]) -> list[str]:
    """All candidates sorted by hash of seed|selection|id; ties by ID in UTF-8 byte order."""
    s = _check_seed(seed)
    ids = list(ids)
    if len(set(ids)) != len(ids):
        raise ValueError("candidate IDs must be unique")
    return sorted(ids, key=lambda i: (hash_int(f"{s}|{selection}|{i}"), i.encode("utf-8")))


def select(seed: int, selection: str, ids: Iterable[str], m: int | None) -> list[str]:
    """First m candidates of selection_order (m=None takes all, e.g. part1_ring)."""
    order = selection_order(seed, selection, ids)
    return order if m is None else order[:m]


def sort_items(ids: Iterable[str]) -> list[str]:
    """Eligible items sorted by ID in ascending UTF-8 byte order (bootstrap step 1)."""
    ids = list(ids)
    if len(set(ids)) != len(ids):
        raise ValueError("item IDs must be unique")
    return sorted(ids, key=lambda i: i.encode("utf-8"))


def ranking_pair_id(clip_a: str, clip_b: str) -> str:
    """ID of a Part 4 ranking pair: the two pooled clip IDs, byte-sorted, joined with ~."""
    a, b = sorted([clip_a, clip_b], key=lambda i: i.encode("utf-8"))
    return f"{a}~{b}"


def draw_positions(seed: int, measure: str, r: int, n: int) -> list[int]:
    """Zero-based item positions for replicate r (1-based) over n sorted items."""
    s = _check_seed(seed)
    if n <= 0:
        raise ValueError("n must be positive")
    if r < 1:
        raise ValueError("replicates are numbered from 1")
    return [hash_int(f"{s}|bootstrap|{measure}|{r}|{j}") % n for j in range(n)]


def bootstrap_replicates(
    seed: int,
    measure: str,
    item_ids: Sequence[str],
    stat: Callable[[list[str]], float],
    replicates: int = REPLICATES,
) -> list[float]:
    """Recompute `stat` on each resampled list of item IDs; returns values in replicate order.

    `stat` receives the drawn item IDs (with repeats) and returns the measure.
    Paired measures: call this with the same seed, measure and items for system and baseline.
    """
    items = sort_items(item_ids)
    n = len(items)
    return [stat([items[p] for p in draw_positions(seed, measure, r, n)]) for r in range(1, replicates + 1)]


def ci_from_replicates(values: Sequence[float]) -> tuple[float, float]:
    """95% CI: 25th and 975th sorted values (positions 24 and 974), no interpolation."""
    if len(values) != REPLICATES:
        raise ValueError(f"need exactly {REPLICATES} replicate values, got {len(values)}")
    v = sorted(values)
    return v[CI_LOW_POS], v[CI_HIGH_POS]


def mean_replicates(*replicate_lists: Sequence[float]) -> list[float]:
    """Element-wise mean, e.g. Part 2: resample each language separately, then average."""
    if not replicate_lists or len({len(x) for x in replicate_lists}) != 1:
        raise ValueError("need one or more replicate lists of equal length")
    k = len(replicate_lists)
    return [sum(vals) / k for vals in zip(*replicate_lists)]
