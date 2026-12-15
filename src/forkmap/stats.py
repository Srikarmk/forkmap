"""The tests behind every claim forkmap prints. Pure Python and seeded, so a rerun gives the same numbers.

- `wilson`: a confidence interval for a pass rate that behaves at 0/n and n/n.
- `fisher_2x2`: the exact test for two branches (or two variants) and pass/fail.
- `perm_chi2`: a permutation test of the chi-square statistic for any table, used when a fork has more than
  two branches, or to ask whether two variants spread their runs differently over the branches of a node.
- `holm`: corrects a list of p-values for the number of forks tested, so a map with fifty forks doesn't
  report two or three by luck.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _hyper(a: int, r1: int, c1: int, n: int) -> float:
    return math.comb(r1, a) * math.comb(n - r1, c1 - a) / math.comb(n, c1)


def fisher_2x2(a: int, b: int, c: int, d: int) -> float:
    """Two-sided exact p for the table [[a, b], [c, d]]: rows are groups, columns pass/fail."""
    r1, c1, n = a + b, a + c, a + b + c + d
    if n == 0 or r1 in (0, n) or c1 in (0, n):
        return 1.0
    p_obs = _hyper(a, r1, c1, n)
    lo, hi = max(0, c1 - (n - r1)), min(r1, c1)
    return min(1.0, sum(p for x in range(lo, hi + 1) if (p := _hyper(x, r1, c1, n)) <= p_obs * (1 + 1e-9)))


def chi2(table: list[list[int]]) -> float:
    rows = [sum(r) for r in table]
    cols = [sum(c) for c in zip(*table)]
    n = sum(rows)
    if n == 0:
        return 0.0
    s = 0.0
    for i, r in enumerate(table):
        for j, o in enumerate(r):
            e = rows[i] * cols[j] / n
            if e > 0:
                s += (o - e) ** 2 / e
    return s


def _table(groups: list, labels: list) -> list[list[int]]:
    gs, ls = sorted(set(groups), key=str), sorted(set(labels), key=str)
    cnt = Counter(zip(groups, labels))
    return [[cnt[(g, l)] for l in ls] for g in gs]


def perm_chi2(groups: list, labels: list, n_perm: int = 5000, seed: int = 0) -> float:
    """p that `labels` are independent of `groups`, by permuting labels. Exact Fisher when the table is 2x2."""
    table = _table(groups, labels)
    if len(table) < 2 or len(table[0]) < 2:
        return 1.0
    if len(table) == 2 and len(table[0]) == 2:
        (a, b), (c, d) = table
        return fisher_2x2(a, b, c, d)
    obs = chi2(table)
    rng = random.Random(seed)
    labels = list(labels)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(labels)
        if chi2(_table(groups, labels)) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def holm(ps: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


def percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return math.nan
    pos = (len(xs) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def entropy(counts: list[int]) -> float:
    n = sum(counts)
    return -sum(c / n * math.log2(c / n) for c in counts if c) if n else 0.0


def by(items, key):
    out = defaultdict(list)
    for x in items:
        out[key(x)].append(x)
    return dict(out)
