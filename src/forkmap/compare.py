"""Compare two variants of an agent (a new prompt, model or tool) on the same tasks.

Three answers, each with its uncertainty:

1. Did the pass rate change? The mean over tasks of (pass rate B - pass rate A), with a bootstrap interval
   that resamples tasks and then runs within each task, and a permutation p that shuffles the variant labels
   within each task.
2. Why did it change? A task's pass rate is the sum over paths of (share of runs on the path) x (pass rate on
   the path). So a change splits exactly into a *route* term (B sends runs down different paths) and an
   *execution* term (B does better or worse on the same paths). Paths only one variant ever took count as
   route change. The two terms add up to the change in pass rate.
3. Where did the routes move? At every node both variants reached often enough, a test of whether they split
   their runs differently over its branches, Holm-corrected over all such nodes.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from . import stats
from .canon import path
from .trace import Run
from .tree import OTHER, build


def _graded(runs: list[Run]) -> list[Run]:
    return [r for r in runs if r.passed is not None]


def _decompose(a: list[tuple[tuple, bool]], b: list[tuple[tuple, bool]]) -> tuple[float, float, float]:
    """(delta, route, execution) for one task, from (path, passed) pairs."""
    def shares(xs):
        n = len(xs)
        cnt, win = Counter(p for p, _ in xs), Counter(p for p, ok in xs if ok)
        return {p: (cnt[p] / n, win[p] / cnt[p]) for p in cnt}
    sa, sb = shares(a), shares(b)
    route = execution = 0.0
    for p in sorted(set(sa) | set(sb)):
        if p in sa and p in sb:
            (wa, ra), (wb, rb) = sa[p], sb[p]
            route += (wb - wa) * (ra + rb) / 2
            execution += (rb - ra) * (wa + wb) / 2
        elif p in sb:
            route += sb[p][0] * sb[p][1]
        else:
            route -= sa[p][0] * sa[p][1]
    return route + execution, route, execution


@dataclass
class Shift:
    task: str
    prefix: tuple[str, ...]
    n_a: int
    n_b: int
    share_a: dict[str, float]
    share_b: dict[str, float]
    p: float
    p_adj: float = 1.0


@dataclass
class Comparison:
    a: str
    b: str
    level: str
    tasks: list[str]
    per_task: list[dict]
    delta: float
    delta_ci: tuple[float, float]
    p: float
    route: float
    route_ci: tuple[float, float]
    execution: float
    execution_ci: tuple[float, float]
    shifts: list[Shift] = field(default_factory=list)


def compare(runs_a: list[Run], runs_b: list[Run], level: str = "tool", min_branch: int = 3,
            n_boot: int = 2000, n_perm: int = 2000, seed: int = 0) -> Comparison:
    va = {r.variant for r in runs_a}
    vb = {r.variant for r in runs_b}
    name_a = "/".join(sorted(va)) or "A"
    name_b = "/".join(sorted(vb)) or "B"
    by_a = stats.by(_graded(runs_a), lambda r: r.task)
    by_b = stats.by(_graded(runs_b), lambda r: r.task)
    tasks = sorted(set(by_a) & set(by_b))
    if not tasks:
        raise ValueError("the two variants share no graded task")
    data = {t: ([(path(r, level), bool(r.passed)) for r in by_a[t]],
                [(path(r, level), bool(r.passed)) for r in by_b[t]]) for t in tasks}

    def summarize(d):
        parts = [_decompose(a, b) for a, b in d.values()]
        k = len(parts)
        return tuple(sum(x[i] for x in parts) / k for i in range(3))

    delta, route, execution = summarize(data)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        d = {}
        for j, t in enumerate(rng.choices(tasks, k=len(tasks))):
            a, b = data[t]
            d[(t, j)] = (rng.choices(a, k=len(a)), rng.choices(b, k=len(b)))
        boots.append(summarize(d))
    ci = [(stats.percentile([x[i] for x in boots], 0.025), stats.percentile([x[i] for x in boots], 0.975))
          for i in range(3)]

    # permutation p for delta: shuffle variant labels within each task
    def mean_delta(d):
        return sum(sum(ok for _, ok in b) / len(b) - sum(ok for _, ok in a) / len(a) for a, b in d.values()) / len(d)
    obs = abs(mean_delta(data))
    hits = 0
    for _ in range(n_perm):
        d = {}
        for t, (a, b) in data.items():
            pool = a + b
            rng.shuffle(pool)
            d[t] = (pool[:len(a)], pool[len(a):])
        if abs(mean_delta(d)) >= obs - 1e-12:
            hits += 1
    p = (hits + 1) / (n_perm + 1)

    per_task = []
    for t in tasks:
        a, b = data[t]
        dt, rt, et = _decompose(a, b)
        per_task.append({"task": t, "n_a": len(a), "n_b": len(b),
                         "pass_a": sum(ok for _, ok in a) / len(a), "pass_b": sum(ok for _, ok in b) / len(b),
                         "paths_a": len({p for p, _ in a}), "paths_b": len({p for p, _ in b}),
                         "delta": dt, "route": rt, "execution": et})

    shifts = route_shifts(runs_a, runs_b, level, min_branch, n_perm, seed)
    return Comparison(name_a, name_b, level, tasks, per_task, delta, ci[0], p, route, ci[1], execution, ci[2],
                      shifts)


def route_shifts(runs_a: list[Run], runs_b: list[Run], level: str = "tool", min_branch: int = 3,
                 n_perm: int = 2000, seed: int = 0) -> list[Shift]:
    """Nodes both variants reached at least 2 x min_branch times, tested for a different split over branches."""
    by_a, by_b = stats.by(runs_a, lambda r: r.task), stats.by(runs_b, lambda r: r.task)
    out = []
    for t in sorted(set(by_a) & set(by_b)):
        ta, tb = build(by_a[t], level), build(by_b[t], level)
        for node_a, prefix in ta.walk():
            node_b = tb.node(prefix)
            if node_b is None or node_a.n < 2 * min_branch or node_b.n < 2 * min_branch:
                continue
            if not node_a.children or (len(node_a.children) < 2 and set(node_a.children) == set(node_b.children)):
                continue
            total = Counter({k: c.n for k, c in node_a.children.items()})
            total.update({k: c.n for k, c in node_b.children.items()})
            keep = {k for k, c in total.items() if c >= min_branch}
            label = lambda k: k if k in keep else OTHER  # noqa: E731
            groups, labels = [], []
            for name, node in (("a", node_a), ("b", node_b)):
                for k, ch in node.children.items():
                    groups += [name] * ch.n
                    labels += [label(k)] * ch.n
            if len(set(labels)) < 2:
                continue
            pv = stats.perm_chi2(groups, labels, n_perm=n_perm, seed=seed)
            sh = lambda node: {k: v / node.n for k, v in Counter(  # noqa: E731
                label(k) for k, ch in node.children.items() for _ in range(ch.n)).items()}
            out.append(Shift(t, prefix, node_a.n, node_b.n, sh(node_a), sh(node_b), pv))
    for s, adj in zip(out, stats.holm([s.p for s in out])):
        s.p_adj = adj
    return out


def aa_split(runs: list[Run], seed: int = 0) -> tuple[list[Run], list[Run]]:
    """Split one variant's runs into two halves at random within each task, for an A/A check: any difference
    the comparison finds between the halves is noise, so it shows how often the tests fire by chance."""
    rng = random.Random(seed)
    a, b = [], []
    for t, rs in sorted(stats.by(runs, lambda r: r.task).items()):
        rs = rs[:]
        rng.shuffle(rs)
        half = len(rs) // 2
        a += rs[:half]
        b += rs[half:2 * half]
    return a, b
