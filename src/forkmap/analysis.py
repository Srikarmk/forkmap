"""Summaries shared by the command line and the HTML report."""

from __future__ import annotations

from dataclasses import dataclass

from . import stats
from .canon import END, is_end
from .trace import Run
from .tree import Fork, Tree, adjust, build, forks


@dataclass
class TaskMap:
    tree: Tree
    forks: list[Fork]
    passes: int
    graded: int

    @property
    def rate(self) -> float:
        return self.passes / self.graded if self.graded else float("nan")

    @property
    def ci(self) -> tuple[float, float]:
        return stats.wilson(self.passes, self.graded)

    @property
    def n_paths(self) -> int:
        return len(self.tree.paths())

    @property
    def top_share(self) -> float:
        ps = self.tree.paths()
        return len(ps[0][1]) / self.tree.root.n if ps else 0.0


def variant_maps(runs: list[Run], level: str = "args", min_branch: int = 3, n_perm: int = 5000,
                 seed: int = 0) -> dict[str, list[TaskMap]]:
    """One map per (variant, task), with fork p-values Holm-adjusted over all forks of the variant."""
    out = {}
    for v, vr in sorted(stats.by(runs, lambda r: r.variant).items()):
        maps = []
        for t, tr in sorted(stats.by(vr, lambda r: r.task).items()):
            tree = build(tr, level)
            maps.append(TaskMap(tree, forks(tree, min_branch, n_perm, seed), *tree.passed(tree.root.runs)))
        adjust([f for m in maps for f in m.forks])
        out[v] = maps
    return out


def short(tok: str, width: int = 60) -> str:
    if is_end(tok):
        return "end: " + tok[len(END):]
    return tok if len(tok) <= width else tok[: width - 1] + "…"


def describe_fork(f: Fork) -> str:
    where = "at the first step" if not f.prefix else f"after {' → '.join(short(t, 40) for t in f.prefix)}"
    parts = [f"{short(b.token)}: {b.n} runs, {b.passes}/{b.graded} pass" for b in f.branches]
    return f"{where}\n      " + "\n      ".join(parts)
