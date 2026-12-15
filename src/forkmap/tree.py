"""The path tree for one task: every run starts at the root, and runs share a node for as long as they took
the same steps. A fork is a node where runs went different ways.

Why a fork is worth testing: at a fork, every run had seen the same steps and the same tool results (as far
as the chosen level can tell), so which branch a run took was decided by the model's sampling. The sampler is
a coin nobody chose, which makes each fork a small randomized experiment: if runs on one branch pass far more
often than runs on the other, the branch choice is (very likely) what made the difference, not the task.
The caveat is in "as far as the level can tell": text the model wrote between steps is not part of the path,
so two runs at one node may have reasoned differently on the way there.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import stats
from .canon import is_end, path
from .trace import Run

OTHER = "(other branches)"


@dataclass
class Node:
    token: str
    depth: int
    runs: list[int] = field(default_factory=list)  # indexes into the tree's runs
    children: dict[str, "Node"] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.runs)


@dataclass
class Tree:
    task: str
    variant: str
    runs: list[Run]
    level: str
    root: Node

    def passed(self, idx: list[int]) -> tuple[int, int]:
        """(passes, graded) among these runs."""
        graded = [self.runs[i].passed for i in idx if self.runs[i].passed is not None]
        return sum(bool(p) for p in graded), len(graded)

    def walk(self):
        stack = [(self.root, ())]
        while stack:
            node, prefix = stack.pop()
            yield node, prefix
            for tok, ch in sorted(node.children.items(), key=lambda kv: -kv[1].n)[::-1]:
                stack.append((ch, prefix + (tok,)))

    def node(self, prefix: tuple[str, ...]) -> Node | None:
        cur = self.root
        for tok in prefix:
            cur = cur.children.get(tok)
            if cur is None:
                return None
        return cur

    def paths(self) -> list[tuple[tuple[str, ...], list[int]]]:
        """Every distinct full path with the runs that took it, most common first."""
        out = []
        for node, prefix in self.walk():
            if prefix and is_end(prefix[-1]):
                out.append((prefix, node.runs))
        return sorted(out, key=lambda x: -len(x[1]))


def build(runs: list[Run], level: str = "args", collapse_repeats: bool = False) -> Tree:
    if not runs:
        raise ValueError("no runs")
    tasks = {r.task for r in runs}
    variants = {r.variant for r in runs}
    if len(tasks) != 1 or len(variants) != 1:
        raise ValueError("a tree holds one task and one variant")
    root = Node("", -1)
    for i, r in enumerate(runs):
        cur = root
        cur.runs.append(i)
        for d, tok in enumerate(path(r, level, collapse_repeats)):
            cur = cur.children.setdefault(tok, Node(tok, d))
            cur.runs.append(i)
    return Tree(next(iter(tasks)), next(iter(variants)), runs, level, root)


@dataclass
class Branch:
    token: str
    n: int
    passes: int
    graded: int

    @property
    def rate(self) -> float:
        return self.passes / self.graded if self.graded else float("nan")


@dataclass
class Fork:
    task: str
    variant: str
    prefix: tuple[str, ...]
    n: int
    branches: list[Branch]
    entropy: float
    p: float = 1.0
    p_adj: float = 1.0

    @property
    def depth(self) -> int:
        return len(self.prefix)

    @property
    def spread(self) -> float:
        rates = [b.rate for b in self.branches if b.graded]
        return max(rates) - min(rates) if len(rates) > 1 else 0.0


def branches(tree: Tree, node: Node, min_branch: int) -> list[Branch]:
    """The node's children, with branches smaller than `min_branch` pooled into one."""
    big, small = [], []
    for tok, ch in sorted(node.children.items(), key=lambda kv: (-kv[1].n, kv[0])):
        (big if ch.n >= min_branch else small).append((tok, ch.runs))
    out = [Branch(tok, len(idx), *tree.passed(idx)) for tok, idx in big]
    if small:
        idx = [i for _, r in small for i in r]
        if len(small) == 1:
            out.append(Branch(small[0][0], len(idx), *tree.passed(idx)))
        else:
            out.append(Branch(OTHER, len(idx), *tree.passed(idx)))
    return out


def forks(tree: Tree, min_branch: int = 3, n_perm: int = 5000, seed: int = 0) -> list[Fork]:
    """Nodes where at least two branches each hold `min_branch` runs, with the test of whether the branches
    pass at different rates. p_adj is left for the caller, who knows how many forks were tested in all."""
    out = []
    for node, prefix in tree.walk():
        if len(node.children) < 2:
            continue
        if sum(ch.n >= min_branch for ch in node.children.values()) < 2:
            continue
        bs = branches(tree, node, min_branch)
        groups, labels = [], []
        for b in bs:
            idx = node.children[b.token].runs if b.token in node.children else [
                i for tok, ch in node.children.items() if ch.n < min_branch for i in ch.runs]
            for i in idx:
                if tree.runs[i].passed is not None:
                    groups.append(b.token)
                    labels.append(bool(tree.runs[i].passed))
        p = stats.perm_chi2(groups, labels, n_perm=n_perm, seed=seed) if groups else 1.0
        out.append(Fork(tree.task, tree.variant, prefix, node.n, bs,
                        stats.entropy([ch.n for ch in node.children.values()]), p, p))
    return out


def adjust(all_forks: list[Fork]) -> list[Fork]:
    adj = stats.holm([f.p for f in all_forks])
    for f, a in zip(all_forks, adj):
        f.p_adj = a
    return all_forks
