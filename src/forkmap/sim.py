"""Simulated agents with known branch odds, to check that forkmap finds forks that exist and stays quiet
when nothing changed. A spec is a tree:

    {"branches": {"search": (0.7, {...}), "answer": (0.3, {"pass": 0.2})}}

Each branch is (probability, subtree). A subtree with no "branches" ends the run with an answer and passes
with probability "pass". A branch named "error" or "limit" ends the run that way.
"""

from __future__ import annotations

import random

from .trace import ENDS, Run, Step


def simulate(spec: dict, n: int, task: str = "t", variant: str = "v", seed: int = 0,
             max_steps: int = 20) -> list[Run]:
    rng = random.Random(seed)
    runs = []
    for i in range(n):
        node, steps, end = spec, [], "answer"
        while "branches" in node and len(steps) < max_steps:
            names = list(node["branches"])
            probs = [node["branches"][k][0] for k in names]
            pick = rng.choices(names, weights=probs)[0]
            node = node["branches"][pick][1]
            if pick in ENDS:
                end = pick
                break
            steps.append(Step(pick))
        p = node.get("pass", 0.0)
        runs.append(Run(task, variant, steps, end=end, passed=rng.random() < p, run=f"sim-{seed}-{i}"))
    return runs
