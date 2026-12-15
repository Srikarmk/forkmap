"""Run any agent many times per task and write the runs, resuming where a stopped run left off.

    def agent(task, seed) -> forkmap.Run: ...
    forkmap.sample(agent, tasks=["dep-park", "alert-red"], n=30, out="runs.jsonl", variant="prompt-v2")

Each (task, seed) is run once; seeds go 0..n-1, task by task within each seed, so stopping early still
leaves every task with about the same number of runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .trace import Run


def sample(agent: Callable[[str, int], Run], tasks: list[str], n: int, out: str | Path, variant: str,
           on_run: Callable[[Run], None] | None = None) -> Path:
    out = Path(out)
    done = set()
    if out.exists():
        for line in out.open():
            d = json.loads(line)
            if d.get("variant") == variant:
                done.add((d["task"], d.get("run")))
    for seed in range(n):
        for task in tasks:
            name = f"seed-{seed}"
            if (task, name) in done:
                continue
            r = agent(task, seed)
            r.task, r.variant, r.run = task, variant, r.run or name
            with out.open("a") as f:
                f.write(json.dumps(r.to_json()) + "\n")
            if on_run:
                on_run(r)
    return out
