"""Runs and steps: the one format every recorder writes and every analysis reads.

A run file is JSON Lines, one run per line:

    {"task": "dep-park", "variant": "loop", "run": "seed-3",
     "steps": [{"tool": "next_departures", "args": {"stop": "Park Street"}}],
     "end": "answer", "passed": true}

`steps` are the actions the agent took, in order (tool calls; text the model wrote between them is not a step).
`end` says how the run stopped: "answer", "error" or "limit" (it hit a step or call cap). `passed` is the
task's verdict, or null when the run hasn't been graded. Anything else goes in `meta` and is carried along.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

ENDS = ("answer", "error", "limit")


@dataclass(frozen=True)
class Step:
    tool: str
    args: dict = field(default_factory=dict, hash=False, compare=False)

    def to_json(self) -> dict:
        return {"tool": self.tool, "args": self.args}


@dataclass
class Run:
    task: str
    variant: str
    steps: list[Step]
    end: str = "answer"
    passed: bool | None = None
    run: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.end not in ENDS:
            raise ValueError(f"end must be one of {ENDS}, got {self.end!r}")

    @classmethod
    def from_json(cls, d: dict) -> "Run":
        known = {"task", "variant", "steps", "end", "passed", "run", "meta"}
        meta = dict(d.get("meta") or {})
        meta.update({k: v for k, v in d.items() if k not in known})
        steps = [Step(s["tool"], dict(s.get("args") or {})) for s in d.get("steps") or []]
        return cls(task=str(d["task"]), variant=str(d.get("variant", "")), steps=steps,
                   end=d.get("end", "answer"), passed=d.get("passed"), run=str(d.get("run", "")), meta=meta)

    def to_json(self) -> dict:
        out = {"task": self.task, "variant": self.variant, "run": self.run,
               "steps": [s.to_json() for s in self.steps], "end": self.end, "passed": self.passed}
        if self.meta:
            out["meta"] = self.meta
        return out


def load(paths: str | Path | Iterable[str | Path]) -> list[Run]:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    runs = []
    for p in paths:
        if str(p).endswith(".eval"):  # an Inspect log: every epoch of a sample is one run
            from .integrations.inspect import from_eval_log
            runs += from_eval_log(p)
            continue
        with open(p) as f:
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    runs.append(Run.from_json(json.loads(line)))
                except (KeyError, ValueError, TypeError) as e:
                    raise ValueError(f"{p}:{i}: {e}") from e
    return runs


def save(runs: Iterable[Run], path: str | Path, append: bool = False) -> None:
    with open(path, "a" if append else "w") as f:
        for r in runs:
            f.write(json.dumps(r.to_json()) + "\n")
