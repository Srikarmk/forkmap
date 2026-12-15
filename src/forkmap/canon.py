"""Turn a step into the token the tree branches on.

How finely to compare steps is the one choice that changes every result, so it is explicit:

- "tool": the tool's name only. Two runs that both called `next_departures` are on the same branch.
- "keys": the name and which arguments were given, not their values.
- "args": the name and the arguments, normalized (keys sorted, strings lower-cased and whitespace collapsed,
  floats rounded to 4 places), so `{"stop": "Park  Street"}` and `{"stop": "park street"}` match.

The end of a run is a step too ("answer", "error" or "limit"), so runs that stop at different points branch.
"""

from __future__ import annotations

import json
import re

from .trace import Run, Step

LEVELS = ("tool", "keys", "args")
END = "■ "  # prefix for end tokens, so a tool can't be named like one


def _norm(v):
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().lower())
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, dict):
        return {str(k): _norm(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0])) if x is not None}
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    return v


def token(step: Step, level: str = "args") -> str:
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    if level == "tool":
        return step.tool
    args = _norm(step.args)
    if level == "keys":
        return f"{step.tool}({', '.join(args)})"
    inner = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v}"
                      for k, v in args.items())
    return f"{step.tool}({inner})"


def path(run: Run, level: str = "args", collapse_repeats: bool = False) -> tuple[str, ...]:
    toks = [token(s, level) for s in run.steps]
    if collapse_repeats:
        toks = [t for i, t in enumerate(toks) if i == 0 or t != toks[i - 1]]
    return (*toks, END + run.end)


def is_end(tok: str) -> bool:
    return tok.startswith(END)
