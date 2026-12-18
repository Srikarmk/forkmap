"""Read Inspect eval logs (https://inspect.aisi.org.uk) as forkmap runs.

Run an Inspect task with several epochs and every epoch of a sample becomes one run of that task:

    inspect eval my_task.py --model ollama/qwen3:8b --epochs 30
    forkmap map logs/*.eval

or from Python:

    from forkmap.integrations.inspect import from_eval_log
    runs = from_eval_log("logs/....eval", variant="qwen3-8b")

Needs `inspect_ai` installed; forkmap itself still has no dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..trace import Run, Step

USER_TURN = "(user turn)"
PASS, FAIL = ("C",), ("I", "N")


def passed_from(value: Any, key: str | None = None) -> bool | None:
    """An Inspect score value as pass/fail. "C" passes; "I" and "N" fail; a partial ("P") is left ungraded.
    Numbers pass at 1 or more and booleans pass as themselves. A dict score (one scorer returning several
    metrics) needs `key` unless it holds exactly one value."""
    if isinstance(value, dict):
        if key is None:
            if len(value) != 1:
                raise ValueError(f"score has several values {sorted(value)}; say which one with key=")
            (value,) = value.values()
        else:
            value = value[key]
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value >= 1
    if isinstance(value, str):
        if value in PASS:
            return True
        if value in FAIL:
            return False
    return None


def from_sample(sample, task: str, variant: str, scorer: str | None = None, key: str | None = None,
                passed: Callable[[Any], bool | None] | None = None) -> Run:
    steps: list[Step] = []
    ai = []
    seen_user = False
    for m in sample.messages:
        if m.role == "assistant":
            ai.append(m)
            steps += [Step(c.function, dict(c.arguments or {})) for c in (m.tool_calls or [])]
        elif m.role == "user":
            if seen_user:  # a later user turn (a simulated user, a retry prompt) is part of the path
                steps.append(Step(USER_TURN))
            seen_user = True

    capped = any(getattr(getattr(e, "output", None), "stop_reason", None) == "max_tokens"
                 for e in (sample.events or []) if getattr(e, "event", "") == "model")
    if sample.error:
        end = "error"
    elif sample.limit or capped or not ai or ai[-1].tool_calls or not (ai[-1].text or "").strip():
        end = "limit"
    else:
        end = "answer"

    ok = None
    if sample.scores and not sample.error:
        name = scorer or next(iter(sample.scores))
        value = sample.scores[name].value
        ok = passed(value) if passed else passed_from(value, key)
    meta = {"epoch": sample.epoch, "seconds": sample.total_time}
    if sample.error:
        meta["error"] = sample.error.message
    if sample.limit:
        meta["limit"] = sample.limit.type
    if capped:
        meta["capped"] = True
    return Run(task, variant, steps, end=end, passed=ok, run=f"epoch-{sample.epoch}", meta=meta)


def from_eval_log(path: str | Path, variant: str | None = None, scorer: str | None = None,
                  key: str | None = None, passed: Callable[[Any], bool | None] | None = None) -> list[Run]:
    """Every sample of one log. `variant` defaults to the log's model; `scorer` to the first scorer."""
    try:
        from inspect_ai.log import read_eval_log, read_eval_log_samples
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("reading Inspect logs needs inspect_ai: pip install inspect-ai") from e
    header = read_eval_log(str(path), header_only=True)
    name = variant or header.eval.model
    return [from_sample(s, str(s.id), name, scorer, key, passed)
            for s in read_eval_log_samples(str(path), all_samples_required=False)]
