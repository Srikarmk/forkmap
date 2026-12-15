"""Turn a LangChain / LangGraph message list into a forkmap run. Duck-typed, so forkmap doesn't depend on
LangChain: anything with `.type` and, for AI messages, `.tool_calls` works.

    res = await agent.ainvoke({"messages": [...]})
    run = from_messages(res["messages"], task="dep-park", variant="prompt-v2", passed=grade(res), run="seed-3")
"""

from __future__ import annotations

from ..trace import Run, Step

USER_TURN = "(user turn)"


def from_messages(messages: list, task: str, variant: str, passed: bool | None = None, run: str = "",
                  error: str | None = None, meta: dict | None = None) -> Run:
    steps: list[Step] = []
    ai = []
    seen_human = False
    for m in messages:
        kind = getattr(m, "type", "")
        if kind == "ai":
            ai.append(m)
            steps += [Step(c["name"], dict(c.get("args") or {})) for c in getattr(m, "tool_calls", []) or []]
        elif kind == "human":
            if seen_human:  # a later human turn (a retry or a middleware note) is part of the path
                steps.append(Step(USER_TURN))
            seen_human = True
    capped = any((getattr(m, "response_metadata", None) or {}).get("done_reason") in ("length", "max_tokens")
                 or (getattr(m, "response_metadata", None) or {}).get("stop_reason") == "max_tokens" for m in ai)
    if error:
        end = "error"
    elif capped or not ai or ai[-1].tool_calls or not str(ai[-1].content).strip():
        end = "limit"
    else:
        end = "answer"
    m = dict(meta or {})
    if error:
        m["error"] = error
    return Run(task, variant, steps, end=end, passed=passed, run=run, meta=m)
