"""Sample the transit agent many times per task and write forkmap runs.

    uv run --project ../transit-agent --with-editable . python studies/transit/run.py \
        --agent loop --model qwen3:8b --seeds 20 [--only dep-park ...] [--temperature 0]

transit-agent (a LangChain create_agent loop over bostonmove's MCP tools, answering on a recorded Boston)
runs unchanged except for its chat model: here each run gets its own Ollama seed and the model's shipped
sampling settings (qwen3:8b: temperature 0.6, top_p 0.95, top_k 20), instead of temperature 0 and seed 0.
Seed i is the same draw every time, so any run can be reproduced. The tool results come from the recording,
so two runs differ only because the model sampled differently.

One line per run in studies/transit/runs/<model>__<agent>[__t<temp>].jsonl, written as it finishes; rerunning
skips (task, seed) pairs already there.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

from forkmap.trace import Run, Step

HERE = Path(__file__).resolve().parent
GROUNDING = "(grounding retry)"
MAX_TOKENS = 1024  # per model reply; a reply that hits it ends the run as "limit"


def to_run(task, variant: str, seed: int, msgs: list, error: str | None, passed: bool | None,
           meta: dict) -> Run:
    steps = []
    for m in msgs:
        if m.type == "ai":
            steps += [Step(c["name"], dict(c["args"])) for c in m.tool_calls]
        elif m.type == "human" and m.additional_kwargs.get("grounding"):
            steps.append(Step(GROUNDING))
    ai = [m for m in msgs if m.type == "ai"]
    capped = any(m.response_metadata.get("done_reason") == "length" for m in ai)
    if error:
        end = "error"
    elif capped:
        end = "limit"
    elif ai and not ai[-1].tool_calls and str(ai[-1].content).strip():
        end = "answer"
    else:
        end = "limit"
    return Run(task.id, variant, steps, end=end, passed=passed, run=f"seed-{seed}", meta=meta)


async def main_async(a):
    import logging
    logging.getLogger("httpx").setLevel(logging.WARNING)
    sys.path.insert(0, str(Path(a.transit).resolve() / "src"))
    os.environ["BOSTONMOVE_CACHE_DIR"] = tempfile.mkdtemp()
    warnings.filterwarnings("ignore", message=".*langchain.mcp.*beta.*")
    import bostonmove.server as srv
    from langchain.mcp import MCPAdapter
    from langchain_ollama import ChatOllama

    import transit_agent.agents as agents
    from transit_agent.checks import check, tool_texts, ungrounded
    from transit_agent.tasks import TASKS
    from transit_agent.world import WORLD, Replay

    world = Path(a.world) if a.world else WORLD
    replay = Replay(world)
    srv._web = replay.web()
    truth = json.loads((world / "truth.json").read_text())
    temp_tag = "" if a.temperature is None else f"__t{a.temperature:g}"
    variant = f"{a.model}/{a.agent}{temp_tag.replace('__', '/')}"
    out = HERE / "runs" / f"{a.model.replace(':', '-')}__{a.agent}{temp_tag}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        for line in out.open():
            d = json.loads(line)
            done.add((d["task"], d["run"]))
    tasks = [t for t in TASKS if not a.only or t.id in a.only]
    seed_box = {"seed": 0}

    def chat_model(name):
        kw = {} if a.temperature is None else {"temperature": a.temperature}
        return ChatOllama(model=name, seed=seed_box["seed"], num_ctx=16384, num_predict=MAX_TOKENS, reasoning=False, **kw)

    agents.chat_model = chat_model
    async with MCPAdapter(srv.mcp) as adapter:
        tools = await adapter.list_tools()
        for seed in range(a.seeds):  # seed-major, so a stopped run still covers every task evenly
            for t in tasks:
                if (t.id, f"seed-{seed}") in done:
                    continue
                seed_box["seed"] = seed
                agent = agents.build(a.agent, a.model, tools, replay.now)
                replay.misses.clear()
                t0 = time.perf_counter()
                error, msgs = None, []
                try:
                    res = await agent.ainvoke({"messages": [{"role": "user", "content": t.question}]},
                                              {"recursion_limit": 40})
                    msgs = res["messages"]
                except Exception as e:  # noqa: BLE001
                    error = f"{type(e).__name__}: {e}"
                ai = [m for m in msgs if m.type == "ai"]
                answer = str(ai[-1].content) if ai and not ai[-1].tool_calls else ""
                passed = check(t.kind, truth[t.id], answer) if not error else False
                meta = {"capped": any(m.type == "ai" and m.response_metadata.get("done_reason") == "length"
                                      for m in msgs),
                        "model": a.model, "agent": a.agent, "seed": seed, "answer": answer,
                        "ungrounded": ungrounded(answer, tool_texts(msgs), t.question) if answer else [],
                        "tool_errors": sum(1 for m in msgs if m.type == "tool"
                                           and getattr(m, "status", "") == "error"),
                        "world_misses": list(dict.fromkeys(replay.misses)),
                        "seconds": round(time.perf_counter() - t0, 2), "error": error}
                run = to_run(t, variant, seed, msgs, error, passed, meta)
                with out.open("a") as f:
                    f.write(json.dumps(run.to_json()) + "\n")
                print(f"s{seed:<3} {t.id:22} {'PASS' if passed else 'fail'} {run.end:6} "
                      f"{len(run.steps)} steps {meta['seconds']:5.1f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="loop", choices=["loop", "grounded"])
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--world", default=None)
    ap.add_argument("--transit", default=str(HERE.parents[2] / "transit-agent"))
    print(asyncio.run(main_async(ap.parse_args())))


if __name__ == "__main__":
    main()
