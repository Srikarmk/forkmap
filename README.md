# forkmap

Run an agent many times on the same task and forkmap shows you where its runs split, which splits decide
whether it succeeds, and, when you change a prompt or a model, whether the change moved which way the agent
goes or how well it does on the same path.

Most agent evals run each task once and report a pass rate. But an agent at any temperature above zero is a
distribution of paths: the same question can send it down three different tool sequences, and one of them
might fail every time. A single run shows you one path and hides the others.

![A path map for one task: 30 runs of a transit agent asked for the next train at Central. The runs that
asked for the Red Line alone all passed; the runs that packed every line into one argument nearly all
failed.](docs/fork-map.png)

30 runs of qwen3:8b on one question, from [the transit study](studies/transit/RESULTS.md). The first step
decides the outcome: asking for the Red Line alone passed 5 of 5, and packing every line into one argument
passed 2 of 25. [The full report](https://srikarmk.github.io/forkmap/transit.html) has all 38 tasks.

## What it gives you

**A path map per task.** Every run starts at the root and shares a node with the others for as long as they
took the same steps. Box height is the share of runs, colour is their pass rate.

**Forks that decide the outcome.** At a fork, every run had seen the same steps and the same tool results,
so which branch a run took was decided by the model's sampling, not by the task. That makes each fork a
small randomized experiment. forkmap tests whether the branches pass at different rates (Fisher's exact test,
or a permutation test for three or more branches) and corrects for the number of forks with Holm's method.

**A comparison that says why.** A task's pass rate is the sum over paths of (share of runs on the path) ×
(pass rate on the path). So a change in pass rate splits exactly into a **route** term (the new version
sends runs down different paths) and an **execution** term (it does better or worse on the same paths).
Both come with bootstrap intervals, and the nodes where the routes moved are listed and tested.

**A check on itself.** `forkmap aa` splits one variant's runs into random halves many times and reports how
often the tests fire on what is, by construction, no difference at all.

## Install

```bash
pip install forkmap        # or: uv tool install forkmap, or run once with uvx forkmap
```

Python 3.11 or later. Pure Python, no dependencies.

## Record runs

Four ways, from least to most effort:

1. **The proxy**, for an agent in any language or framework. Point its model base URL at forkmap:

   ```bash
   forkmap proxy --upstream https://api.anthropic.com --out runs.jsonl --variant prompt-v2
   ```

   It understands the Anthropic Messages API, OpenAI-compatible chat completions (including Ollama's `/v1` and
   vLLM) and Ollama's native `/api/chat`, without streaming. Runs are grouped from the conversation history
   each request carries; send `X-Forkmap-Task` and `X-Forkmap-Run` headers for exact control.

2. **From LangChain or LangGraph messages:**

   ```python
   from forkmap.integrations.langchain import from_messages
   run = from_messages(result["messages"], task="dep-park", variant="v2", passed=grade(result))
   ```

3. **From Inspect.** Run any [Inspect](https://inspect.aisi.org.uk) task with `--epochs` and point forkmap at
   the log; every epoch of a sample is one run. Needs `inspect_ai` installed.

   ```bash
   inspect eval my_task.py --model ollama/qwen3:8b --epochs 30
   forkmap map logs/*.eval
   ```

4. **Write the file yourself.** One JSON object per line:

   ```json
   {"task": "dep-park", "variant": "loop", "run": "seed-3",
    "steps": [{"tool": "next_departures", "args": {"stop": "Park Street"}}],
    "end": "answer", "passed": true}
   ```

   `end` is `answer`, `error` or `limit`. `passed` may be `null` for ungraded runs.

`forkmap.sample(agent, tasks, n, out, variant)` runs your agent function n times per task and resumes if
stopped.

## Read them

```bash
forkmap map runs.jsonl                       # per task: pass rate, paths, forks that decide the outcome
forkmap compare v1.jsonl v2.jsonl            # did v2 change the pass rate, through routes or execution?
forkmap aa runs.jsonl                        # how often the tests fire on noise
forkmap report runs.jsonl --compare v1 v2 -o report.html
```

`--level` sets how finely steps are compared: `tool` (names only), `keys` (names and which arguments) or
`args` (names and normalized argument values, the default for maps). It changes every result, so it is
always printed.

## A first study

[studies/transit](studies/transit/RESULTS.md) ran a LangChain transit agent 3,534 times over 38 tasks with
qwen3:8b and llama3.1:8b, against six predictions written before the runs. Two held, one held partly and three
failed. The comparison is the useful one: llama scored 2.2 points below qwen with an interval that includes
zero. Under that, llama gained 4.1 points by choosing better first calls and lost 6.3 by writing worse answers
from the same tool output.

## Limits

- A path is the sequence of tool calls. Text the model writes between calls is not part of it, so two runs
  on one node may have reasoned differently on the way there.
- Forks need runs. With 30 runs per task, a branch taken 10% of the time holds about 3 runs, the minimum
  forkmap tests. Rare branches are pooled.
- The randomized-experiment reading of a fork needs the tool results to be the same for every run. Against a
  live API that changes between runs, a fork can reflect the world rather than the model.
- The route/execution split depends on the level: at `args`, rare paths are often unique to one variant and
  count as route change.
