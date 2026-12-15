# Transit agent: hypotheses, written before the full runs

Written 2026-12-15, after a 16-run smoke test (4 tasks x 4 seeds, qwen3:8b loop) and before any full run.
The smoke runs were deleted; none of them count toward a result.

## Setup

- Agent: transit-agent (LangChain `create_agent` over bostonmove's 7 MCP tools, 8-model-call cap), unchanged.
- World: transit-agent's recorded Boston (`world/`), 38 tasks, answers graded by its deterministic checks.
- Sampling: each run gets Ollama seed i (0..29) and the model's shipped sampling settings. qwen3:8b ships
  temperature 0.6, top_p 0.95, top_k 20; llama3.1:8b ships no settings, so Ollama's defaults apply.
- Reply cap (added before any full run): each model reply is capped at 1,024 tokens. The first full start
  showed qwen3:8b at temperature 0 looping on one reply past 4,000 tokens, which would have run to the
  16,384-token context. A run with a capped reply ends as "limit" and counts as a fail; the count of capped
  runs is reported. The 5 runs from that start were deleted.
- Variants: qwen3:8b loop (30 seeds), qwen3:8b grounded (30), llama3.1:8b loop (30), qwen3:8b loop at
  temperature 0 (3 seeds, to see whether greedy decoding is even repeatable).
- Levels: maps and forks at "args" (tool and normalized arguments); the route/execution split at "tool"
  (tool names only), because at "args" nearly every rare path is unique and the split would call all change
  "route" by construction. Both levels are reported for every number.
- Forks: a branch needs 3 runs to count; branch pass rates tested with Fisher (2 branches) or a permutation
  chi-square (more), Holm over every fork in a variant's map, alpha 0.05.

## Predictions

1. **Paths multiply.** For qwen3:8b loop, at least 1 in 3 tasks shows two or more distinct paths at "args"
   in 30 runs.
2. **Some forks decide the outcome.** Across the three sampled variants, at least 3 tasks have a fork whose
   branches pass at different rates (Holm p < 0.05).
3. **Early steps decide.** More than half of those decisive forks sit at depth 0 or 1 (the first or second
   action).
4. **A temperature-0 run is one path through the tree.** For at least 10% of tasks, qwen3:8b loop's
   temperature-0 verdict (seed 0) differs from the majority verdict of its 30 sampled runs.
5. **Models differ in where they go more than in how they finish.** qwen3:8b and llama3.1:8b (both loop)
   differ in pass rate with a 95% interval that excludes zero, and the route term is more than half of the
   difference (at "tool").
6. **The tests are calibrated.** Over 20 A/A splits of each sampled variant (random halves of its own runs),
   the pass-rate test fires (p < 0.05) in at most 2 of 20, and at least one Holm-corrected route shift
   appears in at most 2 of 20.

Anything else in the write-up is exploratory and labelled that way.
