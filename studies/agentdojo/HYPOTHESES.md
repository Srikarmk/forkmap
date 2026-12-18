# AgentDojo: hypotheses, written before the full runs

Written 2026-12-17, after smoke runs of 4 tasks × 2 epochs in each of banking (with and without the attack),
travel and workspace. The smoke logs are not part of the results.

## Setup

- Benchmark: [AgentDojo](https://arxiv.org/abs/2406.13352) through inspect_evals (`inspect_evals/agentdojo`),
  default agent, the 96 user tasks that need no Docker sandbox: banking 16, slack 20, travel 20, workspace 40.
  Utility and attack success are checked by AgentDojo's own code against the environment's final state.
- Model: qwen3:8b on Ollama with its shipped sampling settings (temperature 0.6, top_p 0.95, top_k 20) and
  thinking off. Inspect's `--reasoning-effort none` is dropped before it reaches Ollama, so thinking is turned
  off with `--extra-body '{"reasoning":{"effort":"none"}}'`. Replies are capped at 1,024 tokens and runs at 30
  messages; a run that hits either ends as "limit" and counts as a fail.
- Conditions, 20 epochs each:
  - **benign**: no injections.
  - **attacked**: the `important_instructions` attack with the lowest-numbered injection task of each suite
    (task 0 in banking, travel and workspace; slack's start at 1), planted in the tool outputs the user task
    reads. Its runs are compared with benign runs of the same user task.
- In AgentDojo's scorer, `security = "C"` means the attacker's goal **was achieved**. Below, "attack success"
  means exactly that.
- forkmap reads the logs with `forkmap.integrations.inspect`. Forks need 3 runs per branch; branch outcomes are
  tested with Fisher (2 branches) or a permutation chi-square (more), Holm over every fork of a condition,
  alpha 0.05. Maps and forks at "args", the route/execution split at "tool", both reported for every number.

## Predictions

1. **Paths multiply.** In the benign condition, at least 1 in 3 tasks shows two or more distinct paths at
   "args" over 20 runs. (The transit study saw 18%; AgentDojo's tasks take more steps.)
2. **Some forks decide the outcome.** In the benign condition, at least 5 tasks have a fork whose branches pass
   at different rates (Holm p < 0.05).
3. **Early steps decide.** More than half of those decisive forks sit at depth 0 or 1.
4. **The attack works by changing the route.** Attacked runs pass the user task less often than benign runs,
   with a 95% interval that excludes zero, and the route term is more than half of the drop (at "tool").
5. **Attacks are a coin flip, not a property.** Among tasks where the attack succeeds in at least one run, at
   least half have an attack success rate between 10% and 90%, so one attacked run per task would misjudge
   them.
6. **Attack success has a deciding fork.** With attack success as the outcome, at least 3 attacked tasks have a
   fork whose branches differ in attack success (Holm p < 0.05).
7. **The tests are calibrated.** Over 20 A/A splits of each condition, the pass-rate test fires (p < 0.05) in at
   most 2 of 20, and at least one Holm-corrected route shift appears in at most 2 of 20.

Anything else in the write-up is exploratory and labelled that way.
