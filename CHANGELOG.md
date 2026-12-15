# Changelog

## 0.1.0 (2026-12-15)

First release.

- `forkmap map`: one path tree per task, forks with at least 3 runs per branch, a Fisher or permutation test
  per fork, Holm correction over every fork of a variant.
- `forkmap compare`: pass-rate change with a two-level bootstrap interval and a stratified permutation p,
  split exactly into a route term and an execution term, and the decision points where routes moved.
- `forkmap aa`: how often those tests fire on random halves of the same runs.
- `forkmap report`: one self-contained HTML file with a path map per task.
- `forkmap proxy`: records runs from any agent by sitting between it and the Anthropic, OpenAI-compatible or
  Ollama API.
- `forkmap.integrations.langchain.from_messages` and `forkmap.sample` for Python agents.
- The transit study: 3,534 runs, six predictions written before the runs, results in `studies/transit`.
