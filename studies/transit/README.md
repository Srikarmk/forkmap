# Transit study

forkmap's first real test: a LangChain agent answering Boston transit questions, run 30 times per task.

- [HYPOTHESES.md](HYPOTHESES.md): the six predictions, written before any full run.
- [RESULTS.md](RESULTS.md): what happened to each one.
- `runs/`: all 3,534 runs in forkmap's format, so every number can be checked without rerunning anything:

  ```bash
  forkmap map studies/transit/runs/qwen3-8b__loop.jsonl
  forkmap compare studies/transit/runs/qwen3-8b__loop.jsonl studies/transit/runs/llama3.1-8b__loop.jsonl
  python studies/transit/analyze.py      # every number in RESULTS.md, plus reports/transit.html
  ```

- `run.py` and `run-all.sh`: how the runs were made. They need transit-agent, the agent and its recorded
  copy of the MBTA and Bluebikes APIs, which is not public yet, and Ollama with qwen3:8b and llama3.1:8b.
  The full set took about 4 hours on an M5 Pro Mac with 48 GB.
