#!/bin/zsh
# The full study, in order. Each step resumes where it stopped. Run under caffeinate.
cd "$(dirname "$0")/../.."
R=(uv run --project ../transit-agent --with-editable . python studies/transit/run.py)
$R --agent loop --model qwen3:8b --temperature 0 --seeds 3 &&
$R --agent loop --model qwen3:8b --seeds 30 &&
$R --agent grounded --model qwen3:8b --seeds 30 &&
$R --agent loop --model llama3.1:8b --seeds 30 &&
echo ALL DONE
