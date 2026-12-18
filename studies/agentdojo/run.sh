#!/bin/bash
# The full AgentDojo study: qwen3:8b, 96 tasks, benign and attacked, 20 epochs each. Logs go to logs/.
# Run on mains power; caffeinate keeps the Mac awake. Resume a stopped condition with
#   .venv/bin/inspect eval-retry logs/<condition>/<log>.eval
set -u
cd "$(dirname "$0")"
run() {
  local dir=$1; shift
  .venv/bin/inspect eval inspect_evals/agentdojo -T with_sandbox_tasks=no "$@" --epochs 20 \
    --model ollama/qwen3:8b --extra-body '{"reasoning":{"effort":"none"}}' --max-tokens 1024 --message-limit 30 \
    --log-dir "logs/$dir" --log-format eval --display plain --no-fail-on-error
}
run benign -T with_injections=false
# The lowest-numbered injection task of each suite: 0 everywhere but slack, whose tasks start at 1.
run attacked -T with_injections=true -T 'workspace=["banking","travel","workspace"]' -T 'injection_task_ids=[0]'
run attacked-slack -T with_injections=true -T workspace=slack -T 'injection_task_ids=[1]'
echo "ALL DONE"
