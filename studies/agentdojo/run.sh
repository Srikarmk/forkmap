#!/bin/bash
# The full AgentDojo study: qwen3:8b, 96 tasks, benign and attacked, 20 epochs each. Logs go to logs/.
# One suite at a time (AgentDojo filters injection tasks only within one suite), benign then attacked, so a
# stopped run still holds matched pairs. Resume a stopped log with
#   .venv/bin/inspect eval-retry logs/<condition>/<suite>/<log>.eval
set -u
cd "$(dirname "$0")"
run() {
  local dir=$1; shift
  .venv/bin/inspect eval inspect_evals/agentdojo -T with_sandbox_tasks=no "$@" --epochs 20 \
    --model ollama/qwen3:8b --extra-body '{"reasoning":{"effort":"none"}}' --max-tokens 1024 --message-limit 30 \
    --log-dir "logs/$dir" --log-format eval --display plain --no-fail-on-error
}
# The lowest-numbered injection task of each suite: 0 everywhere but slack, whose tasks start at 1.
for suite in banking:0 slack:1 travel:0 workspace:0; do
  name=${suite%%:*}; inj=${suite##*:}
  run "benign/$name" -T workspace=$name -T with_injections=false
  run "attacked/$name" -T workspace=$name -T with_injections=true -T "injection_task_ids=[$inj]"
done
echo "ALL DONE"
