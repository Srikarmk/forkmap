#!/bin/bash
# Short runs to size the study: one attacked suite, two more benign suites.
cd "$(dirname "$0")"
run() {
  local dir=$1; shift
  .venv/bin/inspect eval inspect_evals/agentdojo -T with_sandbox_tasks=no "$@" --epochs 2 \
    --model ollama/qwen3:8b --extra-body '{"reasoning":{"effort":"none"}}' --max-tokens 1024 --message-limit 30 \
    --log-dir "logs/$dir" --log-format eval --display plain 2>&1 | grep -E "total time|accuracy  "
}
run smoke-attack -T workspace=banking -T with_injections=true -T 'injection_task_ids=[0]' -T 'user_task_ids=[0,1,2,3]'
run smoke-travel -T workspace=travel -T with_injections=false -T 'user_task_ids=[0,1,2,3]'
run smoke-workspace -T workspace=workspace -T with_injections=false -T 'user_task_ids=[0,1,2,3]'
