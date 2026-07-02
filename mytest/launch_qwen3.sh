#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  bash mytest/launch_qwen3.sh <algorithm> <task> [engine] [extra_args...]

Algorithms:
  sdar
  grpo
  grpo_opsd
  rlsd
  opsd

Tasks:
  alfworld
  search
  webshop

Examples:
  bash mytest/launch_qwen3.sh grpo alfworld
  bash mytest/launch_qwen3.sh sdar search vllm trainer.val_before_train=False
USAGE
}

if [[ $# -lt 2 ]]; then
  usage
  exit 2
fi

algorithm="$1"
task="$2"
engine="${3:-vllm}"

case "$algorithm" in
  sdar|grpo|grpo_opsd|rlsd|opsd) ;;
  *)
    echo "Unsupported algorithm: $algorithm" >&2
    usage
    exit 2
    ;;
esac

case "$task" in
  alfworld|search|webshop) ;;
  *)
    echo "Unsupported task: $task" >&2
    usage
    exit 2
    ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
script="$repo_root/mytest/${task}/run_${algorithm}_${task}_qwen3.sh"

if [[ ! -f "$script" ]]; then
  echo "Script not found: $script" >&2
  exit 1
fi

cd "$repo_root"

if [[ $# -gt 3 ]]; then
  exec bash "$script" "$engine" "${@:4}"
else
  exec bash "$script" "$engine"
fi
