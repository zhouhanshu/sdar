set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HINT_VALUE_METHOD=residual
export HINT_VALUE_EXPERIMENT_NAME=ppo_hint_residual_qwen3_1.7b_a0.1_flashinfer
export HINT_VALUE_EVAL_MODE=residual_hint
export HINT_VALUE_BASE_TRAIN_MODE=normal
export HINT_VALUE_HINT_TRAIN_MODE=residual_hint
export HINT_VALUE_ALPHA=${HINT_VALUE_ALPHA:-0.1}
exec bash "$SCRIPT_DIR/run_ppo_hint_value_alfworld_qwen3.sh" "$@"
