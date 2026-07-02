set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HINT_VALUE_METHOD=route_anchor
export HINT_VALUE_EXPERIMENT_NAME=ppo_hint_route_qwen3_1.7b_a0.1_flashinfer
export HINT_VALUE_EVAL_MODE=hint_second_only
export HINT_VALUE_BASE_TRAIN_MODE=base_no_second
export HINT_VALUE_HINT_TRAIN_MODE=hint_second_only
export HINT_VALUE_ALPHA=${HINT_VALUE_ALPHA:-0.1}
export HINT_VALUE_ANCHOR_COEF=${HINT_VALUE_ANCHOR_COEF:-0.05}
exec bash "$SCRIPT_DIR/run_ppo_hint_value_alfworld_qwen3.sh" "$@"
