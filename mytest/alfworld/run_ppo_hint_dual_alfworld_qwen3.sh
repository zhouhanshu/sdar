set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HINT_VALUE_METHOD=dual_priv
export HINT_VALUE_EXPERIMENT_NAME=ppo_hint_dual_qwen3_1.7b_mix0.5_flashinfer
export HINT_VALUE_EVAL_MODE=dual_hint
export HINT_VALUE_BASE_TRAIN_MODE=normal
export HINT_VALUE_HINT_TRAIN_MODE=dual_hint
export HINT_VALUE_ADVANTAGE_MIX=${HINT_VALUE_ADVANTAGE_MIX:-0.5}
exec bash "$SCRIPT_DIR/run_ppo_hint_value_alfworld_qwen3.sh" "$@"
