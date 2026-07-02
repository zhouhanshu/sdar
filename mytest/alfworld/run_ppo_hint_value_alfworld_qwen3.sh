set -e
set -x

ENGINE=${ENGINE:-vllm}
if [[ $# -gt 0 && "$1" != *=* && "$1" != --* ]]; then
    ENGINE="$1"
    shift
fi

source $(conda info --base)/etc/profile.d/conda.sh
conda activate sdar
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

SWANLAB_ENV_FILE=${SWANLAB_ENV_FILE:-/mnt/afs/zhouhanshu/.secrets/swanlab.env}
_xtrace_was_on=0
case "$-" in
    *x*) _xtrace_was_on=1; set +x ;;
esac
if [[ -f "$SWANLAB_ENV_FILE" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$SWANLAB_ENV_FILE"
    set +a
fi
if [[ "$_xtrace_was_on" == 1 ]]; then
    set -x
fi
unset _xtrace_was_on

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export HYDRA_FULL_ERROR=${HYDRA_FULL_ERROR:-1}
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-1}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0}
export FLASHINFER_NVCC_THREADS=${FLASHINFER_NVCC_THREADS:-1}
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-/tmp/zhouhanshu/cache/flashinfer-${HOSTNAME:-node}}
export FLASHINFER_CUBIN_DIR=${FLASHINFER_CUBIN_DIR:-$FLASHINFER_WORKSPACE_BASE/cubins}
mkdir -p "$FLASHINFER_WORKSPACE_BASE" "$FLASHINFER_CUBIN_DIR"

prewarm_flashinfer_sampler() {
    local flag
    flag="$(printf '%s' "$VLLM_USE_FLASHINFER_SAMPLER" | tr '[:upper:]' '[:lower:]')"
    if [[ "$ENGINE" != "vllm" || "$flag" == "0" || "$flag" == "false" ]]; then
        return 0
    fi

    python3 - <<'PY'
import torch
import flashinfer
from flashinfer.jit import env as jit_env
import flashinfer.sampling as sampling

print("Prewarming FlashInfer sampler JIT")
print(f"flashinfer={getattr(flashinfer, '__version__', 'unknown')}")
print(f"workspace={jit_env.FLASHINFER_WORKSPACE_DIR}")
print(f"jit_dir={jit_env.FLASHINFER_JIT_DIR}")
print(f"cubin_dir={jit_env.FLASHINFER_CUBIN_DIR}")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required to prewarm FlashInfer sampler")

torch.manual_seed(0)
with torch.cuda.device(0):
    logits = torch.randn(4, 1024, device="cuda", dtype=torch.float32)
    top_k = torch.full((4,), 50, device="cuda", dtype=torch.int32)
    top_p = torch.full((4,), 0.95, device="cuda", dtype=torch.float32)
    out = sampling.top_k_top_p_sampling_from_logits(logits, top_k, top_p)
    torch.cuda.synchronize()
print(f"FlashInfer sampler prewarm ok: {out.detach().cpu().tolist()[:2]}")
PY
}

prewarm_flashinfer_sampler

num_cpus_per_env_worker=0.1
ray_num_cpus=${RAY_NUM_CPUS:-128}
n_gpus_per_node=${N_GPUS_PER_NODE:-8}
rollout_tp_size=${ROLLOUT_TP_SIZE:-2}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-256}
actor_ppo_micro_batch_size_per_gpu=${ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU:-32}
rollout_log_prob_micro_batch_size_per_gpu=${ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-32}
ref_log_prob_micro_batch_size_per_gpu=${REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-32}
critic_ppo_micro_batch_size_per_gpu=${CRITIC_PPO_MICRO_BATCH_SIZE_PER_GPU:-16}
actor_ppo_max_token_len_per_gpu=${ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU:-16384}
critic_ppo_max_token_len_per_gpu=${CRITIC_PPO_MAX_TOKEN_LEN_PER_GPU:-32768}
rollout_gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}

train_data_size=256
val_data_size=128
rollout_n=1

hint_value_method=${HINT_VALUE_METHOD:?HINT_VALUE_METHOD is required}
experiment_name=${HINT_VALUE_EXPERIMENT_NAME:?HINT_VALUE_EXPERIMENT_NAME is required}
hint_value_eval_mode=${HINT_VALUE_EVAL_MODE:?HINT_VALUE_EVAL_MODE is required}
hint_value_base_train_mode=${HINT_VALUE_BASE_TRAIN_MODE:-normal}
hint_value_hint_train_mode=${HINT_VALUE_HINT_TRAIN_MODE:-$hint_value_eval_mode}
hint_value_hidden_dim=${HINT_VALUE_HIDDEN_DIM:-256}
hint_value_alpha=${HINT_VALUE_ALPHA:-0.1}
hint_value_clip=${HINT_VALUE_CLIP:-2.0}
hint_value_base_loss_coef=${HINT_VALUE_BASE_LOSS_COEF:-1.0}
hint_value_hint_loss_coef=${HINT_VALUE_HINT_LOSS_COEF:-1.0}
hint_value_anchor_coef=${HINT_VALUE_ANCHOR_COEF:-0.0}
hint_value_advantage_mix=${HINT_VALUE_ADVANTAGE_MIX:-1.0}
skill_all=${HINT_VALUE_SKILL_ALL:-false}

export ALFWORLD_DATA=/mnt/afs/zhouhanshu/data/alfworld
export VERL_AGENT_DATA=${VERL_AGENT_DATA:-/mnt/afs/zhouhanshu/data/verl-agent/alfworld_ppo256}
export SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-/mnt/afs/zhouhanshu/test2/SDAR/mytest/swanlog}
export SWANLAB_MODE=${SWANLAB_MODE:-cloud}
export RAY_USE_MULTIPROCESSING_CPU_COUNT=1
mkdir -p "$VERL_AGENT_DATA/text"

if [[ ! -f "$VERL_AGENT_DATA/text/train.parquet" || ! -f "$VERL_AGENT_DATA/text/test.parquet" ]]; then
    python3 "$SCRIPT_DIR/prepare_text_parquet.py" \
        --local_dir "$VERL_AGENT_DATA" \
        --train_data_size $train_data_size \
        --val_data_size $val_data_size
fi

python3 -m verl.trainer.main_hint_value \
    algorithm.adv_estimator=gae \
    data.train_files=$VERL_AGENT_DATA/text/train.parquet \
    data.val_files=$VERL_AGENT_DATA/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=False \
    data.truncation='error' \
    data.return_raw_chat=True \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    actor_rollout_ref.model.path=/mnt/afs/zhouhanshu/models/Qwen3-1.7B \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$actor_ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$actor_ppo_max_token_len_per_gpu \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$rollout_log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$rollout_tp_size \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=$rollout_gpu_memory_utilization \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.temperature=0.7 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$ref_log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    critic.optim.lr=1e-5 \
    critic.model.path=/mnt/afs/zhouhanshu/models/Qwen3-1.7B \
    critic.model.use_remove_padding=True \
    critic.model.enable_gradient_checkpointing=True \
    critic.use_dynamic_bsz=True \
    critic.ppo_micro_batch_size_per_gpu=$critic_ppo_micro_batch_size_per_gpu \
    critic.ppo_max_token_len_per_gpu=$critic_ppo_max_token_len_per_gpu \
    critic.model.fsdp_config.param_offload=False \
    critic.model.fsdp_config.optimizer_offload=False \
    +critic.hint_value.enabled=true \
    +critic.hint_value.method=$hint_value_method \
    +critic.hint_value.hidden_dim=$hint_value_hidden_dim \
    +critic.hint_value.alpha=$hint_value_alpha \
    +critic.hint_value.correction_clip=$hint_value_clip \
    +critic.hint_value.base_train_mode=$hint_value_base_train_mode \
    +critic.hint_value.hint_train_mode=$hint_value_hint_train_mode \
    +critic.hint_value.base_loss_coef=$hint_value_base_loss_coef \
    +critic.hint_value.hint_loss_coef=$hint_value_hint_loss_coef \
    +critic.hint_value.anchor_coef=$hint_value_anchor_coef \
    algorithm.gamma=1.0 \
    algorithm.lam=1.0 \
    algorithm.use_kl_in_reward=True \
    algorithm.kl_ctrl.kl_coef=0.01 \
    algorithm.kl_penalty=low_var_kl \
    +algorithm.hint_value.method=$hint_value_method \
    +algorithm.hint_value.eval_mode=$hint_value_eval_mode \
    +algorithm.hint_value.advantage_mix=$hint_value_advantage_mix \
    +algorithm.hint_value.skills_dir=skills/alfworld \
    +algorithm.hint_value.skill_all=$skill_all \
    ray_init.num_cpus=$ray_num_cpus \
    env.env_name=alfworld/AlfredTWEnv \
    env.seed=0 \
    env.max_steps=50 \
    +env.alfworld.actor_init_batch_size=32 \
    +env.alfworld.actor_init_sleep=0.0 \
    env.rollout.n=$rollout_n \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    trainer.critic_warmup=0 \
    trainer.balance_batch=True \
    trainer.logger=['console','swanlab'] \
    trainer.project_name='verl_agent_alfworld' \
    trainer.experiment_name=$experiment_name \
    trainer.n_gpus_per_node=$n_gpus_per_node \
    trainer.ray_wait_register_center_timeout=600 \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=5 \
    trainer.total_epochs=150 \
    trainer.val_before_train=True $@
