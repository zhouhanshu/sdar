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
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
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

# PPO uses GAE and a critic instead of GRPO group-relative advantages.
# Use 256 independent trajectories per update to match the current GRPO
# effective batch size: train_data_size=32 x env.rollout.n=8.
# The PPO-specific knobs follow the public ALFWorld PPO recipe from
# pearls-lab/meow-tea-taro and verl's canonical PPO guidance: critic on,
# GAE, one rollout per prompt, KL as reward penalty, dynamic token batches.
train_data_size=256
val_data_size=128
rollout_n=1
experiment_name='ppo_skill_adv_qwen3_1.7b_a0.1'
skill_adv_alpha=${SKILL_ADV_ALPHA:-0.1}
skill_adv_correction_clip=${SKILL_ADV_CORRECTION_CLIP:-2.0}
skill_adv_conf_margin=${SKILL_ADV_CONF_MARGIN:-0.0}
skill_adv_conf_beta=${SKILL_ADV_CONF_BETA:-5.0}
skill_adv_outcome_margin=${SKILL_ADV_OUTCOME_MARGIN:-0.0}
skill_adv_outcome_beta=${SKILL_ADV_OUTCOME_BETA:-5.0}
skill_adv_renorm=${SKILL_ADV_RENORM:-true}
skill_all=${SKILL_ADV_SKILL_ALL:-false}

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

python3 -m verl.trainer.main_skill_adv \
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
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.temperature=0.7 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    critic.optim.lr=1e-5 \
    critic.model.path=/mnt/afs/zhouhanshu/models/Qwen3-1.7B \
    critic.model.use_remove_padding=True \
    critic.model.enable_gradient_checkpointing=True \
    critic.use_dynamic_bsz=True \
    critic.ppo_micro_batch_size_per_gpu=16 \
    critic.ppo_max_token_len_per_gpu=32768 \
    critic.model.fsdp_config.param_offload=False \
    critic.model.fsdp_config.optimizer_offload=False \
    algorithm.gamma=1.0 \
    algorithm.lam=1.0 \
    algorithm.use_kl_in_reward=True \
    algorithm.kl_ctrl.kl_coef=0.01 \
    algorithm.kl_penalty=low_var_kl \
    +algorithm.skill_adv.alpha=$skill_adv_alpha \
    +algorithm.skill_adv.correction_clip=$skill_adv_correction_clip \
    +algorithm.skill_adv.conf_margin=$skill_adv_conf_margin \
    +algorithm.skill_adv.conf_beta=$skill_adv_conf_beta \
    +algorithm.skill_adv.outcome_margin=$skill_adv_outcome_margin \
    +algorithm.skill_adv.outcome_beta=$skill_adv_outcome_beta \
    +algorithm.skill_adv.renorm=$skill_adv_renorm \
    +algorithm.skill_adv.skills_dir=skills/alfworld \
    +algorithm.skill_adv.skill_all=$skill_all \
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
    trainer.n_gpus_per_node=8 \
    trainer.ray_wait_register_center_timeout=600 \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=5 \
    trainer.total_epochs=150 \
    trainer.val_before_train=True $@
