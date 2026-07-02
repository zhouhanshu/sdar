#!/usr/bin/env bash
set -x
set -euo pipefail

ENGINE=${ENGINE:-vllm}
if [[ $# -gt 0 && "$1" != *=* && "$1" != --* ]]; then
    ENGINE="$1"
    shift
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate sdar-webshop
export JAVA_HOME="$CONDA_PREFIX"
export PATH="$JAVA_HOME/bin:$PATH"
if [[ -z "${JVM_PATH:-}" ]]; then
    for candidate in "$CONDA_PREFIX/lib/jvm/lib/server/libjvm.so" "$CONDA_PREFIX/lib/server/libjvm.so"; do
        if [[ -f "$candidate" ]]; then
            export JVM_PATH="$candidate"
            break
        fi
    done
fi
if [[ -z "${JVM_PATH:-}" ]]; then
    echo "ERROR: libjvm.so not found. Set JVM_PATH before launching WebShop training." >&2
    exit 1
fi
export LD_LIBRARY_PATH="$(dirname "$JVM_PATH"):${LD_LIBRARY_PATH:-}"
export _JAVA_OPTIONS="-XX:+UseSerialGC -Xss512k -Xmx1g"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export DATASETS_MAX_WORKERS=1
ulimit -u 65536

num_cpus_per_env_worker=0.1
ray_num_cpus=${RAY_NUM_CPUS:-128}
export VERL_AGENT_DATA=${VERL_AGENT_DATA:-/mnt/afs/zhouhanshu/data/verl-agent/webshop16}
export SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-/mnt/afs/zhouhanshu/test2/SDAR/mytest/swanlog}
export SWANLAB_MODE=${SWANLAB_MODE:-cloud}
export RAY_USE_MULTIPROCESSING_CPU_COUNT=1

# OPSD hyperparameters (SDAR without GRPO loss)
sdar_coef=0.01
gate_beta=5.0
skill_all=false

train_data_size=16
val_data_size=128
group_size=8
mkdir -p "$VERL_AGENT_DATA/text"
experiment_name="opsd_qwen3_1.7b_coef${sdar_coef}_beta${gate_beta}_skillall${skill_all}"

if [[ ! -f "$VERL_AGENT_DATA/text/train.parquet" || ! -f "$VERL_AGENT_DATA/text/test.parquet" ]]; then
    python3 "$REPO_ROOT/mytest/alfworld/prepare_text_parquet.py" \
        --local_dir "$VERL_AGENT_DATA" \
        --train_data_size $train_data_size \
        --val_data_size $val_data_size
fi

python3 -m verl.trainer.main_sdar \
    algorithm.adv_estimator=grpo \
    data.train_files=$VERL_AGENT_DATA/text/train.parquet \
    data.val_files=$VERL_AGENT_DATA/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=4096 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=False \
    data.truncation='error' \
    data.return_raw_chat=True \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    actor_rollout_ref.model.path=/mnt/afs/zhouhanshu/models/Qwen3-1.7B \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    +actor_rollout_ref.actor.pg_loss_coef=0 \
    +algorithm.sdar.sdar_coef=$sdar_coef \
    +algorithm.sdar.gate_beta=$gate_beta \
    +algorithm.sdar.skills_dir=skills/webshop \
    +algorithm.sdar.skill_all=$skill_all \
    ray_init.num_cpus=$ray_num_cpus \
    env.env_name=Webshop \
    env.seed=0 \
    env.max_steps=15 \
    env.webshop.use_small=True \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    +env.webshop.actor_init_batch_size=16 \
    +env.webshop.actor_init_sleep=0.2 \
    trainer.critic_warmup=0 \
    trainer.logger=['console','swanlab'] \
    trainer.project_name='verl_agent_webshopv1' \
    trainer.experiment_name=$experiment_name \
    trainer.n_gpus_per_node=8 \
    trainer.ray_wait_register_center_timeout=600 \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=5 \
    trainer.total_epochs=150 \
    trainer.val_before_train=True $@
