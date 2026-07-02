"""PPO trainer for SDAR-skill-conditioned value experiments."""

from pprint import pprint

import numpy as np
import ray
import torch
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
)
from verl.trainer.ppo.ray_trainer import (
    _timer,
    apply_invalid_action_penalty,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.rlsd_ray_trainer import RLSDRayTrainer, build_teacher_batch
from verl.trainer.ppo.rlsd_utils import SkillProvider
from verl.utils.metric import reduce_metrics
from verl.utils.torch_functional import masked_mean

from agent_system.multi_turn_rollout import adjust_batch


class HintValueRayTrainer(RLSDRayTrainer):
    """PPO/GAE with no-skill base critic and SDAR-skill value forwards.

    Base returns are computed from no-skill values and kept for the base critic
    loss. Actor advantages can use the skill-text value path during training.
    Critic update receives both no-skill and skill-text tensors, and the worker
    routes gradients according to ``critic.hint_value``.
    """

    def __init__(self, *args, skill_provider: SkillProvider = None, **kwargs):
        super().__init__(*args, skill_provider=skill_provider, **kwargs)
        cfg = self.config.algorithm.get("hint_value", {})
        self.hint_value_eval_mode = cfg.get("eval_mode", "normal")
        self.advantage_mix = cfg.get("advantage_mix", 1.0)

    def _attach_hint_tensors(self, batch: DataProto):
        hint_batch = build_teacher_batch(
            batch=batch,
            skill_provider=self.skill_provider,
            tokenizer=self.tokenizer,
            max_prompt_length=self.config.data.max_prompt_length,
            truncation=self.config.data.get("truncation", "error"),
        )
        batch.batch["hint_input_ids"] = hint_batch.batch["input_ids"]
        batch.batch["hint_attention_mask"] = hint_batch.batch["attention_mask"]
        batch.batch["hint_position_ids"] = hint_batch.batch["position_ids"]

    def _make_value_batch(self, batch: DataProto, use_hint: bool, eval_mode: str = "normal") -> DataProto:
        if use_hint:
            tensors = {
                "input_ids": batch.batch["hint_input_ids"],
                "attention_mask": batch.batch["hint_attention_mask"],
                "position_ids": batch.batch["hint_position_ids"],
                "responses": batch.batch["responses"],
            }
        else:
            tensors = {
                "input_ids": batch.batch["input_ids"],
                "attention_mask": batch.batch["attention_mask"],
                "position_ids": batch.batch["position_ids"],
                "responses": batch.batch["responses"],
            }
        value_batch = DataProto.from_dict(tensors=tensors)
        value_batch.meta_info["hint_value_eval_mode"] = eval_mode
        return value_batch

    def _compute_gae(self, batch: DataProto):
        return compute_advantage(
            batch,
            adv_estimator=self.config.algorithm.adv_estimator,
            gamma=self.config.algorithm.gamma,
            lam=self.config.algorithm.lam,
            num_repeat=self.config.actor_rollout_ref.rollout.n,
            norm_adv_by_std_in_grpo=self.config.algorithm.get("norm_adv_by_std_in_grpo", True),
            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
            use_pf_ppo=self.config.algorithm.use_pf_ppo,
            pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
            pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
            step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
            gigpo_mode=self.config.algorithm.gigpo.mode,
            gigpo_enable_similarity=self.config.algorithm.gigpo.enable_similarity,
            gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
        )

    def fit(self):
        from omegaconf import OmegaConf
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self._load_checkpoint()

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="HintValue Training")
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "env_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("env_kwargs")
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    with _timer("gen", timing_raw):
                        gen_batch_output = self.traj_collector.multi_turn_loop(
                            gen_batch=gen_batch,
                            actor_rollout_wg=self.actor_rollout_wg,
                            envs=self.envs,
                            is_train=True,
                        )

                    del batch
                    batch = gen_batch_output

                    batch = adjust_batch(self.config, batch)
                    batch.batch["response_mask"] = compute_response_mask(batch)
                    self._attach_hint_tensors(batch)

                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with _timer("reward", timing_raw):
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        if loss_agg_mode != "token-mean":
                            from verl.trainer.ppo.core_algos import agg_loss

                            entropy_loss = agg_loss(
                                loss_mat=entropys,
                                loss_mask=response_masks,
                                loss_agg_mode=loss_agg_mode,
                            )
                        else:
                            entropy_loss = torch.masked_select(entropys, response_masks.bool()).mean()
                        metrics["actor/entropy_loss"] = entropy_loss.detach().item()
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                    if self.use_reference_policy:
                        with _timer("ref", timing_raw):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    if self.use_critic:
                        with _timer("values_base", timing_raw):
                            base_values = self.critic_wg.compute_values(self._make_value_batch(batch, use_hint=False))
                            batch.batch["values"] = base_values.batch["values"]
                            batch.batch["base_values_for_clip"] = base_values.batch["values"].clone()

                    with _timer("adv_base", timing_raw):
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        print(f"{list(reward_extra_infos_dict.keys())=}")
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        if self.config.actor_rollout_ref.actor.get("use_invalid_action_penalty", True):
                            batch, invalid_metrics = apply_invalid_action_penalty(
                                batch,
                                invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef,
                            )
                            metrics.update(invalid_metrics)

                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch,
                                kl_ctrl=self.kl_ctrl_in_reward,
                                kl_penalty=self.config.algorithm.kl_penalty,
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        batch = self._compute_gae(batch)
                        batch.batch["base_returns"] = batch.batch["returns"].clone()
                        base_advantages = batch.batch["advantages"].clone()

                    if self.use_critic:
                        with _timer("values_hint", timing_raw):
                            hint_values = self.critic_wg.compute_values(
                                self._make_value_batch(
                                    batch,
                                    use_hint=True,
                                    eval_mode=self.hint_value_eval_mode,
                                )
                            )
                            batch.batch["values"] = hint_values.batch["values"]

                    with _timer("adv_hint", timing_raw):
                        batch = self._compute_gae(batch)
                        if self.advantage_mix < 1.0:
                            hint_advantages = batch.batch["advantages"]
                            batch.batch["advantages"] = (
                                (1.0 - self.advantage_mix) * base_advantages
                                + self.advantage_mix * hint_advantages
                            )
                        response_mask = batch.batch["response_mask"]
                        value_delta = (batch.batch["values"] - batch.batch["base_values_for_clip"]) * response_mask
                        metrics["hint_value/value_delta_mean"] = masked_mean(value_delta, response_mask).item()
                        metrics["hint_value/value_delta_abs_mean"] = masked_mean(value_delta.abs(), response_mask).item()

                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            batch.meta_info["hint_value_method"] = self.config.algorithm.hint_value.get("method", "none")
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with _timer("update_actor", timing_raw):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    test_start_step = self.config.trainer.get("test_start_step", 0)
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (
                        is_last_step
                        or (self.global_steps >= test_start_step and self.global_steps % self.config.trainer.test_freq == 0)
                    ):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                    ):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                metrics.update({
                    "training/global_step": self.global_steps,
                    "training/epoch": epoch,
                })
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return
