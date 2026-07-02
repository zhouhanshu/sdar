# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Implement a multiprocess PPOCritic
"""

import itertools
import logging
import os

import torch
import torch.distributed
from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
from torch import nn, optim
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.utils.debug import GPUMemoryLogger
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import masked_mean
from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad_and_slice_inputs
from verl.workers.critic import BasePPOCritic
from verl.utils.device import get_device_name, get_torch_device, is_npu_available, is_cuda_available


if is_cuda_available:
    from flash_attn.bert_padding import pad_input, unpad_input, rearrange, index_first_axis
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import pad_input, unpad_input, rearrange, index_first_axis

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DataParallelPPOCritic(BasePPOCritic):
    def __init__(self, config, critic_module: nn.Module, critic_optimizer: optim.Optimizer):
        super().__init__(config=config)
        self.critic_module = critic_module
        self.critic_optimizer = critic_optimizer
        self.use_remove_padding = self.config.model.get("use_remove_padding", False)
        print(f"Critic use_remove_padding={self.use_remove_padding}")

        self.ulysses_sequence_parallel_size = self.config.get("ulysses_sequence_parallel_size", 1)
        self.device_name = get_device_name()

    def _unwrap_module(self):
        module = self.critic_module
        return getattr(module, "module", module)

    def _set_hint_value_mode(self, mode: str | None):
        module = self._unwrap_module()
        if hasattr(module, "set_hint_value_mode"):
            module.set_hint_value_mode(mode)

    def _make_hint_micro_batch(self, data):
        hint_data = dict(data)
        hint_data["input_ids"] = data["hint_input_ids"]
        hint_data["attention_mask"] = data["hint_attention_mask"]
        hint_data["position_ids"] = data["hint_position_ids"]
        return hint_data

    def _slice_values(self, tensor, response_length: int):
        values = tensor[:, -response_length - 1 : -1]
        if values.dim() == 3 and values.size(-1) == 1:
            values = values.squeeze(-1)
        return values

    def _forward_micro_batch(self, micro_batch, return_aux: bool = False):
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0)

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)
                model_kwargs = {}
                if "skill_ids" in micro_batch:
                    if self.ulysses_sequence_parallel_size > 1:
                        raise NotImplementedError("skill residual critic with remove_padding does not support sequence parallel yet")
                    skill_ids = micro_batch["skill_ids"]
                    skill_ids_expanded = skill_ids.unsqueeze(1).expand(batch, seqlen)
                    skill_ids_rmpad = index_first_axis(
                        rearrange(skill_ids_expanded.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)
                    model_kwargs["skill_ids"] = skill_ids_rmpad

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids, "c b s ... -> (b s) c ..."), indices
                    ).transpose(0, 1).unsqueeze(1)  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                # pad and slice the inputs if sp > 1
                if self.ulysses_sequence_parallel_size > 1:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(input_ids_rmpad, position_ids_rmpad, sp_size=self.ulysses_sequence_parallel_size)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                output = self.critic_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    **model_kwargs,
                    use_cache=False,
                )  # prevent model thinks we are generating

                def restore_values(rmpad_logits):
                    rmpad_values = rmpad_logits.squeeze(0)
                    if self.ulysses_sequence_parallel_size > 1:
                        rmpad_values = gather_outpus_and_unpad(
                            rmpad_values, gather_dim=0, unpad_dim=0, padding_size=pad_size
                        )
                    values = pad_input(rmpad_values, indices=indices, batch=batch, seqlen=seqlen)
                    if values.dim() == 3 and values.size(-1) == 1:
                        values = values.squeeze(-1)
                    return values[:, -response_length - 1 : -1]

                values = restore_values(output.logits)
                aux = {}
                if hasattr(output, "base_logits"):
                    aux["base_values"] = restore_values(output.base_logits)
                if hasattr(output, "residual_logits"):
                    aux["residual_values"] = restore_values(output.residual_logits)
            else:
                model_kwargs = {}
                if "skill_ids" in micro_batch:
                    model_kwargs["skill_ids"] = micro_batch["skill_ids"]
                output = self.critic_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    **model_kwargs,
                    use_cache=False,
                )  # prevent model thinks we are generating
                values = self._slice_values(output.logits, response_length)
                aux = {}
                if hasattr(output, "base_logits"):
                    aux["base_values"] = self._slice_values(output.base_logits, response_length)
                if hasattr(output, "residual_logits"):
                    aux["residual_values"] = self._slice_values(output.residual_logits, response_length)
            if return_aux:
                return values, aux
            return values

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.critic_module, FSDP):
            grad_norm = self.critic_module.clip_grad_norm_(self.config.grad_clip)
        elif isinstance(self.critic_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.critic_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.critic_module.parameters(), max_norm=self.config.grad_clip)

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: grad_norm is not finite: {grad_norm}")
            self.critic_optimizer.zero_grad()
        else:
            self.critic_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp critic", logger=logger)
    def compute_values(self, data: DataProto) -> torch.Tensor:
        self.critic_module.eval()
        self._set_hint_value_mode(data.meta_info.get("hint_value_eval_mode", "normal"))
        micro_batch_size = data.meta_info["micro_batch_size"]
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        if "skill_ids" in data.batch:
            select_keys.append("skill_ids")
        batch = data.select(batch_keys=select_keys).batch
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_micro_batches = data.batch.batch_size[0] // micro_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
        elif use_dynamic_bsz:
            # split using dynamic bsz
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)

        values_lst = []
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}

            with torch.no_grad():
                values = self._forward_micro_batch(micro_batch)
            values_lst.append(values)
        values = torch.concat(values_lst, dim=0)
        responses = data.batch["responses"]
        attention_mask = data.batch["attention_mask"]
        response_length = responses.size(1)

        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == values.size(0), f"{len(indices)} vs. {values.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            values = values[revert_indices]
        values = values * attention_mask[:, -response_length - 1 : -1]
        self._set_hint_value_mode("normal")
        return values

    @GPUMemoryLogger(role="dp critic", logger=logger)
    def update_critic(self, data: DataProto):
        # make sure we are in training mode
        self.critic_module.train()
        metrics = {}

        select_keys = ["input_ids", "responses", "attention_mask", "position_ids", "values", "returns"]
        for key in ("hint_input_ids", "hint_attention_mask", "hint_position_ids", "base_values_for_clip", "base_returns"):
            if key in data.batch:
                select_keys.append(key)
        if "skill_ids" in data.batch:
            select_keys.append("skill_ids")
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        for epoch in range(self.config.ppo_epochs):
            for batch_idx, data in enumerate(dataloader):
                # split batch into micro_batches
                mini_batch = data
                if has_multi_modal_inputs:
                    num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu

                self.critic_optimizer.zero_grad()

                for data in micro_batches:
                    # Support all devices
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(get_torch_device().current_device()), **data.non_tensor_batch}
                    else:
                        data = data.to(get_torch_device().current_device())  # critic device is cpu when using offload
                    responses = data["responses"]
                    attention_mask = data["attention_mask"]
                    values = data["values"]
                    returns = data["returns"]
                    base_values_for_clip = data.get("base_values_for_clip", values)
                    base_returns = data.get("base_returns", returns)
                    response_length = responses.size(1)

                    response_mask = attention_mask[:, -response_length - 1 : -1]

                    hint_value_cfg = self.config.get("hint_value", {})
                    hint_method = hint_value_cfg.get("method", "none")
                    has_hint = hint_method != "none" and "hint_input_ids" in data
                    if has_hint:
                        base_mode = hint_value_cfg.get("base_train_mode", "normal")
                        hint_mode = hint_value_cfg.get("hint_train_mode", "normal")
                        self._set_hint_value_mode(base_mode)
                        base_vpreds, base_aux = self._forward_micro_batch(data, return_aux=True)
                        self._set_hint_value_mode(hint_mode)
                        hint_vpreds, hint_aux = self._forward_micro_batch(self._make_hint_micro_batch(data), return_aux=True)
                        self._set_hint_value_mode("normal")

                        base_vf_loss, base_vf_clipfrac = core_algos.compute_value_loss(
                            vpreds=base_vpreds,
                            values=base_values_for_clip,
                            returns=base_returns,
                            response_mask=response_mask,
                            cliprange_value=self.config.cliprange_value,
                            loss_agg_mode=self.config.loss_agg_mode,
                        )
                        hint_vf_loss, hint_vf_clipfrac = core_algos.compute_value_loss(
                            vpreds=hint_vpreds,
                            values=values,
                            returns=returns,
                            response_mask=response_mask,
                            cliprange_value=self.config.cliprange_value,
                            loss_agg_mode=self.config.loss_agg_mode,
                        )
                        base_coef = hint_value_cfg.get("base_loss_coef", 1.0)
                        hint_coef = hint_value_cfg.get("hint_loss_coef", 1.0)
                        total_vf_loss = base_coef * base_vf_loss + hint_coef * hint_vf_loss
                        anchor_loss = None
                        anchor_coef = hint_value_cfg.get("anchor_coef", 0.0)
                        if anchor_coef > 0:
                            self._set_hint_value_mode("normal")
                            normal_vpreds, _ = self._forward_micro_batch(data, return_aux=True)
                            self._set_hint_value_mode("normal")
                            anchor_loss = core_algos.agg_loss(
                                loss_mat=(normal_vpreds - base_vpreds.detach()) ** 2,
                                loss_mask=response_mask,
                                loss_agg_mode=self.config.loss_agg_mode,
                            )
                            total_vf_loss = total_vf_loss + anchor_coef * anchor_loss

                        vf_loss = hint_vf_loss
                        vf_clipfrac = hint_vf_clipfrac
                        aux = hint_aux
                        base_vf_loss_for_log = base_vf_loss
                        residual_reg = None
                    else:
                        self._set_hint_value_mode("normal")
                        vpreds, aux = self._forward_micro_batch(data, return_aux=True)

                        # assert not torch.any(torch.isnan(vpreds)).item()

                        vf_loss, vf_clipfrac = core_algos.compute_value_loss(
                            vpreds=vpreds,
                            values=values,
                            returns=returns,
                            response_mask=response_mask,
                            cliprange_value=self.config.cliprange_value,
                            loss_agg_mode=self.config.loss_agg_mode,
                        )
                        skill_residual_cfg = self.config.get("skill_residual", {})
                        base_loss_coef = skill_residual_cfg.get("base_loss_coef", 0.0)
                        residual_reg_coef = skill_residual_cfg.get("residual_reg_coef", 0.0)
                        total_vf_loss = vf_loss
                        base_vf_loss_for_log = None
                        residual_reg = None
                        if base_loss_coef > 0 and "base_values" in aux:
                            base_vf_loss_for_log = core_algos.agg_loss(
                                loss_mat=(aux["base_values"] - returns) ** 2,
                                loss_mask=response_mask,
                                loss_agg_mode=self.config.loss_agg_mode,
                            )
                            total_vf_loss = total_vf_loss + base_loss_coef * base_vf_loss_for_log
                        if residual_reg_coef > 0 and "residual_values" in aux:
                            residual_reg = masked_mean(aux["residual_values"] ** 2, response_mask)
                            total_vf_loss = total_vf_loss + residual_reg_coef * residual_reg
                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = total_vf_loss * (len(data) / self.config.ppo_mini_batch_size)
                    else:
                        loss = total_vf_loss / self.gradient_accumulation

                    loss.backward()

                    data = {
                        "critic/vf_loss": vf_loss.detach().item(),
                        "critic/vf_clipfrac": vf_clipfrac.detach().item(),
                        "critic/vpred_mean": masked_mean(hint_vpreds if has_hint else vpreds, response_mask).detach().item(),
                    }
                    if has_hint:
                        data["critic/base_vf_loss"] = base_vf_loss_for_log.detach().item()
                        data["critic/hint_vf_loss"] = hint_vf_loss.detach().item()
                        data["critic/base_vf_clipfrac"] = base_vf_clipfrac.detach().item()
                        data["critic/base_vpred_mean"] = masked_mean(base_vpreds, response_mask).detach().item()
                        data["critic/hint_vpred_mean"] = masked_mean(hint_vpreds, response_mask).detach().item()
                        if anchor_loss is not None:
                            data["critic/hint_anchor_loss"] = anchor_loss.detach().item()
                    if "base_values" in aux:
                        data["critic/base_vpred_mean"] = masked_mean(aux["base_values"], response_mask).detach().item()
                    if "residual_values" in aux:
                        data["critic/skill_residual_mean"] = masked_mean(aux["residual_values"], response_mask).detach().item()
                        data["critic/skill_residual_abs_mean"] = masked_mean(aux["residual_values"].abs(), response_mask).detach().item()
                    if (not has_hint) and base_vf_loss_for_log is not None:
                        data["critic/base_vf_loss"] = base_vf_loss_for_log.detach().item()
                    if residual_reg is not None:
                        data["critic/skill_residual_reg"] = residual_reg.detach().item()

                    append_to_dict(metrics, data)

                grad_norm = self._optimizer_step()
                data = {"critic/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, data)
        self.critic_optimizer.zero_grad()
        return metrics
