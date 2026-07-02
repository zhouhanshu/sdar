# ALFWorld PPO Experiment Log

Last organized: 2026-06-30 06:20 UTC

This file only keeps the PPO-family ALFWorld experiments that should remain active in the record.

## Quick Paths

- Repo: `/mnt/afs/zhouhanshu/test2/SDAR`
- PPO baseline script: `mytest/alfworld/run_ppo_alfworld_qwen3.sh`
- PPO SkillAdv script: `mytest/alfworld/run_ppo_skill_adv_alfworld_qwen3.sh`
- PPO HintValue common script: `mytest/alfworld/run_ppo_hint_value_alfworld_qwen3.sh`
- PPO HintValue route script: `mytest/alfworld/run_ppo_hint_route_alfworld_qwen3.sh`
- PPO HintValue route 4-GPU trial script: `mytest/alfworld/run_ppo_hint_route_alfworld_qwen3_4gpu.sh`
- PPO HintValue residual script: `mytest/alfworld/run_ppo_hint_residual_alfworld_qwen3.sh`
- PPO HintValue FiLM script: `mytest/alfworld/run_ppo_hint_film_alfworld_qwen3.sh`
- PPO HintValue dual script: `mytest/alfworld/run_ppo_hint_dual_alfworld_qwen3.sh`
- Logs: `mytest/logs/alfworld/`
- Checkpoints: `checkpoints/verl_agent_alfworld/`
- Qwen3 model: `/mnt/afs/zhouhanshu/models/Qwen3-1.7B`
- ALFWorld data/parquet: `/mnt/afs/zhouhanshu/data/alfworld`, `/mnt/afs/zhouhanshu/data/verl-agent/alfworld32/text`

## Retained Experiments

| Status | Variant | Experiment name | Log | SwanLab | Latest or final val | Latest or final train | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| completed | PPO FlashInfer full1 | `ppo_qwen3_1.7b_flashinfer_full1` | `ppo_flashinfer_full1.log` | `sdttuz8b` | step 150: `success=0.59375`, `test_score=2.4352633110270583` | step 150: `success=0.559`, `reward=5.586` | `global_step_150`, tracker `150` |
| completed | PPO SkillAdv FlashInfer a0.1 | `ppo_skill_adv_qwen3_1.7b_a0.1_flashinfer` | `ppo_skill_adv_flashinfer_a01.log` | `d1v0qdsa` | step 150: `success=0.4765625`, `test_score=1.7831739023792004` | step 150: `success=0.473`, `reward=4.727` | `global_step_150`, tracker `150` |

Full SwanLab URLs:

- PPO FlashInfer full1: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/sdttuz8b`
- PPO SkillAdv FlashInfer a0.1: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/d1v0qdsa`

## PPO FlashInfer Full1

- Experiment: `ppo_qwen3_1.7b_flashinfer_full1`
- Status: completed at step 150.
- Final validation at step 150: `val/success_rate=0.59375`, `val/text/test_score=2.4352633110270583`.
- Final train metric at step 150: `episode/success_rate=0.559`, `episode/reward/mean=5.586`.
- Other final diagnostics: `critic/vf_explained_var=0.463`, `response_length/mean=65.508`, `episode/length/mean=28.695`, `training/rollout_probs_diff_mean=0.012`.
- Checkpoint: `checkpoints/verl_agent_alfworld/ppo_qwen3_1.7b_flashinfer_full1/global_step_150`; tracker is `150`.
- Note: this is the current PPO baseline for ALFWorld comparison.

## PPO SkillAdv FlashInfer A0.1

- Experiment: `ppo_skill_adv_qwen3_1.7b_a0.1_flashinfer`
- Status: completed at step 150.
- Method: actor-side advantage reshaping with skill teacher signals; this is not a critic network structure change.
- Final validation at step 150: `val/success_rate=0.4765625`, `val/text/test_score=1.7831739023792004`.
- Final train metric at step 150: `episode/success_rate=0.473`, `episode/reward/mean=4.727`.
- Other final diagnostics: `critic/vf_explained_var=0.577`, `response_length/mean=68.732`, `episode/length/mean=32.395`.
- Checkpoint: `global_step_150` only; tracker is `150`. Intermediate `global_step_50` and `global_step_100` were deleted during checkpoint cleanup.
- Note: completed, but currently weaker than the plain PPO FlashInfer full1 baseline.

## Current Interpretation

- Best retained PPO result: `ppo_qwen3_1.7b_flashinfer_full1`, val success `0.59375`, test score `2.4353`.
- Completed SkillAdv is below the plain PPO baseline: `0.47656` vs `0.59375`.

## Planned Hint-Value PPO Experiments

Implemented on 2026-06-28 for the next run batch. All four variants use SDAR-style full skill text to build a second `skill + prompt + response` critic forward. The base no-skill values are still computed separately and saved as the base critic target path.

| Variant | Experiment name | Script | Main idea |
| --- | --- | --- | --- |
| RouteAnchor | `ppo_hint_route_qwen3_1.7b_a0.1_flashinfer` | `run_ppo_hint_route_alfworld_qwen3.sh` | two-stage value head; base loss updates backbone/layer1 through detached layer2, skill loss updates only layer2; anchor keeps no-skill readout stable |
| RouteAnchor 4-GPU trial | `ppo_hint_route_qwen3_1.7b_a0.1_flashinfer_4gpu` | `run_ppo_hint_route_alfworld_qwen3_4gpu.sh` | same RouteAnchor method with 4 GPUs, rollout TP 1, smaller micro batches; intended as a code-partition trial, not the primary 8-GPU matrix |
| Residual | `ppo_hint_residual_qwen3_1.7b_a0.1_flashinfer` | `run_ppo_hint_residual_alfworld_qwen3.sh` | base critic is normal; skill forward trains a residual value correction head on detached features |
| FiLM | `ppo_hint_film_qwen3_1.7b_a0.1_flashinfer` | `run_ppo_hint_film_alfworld_qwen3.sh` | base critic is normal; skill forward trains a FiLM adapter plus hint readout on detached features |
| DualPriv | `ppo_hint_dual_qwen3_1.7b_mix0.5_flashinfer` | `run_ppo_hint_dual_alfworld_qwen3.sh` | base critic is normal; skill forward trains a separate privileged value head; actor advantage mixes base and privileged advantages with `0.5` |

Implementation files:

- `verl/trainer/main_hint_value.py`
- `verl/trainer/ppo/hint_value_ray_trainer.py`
- `verl/workers/critic/hint_value.py`
- `verl/workers/critic/dp_critic.py`
- `verl/workers/fsdp_workers.py`

Active run batch:

- Launched on 2026-06-29 using three old-tenant `default/toolcall` 1x8 jobs:
  - RouteAnchor: job `pt-j0mo8p6y`, SSH `/mnt/afs/zhouhanshu/scripts/ssh_h800_toolcall_hintvalue1_1x8.sh`, tmux `hv_route`, log `mytest/logs/alfworld/ppo_hint_route.log`, SwanLab `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/8jef7f2g`.
  - Residual: job `pt-vxeqxms8`, SSH `/mnt/afs/zhouhanshu/scripts/ssh_h800_toolcall_hintvalue2_1x8.sh`, tmux `hv_residual`, log `mytest/logs/alfworld/ppo_hint_residual.log`, SwanLab `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/fbu2bht0`.
  - FiLM: job `pt-hjqigu64`, SSH `/mnt/afs/zhouhanshu/scripts/ssh_h800_toolcall_hintvalue3_1x8.sh`, tmux `hv_film`, log `mytest/logs/alfworld/ppo_hint_film.log`, SwanLab `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/3k6pz55o`.
- 2026-06-29 06:14 UTC live SCO check: all three jobs are `Running`, using 24 H800 total in `default/toolcall`; the partition has total 104, used 72, idle 32.
- 2026-06-29 06:22 UTC runtime check: all three remote tmux sessions are alive; ALFWorld env workers initialized; FlashInfer sampler prewarm succeeded; SwanLab runs created; all three reached `HintValue Training: 0/150`. Initial validation is starting/running, no metrics yet.
- 2026-06-29 06:42 UTC runtime check: all three tmux sessions are alive and GPUs are active. Initial validation completed for all three with `val/success_rate=0.1171875`, `val/text/test_score=0.4431664411366712`. RouteAnchor progress bar is around `3/150` with latest complete metric line at `step=1` (`train success=0.090`, reward `0.898`). Residual has complete metric lines through `step=4` (`train success=0.125`, reward `1.250`, `vf_explained_var=0.074`). FiLM has complete metric lines through `step=4` (`train success=0.117`, reward `1.172`, `vf_explained_var=-0.037`). No Traceback observed.
- 2026-06-29 07:16 UTC runtime check: all three tmux sessions are alive. RouteAnchor reached progress `7/150`, latest validation at `step=5` improved to `val/success_rate=0.133`, `val/text/test_score=0.488`; latest complete train line `step=5` has `episode/success_rate=0.141`, reward `1.406`, `vf_explained_var=0.020`. Residual reached progress `8/150`, latest validation at `step=5` is weaker than init: `val/success_rate=0.109`, `val/text/test_score=0.363`; latest complete train line `step=8` has `episode/success_rate=0.117`, reward `1.172`, `vf_explained_var=0.075`. FiLM reached progress `8/150`, latest validation at `step=5` improved to `val/success_rate=0.133`, `val/text/test_score=0.416`; latest complete train line `step=8` has `episode/success_rate=0.105`, reward `1.055`, `vf_explained_var=-0.033`. No Traceback observed.
- 2026-06-29 10:00 UTC runtime check: all three ACP workers are still `Running`, all remote tmux sessions are alive, no Traceback observed. RouteAnchor is at progress `27/150`; latest validation `step=25` has `val/success_rate=0.102`, `val/text/test_score=0.248`; latest train `step=25` has `episode/success_rate=0.160`, reward `1.602`, `vf_explained_var=0.128`. Residual is at progress `29/150`; latest validation `step=25` has `val/success_rate=0.156`, `val/text/test_score=0.602`; latest train `step=27` has `episode/success_rate=0.172`, reward `1.719`, `vf_explained_var=0.373`. FiLM is at progress `30/150`; latest validation `step=25` has `val/success_rate=0.234`, `val/text/test_score=1.049`; latest train `step=29` has `episode/success_rate=0.164`, reward `1.641`, `vf_explained_var=0.136`. At this checkpoint FiLM is clearly ahead on validation.
- 2026-06-29 14:55 UTC runtime check: all three ACP jobs are still `RUNNING`, but the training processes are dead. `tmux ls` returns no server on all three workers and GPUs are idle. All three runs failed at the first checkpoint save around global step 50 with the same error from `verl/utils/checkpoint/fsdp_checkpoint_manager.py`: `AttributeError: 'HintValueModelWrapper' object has no attribute 'config'`. This happened after actor/critic shard files were being written under `global_step_50`; each experiment directory is about `40G`, but the run should be treated as interrupted until checkpoint integrity is verified. Latest useful metrics before the crash:
  - RouteAnchor: progress `49/150`; latest validation `step=45` has `val/success_rate=0.227`, `val/text/test_score=0.630`; latest train `step=49` has `episode/success_rate=0.176`, reward `1.758`, `vf_explained_var=0.278`.
  - Residual: progress `49/150`; latest validation `step=45` has `val/success_rate=0.242`, `val/text/test_score=0.721`; latest train `step=49` has `episode/success_rate=0.266`, reward `2.656`, `vf_explained_var=0.257`.
  - FiLM: progress `49/150`; latest validation `step=45` has `val/success_rate=0.227`, `val/text/test_score=0.864`; latest train `step=49` has `episode/success_rate=0.203`, reward `2.031`, `vf_explained_var=0.231`.
  - Compared with plain PPO baseline at a similar early stage, Residual and FiLM remain promising on `test_score`, but none of these three has reached a clean `global_step_50` completion because critic checkpoint metadata saving failed.
  - Required fix before resuming: make `HintValueModelWrapper` expose/delegate the underlying model `config` expected by the FSDP checkpoint manager, then run a resume/load smoke check before using the step-50 checkpoint.
- 2026-06-29 15:16 UTC fix and relaunch: patched `verl/workers/critic/hint_value.py` so `HintValueModelWrapper` delegates `config`, `generation_config`, `can_generate()`, and unknown attributes to the wrapped HF model. The same checkpoint-compatibility proxy was added to `verl/workers/critic/skill_residual.py` for future wrapped critic use. Syntax check passed, and a conda `sdar` dummy wrapper test confirmed `wrapper.config` and fallback attribute access work.
- 2026-06-29 15:17 UTC rerun batch launched in fresh tmux sessions with new experiment names:
  - RouteAnchor rerun: job `pt-j0mo8p6y`, tmux `hv_route_rerun1`, log `mytest/logs/alfworld/ppo_hint_route_rerun1.log`, experiment `ppo_hint_route_qwen3_1.7b_a0.1_flashinfer_rerun1`.
  - Residual rerun: job `pt-vxeqxms8`, tmux `hv_residual_rerun1`, log `mytest/logs/alfworld/ppo_hint_residual_rerun1.log`, experiment `ppo_hint_residual_qwen3_1.7b_a0.1_flashinfer_rerun1`.
  - FiLM rerun: job `pt-hjqigu64`, tmux `hv_film_rerun1`, log `mytest/logs/alfworld/ppo_hint_film_rerun1.log`, experiment `ppo_hint_film_qwen3_1.7b_a0.1_flashinfer_rerun1`.
- 2026-06-29 15:37 UTC live check: SCO reports all three old-tenant `default/toolcall` jobs are `RUNNING`. No Traceback, CUDA OOM, or no-space error observed in the rerun logs. The original failed `global_step_50` partial checkpoint directories were removed; the original experiment parent dirs are now `4.0K`, so do not attempt to resume those old interrupted runs.
- 2026-06-29 15:41 UTC live check: all three reruns have created SwanLab runs and finished the initial validation at `step=0`. All three initial validation metrics match: `val/success_rate=0.1171875`, `val/text/test_score=0.4431664411366712`. Progress is still `0/150`, so no training step has completed yet and the step-50 checkpoint-save fix is not validated yet.
  - RouteAnchor rerun SwanLab: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/d1gsgxmf`.
  - Residual rerun SwanLab: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/ug7v7bid`.
  - FiLM rerun SwanLab: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/ck3hll7b`.
- 2026-06-30 06:20 UTC live check: the three old-tenant `default/toolcall` 8-GPU jobs are no longer running. `sco acp jobs get-workers` reports all three workers as `Deleted`, and `describe` reports RouteAnchor job `pt-j0mo8p6y` SUSPENDED at `2026-06-29 17:03:01 UTC` and Residual job `pt-vxeqxms8` SUSPENDED at `2026-06-29 17:03:02 UTC`; FiLM worker is also Deleted and the describe call hit a transient SCO TLS timeout. SSH to all three old pod IPs returns `No route to host`. The corresponding SSH scripts were changed to fail-fast.
  - RouteAnchor rerun stopped at about progress `10/150`; latest full metrics are `training/global_step=10`, `val/success_rate=0.055`, `val/text/test_score=0.264`, train `episode/success_rate=0.102`, train reward `1.016`.
  - Residual rerun stopped at about progress `10/150`; latest full metrics are `training/global_step=10`, `val/success_rate=0.000`, `val/text/test_score=0.000`, train `episode/success_rate=0.000`, train reward `0.000`.
  - FiLM rerun stopped at about progress `10/150`; latest full metrics are `training/global_step=10`, `val/success_rate=0.078`, `val/text/test_score=0.183`, train `episode/success_rate=0.086`, train reward `0.859`.
  - None reached `global_step_50`; no `_rerun1` checkpoint directory exists. Last visible errors are SwanLab upload timeout/DNS errors, not a training-code traceback. Because the containers disappeared before step 50, the checkpoint-save wrapper fix is still not validated by a real checkpoint save.
- DualPriv still needs a fourth 8-GPU worker or a later reused worker.
- The earlier `code` 4-GPU RouteAnchor trial job `pt-iosph5u5` was stopped at the user's request on 2026-06-30 06:28 UTC and is now SUSPENDED. Replacement old-tenant `default/code` 1x8 job `pt-kq44oz07` was submitted at 2026-06-30 06:29 UTC and is currently QUEUEING with no host/pod assigned yet. Local tmux `code_8gpu_autolaunch` is running `/mnt/afs/zhouhanshu/scripts/autolaunch_code_8gpu.sh`; once the job becomes Running it should initialize sshd, render `/mnt/afs/zhouhanshu/scripts/ssh_h800_code_1x8.sh`, and verify SSH.
