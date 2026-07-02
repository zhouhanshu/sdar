# SDAR Training Worklog

Last organized: 2026-06-30 06:20 UTC

This is the compact experiment ledger for Qwen3-1.7B SDAR-family runs. Keep it focused on completed results, partial/stopped runs, checkpoint usability, and immediate next actions.

## Quick Paths

- Repo: `/mnt/afs/zhouhanshu/test2/SDAR`
- Scripts: `mytest/{alfworld,webshop,search}/run_*_qwen3.sh`
- PPO ALFWorld baseline script: `mytest/alfworld/run_ppo_alfworld_qwen3.sh`
- PPO SkillAdv ALFWorld script: `mytest/alfworld/run_ppo_skill_adv_alfworld_qwen3.sh`
- PPO HintValue ALFWorld scripts: `mytest/alfworld/run_ppo_hint_{route,residual,film,dual}_alfworld_qwen3.sh`; 4-GPU RouteAnchor trial script: `mytest/alfworld/run_ppo_hint_route_alfworld_qwen3_4gpu.sh`
- PPO detailed ledger: `mytest/PPO_WORKLOG.md`
- API ALFWorld evaluation script: `mytest/alfworld/eval_api_alfworld.py`
- Logs: `mytest/logs/{alfworld,webshop}/`
- SwanLab local logs: `mytest/swanlog/run-*`
- Checkpoints: `checkpoints/${trainer.project_name}/${trainer.experiment_name}/global_step_*`
- Qwen3 model: `/mnt/afs/zhouhanshu/models/Qwen3-1.7B`
- ALFWorld data/parquet: `/mnt/afs/zhouhanshu/data/alfworld`, `/mnt/afs/zhouhanshu/data/verl-agent/alfworld32/text`
- WebShop data/parquet: `agent_system/environments/env_package/webshop/webshop/data`, `/mnt/afs/zhouhanshu/data/verl-agent/webshop16/text`

## Current State

- Four new ALFWorld PPO HintValue variants were implemented on 2026-06-28: RouteAnchor, Residual, FiLM, and DualPriv. They use SDAR-style full skill text for a second skill-conditioned critic forward while preserving a separate no-skill base value path. See `mytest/PPO_WORKLOG.md` for scripts, experiment names, and runtime details.
- Three old-tenant `default/toolcall` 1x8 HintValue rerun jobs `pt-j0mo8p6y`, `pt-vxeqxms8`, and `pt-hjqigu64` are no longer running. SCO reports their workers as `Deleted`; RouteAnchor and Residual describe output shows SUSPENDED at about `2026-06-29 17:03 UTC`, and FiLM worker is also Deleted. SSH to the old pod IPs returns `No route to host`, and the three old SSH scripts were changed to fail-fast. The runs stopped before checkpointing: RouteAnchor latest full `step=10`, `val/success_rate=0.055`, `test_score=0.264`; Residual latest full `step=10`, `val/success_rate=0.000`, `test_score=0.000`; FiLM latest full `step=10`, `val/success_rate=0.078`, `test_score=0.183`. No `_rerun1` checkpoint exists.
- The old `code` 4-GPU RouteAnchor trial job `pt-iosph5u5` was stopped at the user's request on 2026-06-30 06:28 UTC and is now SUSPENDED. A replacement old-tenant `default/code` 1x8 job `pt-kq44oz07` was submitted at 2026-06-30 06:29 UTC and is currently QUEUEING with no host/pod assigned yet. Local tmux `code_8gpu_autolaunch` is running `/mnt/afs/zhouhanshu/scripts/autolaunch_code_8gpu.sh`; once the job becomes Running it should initialize sshd, render `/mnt/afs/zhouhanshu/scripts/ssh_h800_code_1x8.sh`, and verify SSH.
- `ALFWorld PPO SkillAdv FlashInfer a0.1` completed on old-tenant `default/agents` 1x8 job `pt-do8ousti`, log `mytest/logs/alfworld/ppo_skill_adv_flashinfer_a01.log`, SwanLab `d1v0qdsa`. This is actor-advantage reshaping with skill teacher signals, not critic-structure modification. Final step 150 has `val/success_rate=0.4765625`, `val/text/test_score=1.7831739023792004`, train `episode/success_rate=0.473`, train reward `4.727`; checkpoint `global_step_150` is retained and tracker is `150`. The final log includes a SwanLab/Ray cleanup exception after step 150 and checkpoint save; the final metrics and checkpoint are usable. As of 2026-06-28 16:07 UTC, `pt-do8ousti` is `FAILED` and no longer usable.
- `ALFWorld PPO FlashInfer full1` completed on old-tenant `default/toolcall` 1x8 job `pt-ct9y1ecc`, log `mytest/logs/alfworld/ppo_flashinfer_full1.log`, SwanLab `sdttuz8b`. The one-off full1 launcher was removed during script cleanup after its parameters were recorded here. The first full1 attempt used `ray_init.num_cpus=32` and stalled with `310` ALFWorld workers alive, `10` pending, CPU `32/32`, GPU `0/8`; it was relaunched with `RAY_NUM_CPUS=128` and `VLLM_USE_FLASHINFER_SAMPLER=1`. Final step 150 has `val/success_rate=0.59375`, `val/text/test_score=2.4352633110270583`, train `episode/success_rate=0.559`, train reward `5.586`; checkpoint tracker is `150`. As of 2026-06-27 01:57 UTC, tmux is gone and the 8 GPUs on `pt-ct9y1ecc` are idle.
- WebShop useful repeat set is complete: SDAR, GRPO, GRPO+OPSD, RLSD all reached `global_step_150`.
- ALFWorld main matrix is complete: SDAR, GRPO, GRPO+OPSD, RLSD, OPSD.
- ALFWorld repeat coverage currently has SDAR repeat1 and GRPO repeat1 complete. GRPO+OPSD repeat1 and RLSD repeat1 are not yet launched if a complete ALFWorld repeat matrix is needed.
- ALFWorld external API evaluation script has been added. Current container can reach TokenHub directly; old proxy addresses timed out, so do not pass `--use-default-proxy` unless a future container requires it.
- TokenHub model listing works through the script without proxy. `gpt-4o-mini` ALFWorld smoke test passed on 2 episodes x 5 steps: API calls returned, all 10 actions were parsed from `<action>` tags, and `non_admissible_action_count=0`. Smoke result files: `mytest/eval_api/alfworld/smoke_gpt4o_mini_api_v2.{jsonl,summary.json}`.
- `claude-opus-4-8-thinking` 10-episode ALFWorld API cost probe completed: 7/10 success, avg 20.5 steps, 175,129 prompt tokens, 11,044 completion tokens. Caveat: 137/205 actions used fallback because the thinking model often returned hidden/truncated reasoning without a parseable `<action>`, so use this run for cost estimation, not a clean model-quality comparison. Files: `mytest/eval_api/alfworld/api_claude_opus48_thinking_eval10.{jsonl,summary.json}`.
- `claude-opus-4-8-thinking` aligned ALFWorld API eval completed with the same validation shape as training (`env_num=128`, `seed=1000`, `max_steps=50`, `eval_in_distribution`): `success_rate=0.8359375`, avg steps `14.7109375`, 1,788,341 prompt tokens, 90,777 completion tokens. Caveat: action parsing still required 788 `fallback_first_admissible` actions, so this is aligned to the val environment but not a perfectly clean free-form action-quality measurement. Files: `mytest/eval_api/alfworld/api_claude_opus48_thinking_eval128_val.{jsonl,summary.json}`.
- WebShop OPSD repeat1/repeat2 were intentionally stopped early on 2026-06-23 because both stayed low through `val@80`; keep them as partial records only.
- Search experiments are prepared at the script level, but data/retrieval setup is not verified.

## Completed Results

### ALFWorld

| Date | Algorithm | Experiment name | Final metric | Checkpoint | SwanLab |
| --- | --- | --- | --- | --- | --- |
| 2026-06-14 | SDAR old | `sdar_qwen3_1.7b_coef0.01_beta5.0_skillallfalse` | `val/success_rate=0.6015625` | yes, `global_step_150` | `7bvhl5d4` |
| 2026-06-24 | SDAR repeat1 | `sdar_qwen3_1.7b_repeat1` | `val/success_rate=0.484375`, `val/text/test_score=1.9844547000242896` | yes, `global_step_150` | `c7iffma2` |
| 2026-06-14 | GRPO old | `grpo_qwen3_1.7b` | `val/success_rate=0.515625` | no, old `save_freq=-1` run | `ecbm2ahu` |
| 2026-06-24 | GRPO repeat1 | `grpo_qwen3_1.7b_repeat1` | `val/success_rate=0.421875`, `val/text/test_score=1.737382760160786` | yes, `global_step_150` | `wbs5l3ti` |
| 2026-06-14 | GRPO+OPSD old | `grpo_opsd_qwen3_1.7b_coef0.01_beta0.0_skillallfalse` | `val/success_rate=0.5390625` | yes, `global_step_150` | `2r93iaoe` |
| 2026-06-14 | RLSD old | `rlsd_qwen3_1.7b_warmdown_100` | `val/success_rate=0.53125` | yes, `global_step_150` | `h4b16f6g` |
| 2026-06-14 | OPSD old | `opsd_qwen3_1.7b_coef0.01_beta5.0_skillallfalse` | `val/success_rate=0.0703125` | yes, `global_step_150` | `o4p6l7wm` |
| 2026-06-26 | PPO FlashInfer full1 | `ppo_qwen3_1.7b_flashinfer_full1` | `val/success_rate=0.59375`, `val/text/test_score=2.4352633110270583` | yes, `global_step_150` | `sdttuz8b` |
| 2026-06-28 | PPO SkillAdv FlashInfer a0.1 | `ppo_skill_adv_qwen3_1.7b_a0.1_flashinfer` | `val/success_rate=0.4765625`, `val/text/test_score=1.7831739023792004` | yes, `global_step_150` | `d1v0qdsa` |

### ALFWorld External API

| Date | Model | Eval shape | Result | Notes |
| --- | --- | --- | --- | --- |
| 2026-06-24 | `claude-opus-4-8-thinking` | 128 eval episodes, seed 1000, max 50 steps | `success_rate=0.8359375`, avg steps `14.7109375` | aligned with training val shape; many fallback actions, so inspect trajectories before treating it as a clean model behavior score |

### WebShop

| Date | Algorithm | Experiment name | Final or latest metric | Checkpoint | SwanLab |
| --- | --- | --- | --- | --- | --- |
| 2026-06-16 | SDAR old | `sdar_qwen3_1.7b_coef0.01_beta5.0_skillallfalse` | `success_rate=0.453`, `task_score=0.699` | yes, `global_step_150` | `1f2w8unb` |
| 2026-06-22 | SDAR repeat1 | `sdar_qwen3_1.7b_repeat1` | `success_rate=0.4765625`, `task_score=0.6939599679834054`, `test_score=3.9749328558639214` | yes, `global_step_150` | `t6756377` |
| 2026-06-20 | SDAR rerun | `sdar_qwen3_1.7b_rerun` | `success_rate=0.3359375`, `task_score=0.5824232841810966`, `test_score=2.5664451827242525` | yes, `global_step_150` | `7lhvva0z` |
| 2026-06-17 | GRPO old | `grpo_qwen3_1.7b` | `success_rate=0.5234375`, `task_score=0.7170296717` | yes, `global_step_150` | `c5xy0jg0` |
| 2026-06-22 | GRPO repeat1 | `grpo_qwen3_1.7b_repeat1` | `success_rate=0.3984375`, `task_score=0.6358456213924963`, `test_score=3.169073916737468` | yes, `global_step_150` | `39lqvcs3` |
| 2026-06-18 | GRPO+OPSD old | `grpo_opsd_qwen3_1.7b_coef0.01_beta0.0_skillallfalse` | latest visible validation: `success_rate=0.273`, `task_score=0.592` at step 145 | yes, `global_step_150` | `zzxv3beo` |
| 2026-06-22 | GRPO+OPSD repeat1 | `grpo_opsd_qwen3_1.7b_repeat1` | `success_rate=0.484375`, `task_score=0.725583400974026`, `test_score=4.533333333333333` | yes, `global_step_150` | `f2nquqyd` |
| 2026-06-18 | RLSD old | `rlsd_qwen3_1.7b_warmdown_100` | `success_rate=0.4921875`, `task_score=0.6760357481`, `test_score=4.3666961913` | yes, `global_step_150` | `smnyadzf` |
| 2026-06-22 | RLSD repeat1 | `rlsd_qwen3_1.7b_repeat1` | `success_rate=0.4765625`, `task_score=0.7102703936688312`, `test_score=3.878504672897196` | yes, `global_step_150` | `0dhzry0l` |

## Partial Or Stopped Runs

| Date | Task | Experiment name | Status | Useful metric | Checkpoint |
| --- | --- | --- | --- | --- | --- |
| 2026-06-23 | WebShop OPSD repeat1 | `opsd_qwen3_1.7b_repeat1` | stopped early by decision | latest full train `step=84`; `val@80 test_score=0.160`, `success_rate=0.023`, `task_score=0.429`; train step 84 success `0.023`, task `0.592` | `global_step_50` |
| 2026-06-23 | WebShop OPSD repeat2 | `opsd_qwen3_1.7b_repeat2` | stopped early by decision | latest full train `step=84`; `val@80 test_score=0.325`, `success_rate=0.039`, `task_score=0.465`; train step 84 success `0.039`, task `0.531` | `global_step_50` |

## Invalid Or Superseded Runs

| Date | Task | Run | Status | Notes |
| --- | --- | --- | --- | --- |
| 2026-06-13 | ALFWorld GRPO | `run-20260613_201431-9fld88uf` | invalid | early failed start, no useful checkpoint |
| 2026-06-17 | WebShop GRPO+OPSD | `run-20260617_173402-0gb3cx0j` | invalid | early start trace, superseded by `zzxv3beo` |
| 2026-06-23 | ALFWorld GRPO repeat1 | `grpo_qwen3_1.7b_repeat1` interrupted attempt | superseded | interrupted when old `toolcall_2x8` workers were deleted; later relaunched on `toolcall` 1x8 and completed as SwanLab `wbs5l3ti` |
| 2026-06-23 | ALFWorld SDAR repeat1 | `sdar_qwen3_1.7b_repeat1` partial attempt | superseded | stopped at `global_step_100`; later resumed by delayed launcher and completed as SwanLab `c7iffma2` |

## Comparison Notes

- WebShop best observed success rate remains GRPO old: `0.5234375`.
- WebShop useful repeat set is noisier than the old set: SDAR repeat1 `0.4765625`, GRPO repeat1 `0.3984375`, GRPO+OPSD repeat1 `0.484375`, RLSD repeat1 `0.4765625`.
- WebShop first vs repeat1 deltas: SDAR `+0.0236`, GRPO `-0.1250`, GRPO+OPSD `+0.2114` if compared to old visible `step=145`, RLSD `-0.0156`.
- Current interpretation for WebShop variance: rollout sampling has `do_sample=True`, train `temperature=1.0`, validation `do_sample=True`, validation `temperature=0.4`, `train_batch_size=16`, `val_batch_size=128`, and only `150` update steps. A single run should not be treated as deterministic.
- ALFWorld old main matrix is stronger than the repeat1 pair so far: old SDAR `0.6015625`, old GRPO `0.515625`, repeat1 SDAR `0.484375`, repeat1 GRPO `0.421875`.
- WebShop first and repeat1 data contents should match: config diffs only showed experiment/checkpoint names and parquet root movement; old and new parquet files had identical md5 checksums.

## SwanLab URLs

### ALFWorld

- SDAR old: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/7bvhl5d4`
- SDAR repeat1: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/c7iffma2`
- GRPO old: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/ecbm2ahu`
- GRPO repeat1: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/wbs5l3ti`
- GRPO+OPSD old: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/2r93iaoe`
- RLSD old: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/h4b16f6g`
- OPSD old: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/o4p6l7wm`
- PPO FlashInfer full1: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/sdttuz8b`
- PPO SkillAdv FlashInfer a0.1: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/d1v0qdsa`
- PPO HintValue RouteAnchor a0.1: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/8jef7f2g`
- PPO HintValue Residual a0.1: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/fbu2bht0`
- PPO HintValue FiLM a0.1: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/3k6pz55o`
- PPO HintValue RouteAnchor rerun1: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/d1gsgxmf`
- PPO HintValue Residual rerun1: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/ug7v7bid`
- PPO HintValue FiLM rerun1: `https://swanlab.cn/@zhs/verl_agent_alfworld/runs/ck3hll7b`

### WebShop

- SDAR old: `https://swanlab.cn/@zhs/verl_agent_webshopv1/runs/1f2w8unb`
- SDAR repeat1: `https://swanlab.cn/@zhs/verl_agent_webshopv1/runs/t6756377`
- SDAR rerun: `https://swanlab.cn/@zhs/verl_agent_webshopv1/runs/7lhvva0z`
- GRPO old: `https://swanlab.cn/@zhs/verl_agent_webshopv1/runs/c5xy0jg0`
- GRPO repeat1: `https://swanlab.cn/@zhs/verl_agent_webshopv1/runs/39lqvcs3`
- GRPO+OPSD old: `https://swanlab.cn/@zhs/verl_agent_webshopv1/runs/zzxv3beo`
- GRPO+OPSD repeat1: `https://swanlab.cn/@zhs/verl_agent_webshopv1/runs/f2nquqyd`
- RLSD old: `https://swanlab.cn/@zhs/verl_agent_webshopv1/runs/smnyadzf`
- RLSD repeat1: `https://swanlab.cn/@zhs/verl_agent_webshopv1/runs/0dhzry0l`

## Run And Environment Conventions

- Training GPU layout: 8 H800 per experiment, one experiment per 8-card worker.
- Common repo command prefix: `cd /mnt/afs/zhouhanshu/test2/SDAR`.
- SwanLab mode: online cloud logging. Ensure login exists before launching, but do not store API keys in this file.
- Current script checkpoint frequency: `trainer.save_freq=50`, expected checkpoints at 50, 100, 150.
- Common checkpoint root:
  - ALFWorld: `checkpoints/verl_agent_alfworld/`
  - WebShop: `checkpoints/verl_agent_webshopv1/`
- WebShop uses `sdar-webshop`, `env.webshop.use_small=True`, 1k product data, and `search_engine/indexes_1k`.
- ALFWorld uses `sdar`.
- Current WebShop scale: `train_data_size=16`, `val_data_size=128`, `group_size=8`, `ppo_mini_batch_size=128`, micro/logprob/ref batch size 16.
- Current ALFWorld scale: `train_data_size=32`, `val_data_size=128`, `group_size=8`, `ppo_mini_batch_size=256`, micro batch size 32.
- Current ALFWorld PPO scale: `train_data_size=256`, `val_data_size=128`, `rollout_n=1`, actor/logprob/ref micro batch per GPU 32, critic micro batch per GPU 16, `save_freq=50`, `test_freq=5`.
- Ray CPU override is standardized as `ray_init.num_cpus=${RAY_NUM_CPUS:-128}`.
- The PPO FlashInfer full1 run used `RAY_NUM_CPUS=128`; a temporary `32` CPU override caused ALFWorld workers to stall before GPU/model worker initialization.
- WebShop worker startup is batched with `+env.webshop.actor_init_batch_size=16` and `+env.webshop.actor_init_sleep=0.2`.

## Storage Policy

Checkpoint retention as of 2026-06-28 15:05 UTC:

- Keep all GRPO checkpoints.
- Keep all PPO checkpoints.
- Keep ALFWorld SDAR checkpoints.
- Keep ALFWorld RLSD checkpoints.
- Delete other checkpoint families unless explicitly restored for evaluation.

Current retained checkpoint directories:

| Directory | Approx size | Reason |
| --- | ---: | --- |
| `checkpoints/verl_agent_alfworld/grpo_qwen3_1.7b_repeat1` | 21G | GRPO |
| `checkpoints/verl_agent_alfworld/ppo_qwen3_1.7b_flashinfer_full1` | 40G | PPO baseline, only `global_step_150` retained |
| `checkpoints/verl_agent_alfworld/ppo_hint_route_qwen3_1.7b_a0.1_flashinfer` | 4K | original PPO HintValue RouteAnchor parent dir only; failed partial `global_step_50` was removed, do not resume |
| `checkpoints/verl_agent_alfworld/ppo_hint_residual_qwen3_1.7b_a0.1_flashinfer` | 4K | original PPO HintValue Residual parent dir only; failed partial `global_step_50` was removed, do not resume |
| `checkpoints/verl_agent_alfworld/ppo_hint_film_qwen3_1.7b_a0.1_flashinfer` | 4K | original PPO HintValue FiLM parent dir only; failed partial `global_step_50` was removed, do not resume |
| `checkpoints/verl_agent_alfworld/ppo_skill_adv_qwen3_1.7b_a0.1_flashinfer` | 40G | PPO SkillAdv, only `global_step_150` retained |
| `checkpoints/verl_agent_alfworld/rlsd_qwen3_1.7b_seed1` | 21G | ALFWorld RLSD |
| `checkpoints/verl_agent_alfworld/sdar_qwen3_1.7b_repeat1` | 21G | ALFWorld SDAR |

## Next Actions

1. Monitor the three ALFWorld PPO HintValue `_rerun1` runs until they pass the first `global_step_50` checkpoint save. The previous failure was fixed by delegating wrapper attributes such as `config`, but the fix is only fully validated once the reruns save step 50 cleanly.
2. Compare completed `ALFWorld PPO SkillAdv FlashInfer a0.1` against completed `ppo_qwen3_1.7b_flashinfer_full1`.
3. If a full ALFWorld repeat matrix is required, run `ALFWorld GRPO+OPSD repeat1` and `ALFWorld RLSD repeat1`.
4. Inspect API eval trajectories before using the Claude aligned score as a clean policy comparison because many actions came from fallback parsing.
5. Search experiments remain unverified; validate Search data/retrieval before launching.

## Compressed Setup History

- 2026-06-09 to 2026-06-10: created `mytest/`, copied Qwen3-1.7B SDAR/GRPO/GRPO+OPSD/RLSD/OPSD scripts, downloaded SDAR paper, prepared ALFWorld and WebShop data.
- 2026-06-10: created WebShop environment `sdar-webshop`, installed WebShop requirements, SDAR editable package, vLLM, flash-attn, and spaCy model; generated WebShop 1k index and passed smoke tests.
- 2026-06-11 to 2026-06-16: standardized scripts for 8-card training, repo-root startup, SwanLab cloud logging, checkpoint save frequency, Ray CPU count, WebShop JVM path, and WebShop batched actor startup.
- 2026-06-20: split ALFWorld and WebShop parquet roots to avoid concurrent runs overwriting shared train/test parquet files.
- 2026-06-22: stopped the recent rerun batch before restarting the experiment plan.
