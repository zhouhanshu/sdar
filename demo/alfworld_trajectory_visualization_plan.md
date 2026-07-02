# ALFWorld Trajectory Visualization Plan

## Goal

Build a demo that compares how three models solve the same ALFWorld tasks:

- Base: `/mnt/afs/zhouhanshu/models/Qwen3-1.7B`
- GRPO: GRPO checkpoint
- SDAR: SDAR checkpoint

The demo should show not only final success rate, but also step-by-step reasoning, chosen actions, observations, invalid actions, loops, and where the models diverge.

## Fair Comparison Setup

Use the same validation task list, same environment seed, same max step limit, and same decoding parameters for all models.

Current ALFWorld setting:

```text
env.max_steps=50
data.val_batch_size=128
actor_rollout_ref.rollout.val_kwargs.temperature=0.4
actor_rollout_ref.rollout.val_kwargs.do_sample=True
```

One ALFWorld episode therefore has at most 50 action rounds. A round means: observation plus admissible actions in, one model action out, then environment transition.

For a quick demo, start with 20 validation tasks. For the final comparison, use all 128 validation tasks.

Checkpoint note:

- SDAR currently has `global_step_100`: `checkpoints/verl_agent_alfworld/sdar_qwen3_1.7b_repeat1/global_step_100`
- GRPO repeat currently has only partial checkpoints in this worklog. For the fairest comparison, run GRPO to the same step as SDAR before comparing.

## Trajectory Export Format

Each model-task run should export one JSON object:

```json
{
  "task_id": "alfworld_val_0001",
  "task_type": "pick_clean_then_place_in_recep",
  "model": "sdar_step100",
  "checkpoint": "checkpoints/verl_agent_alfworld/sdar_qwen3_1.7b_repeat1/global_step_100",
  "success": true,
  "score": 10.0,
  "num_steps": 27,
  "max_steps": 50,
  "steps": [
    {
      "t": 1,
      "observation": "...",
      "admissible_actions": ["go to sinkbasin 1", "look", "inventory"],
      "think": "...",
      "action": "go to sinkbasin 1",
      "valid_action": true,
      "reward": 0.0,
      "next_observation": "..."
    }
  ]
}
```

Recommended output layout:

```text
demo/alfworld_traces/
  base/
    task_0001.json
  grpo_step100/
    task_0001.json
  sdar_step100/
    task_0001.json
```

## Visualization UI

Build a local HTML or Streamlit viewer with:

- Task list sidebar.
- Filters for task type, success pattern, and step count.
- Three side-by-side columns: Base, GRPO, SDAR.
- One row per environment step.
- Color coding:
  - Green: task completed.
  - Red: invalid action or malformed `<action>`.
  - Yellow: repeated action, loop, or no useful progress.
  - Gray: padded steps after an episode already ended.
- Highlight the first divergence point where actions differ.
- Show compact summary cards:
  - success / fail
  - final score
  - number of steps
  - invalid action count
  - repeated action count
  - final failure reason if available

Useful per-step fields to display:

```text
observation
think
action
reward
next_observation
```

## Analysis Metrics

For each model, aggregate:

- success rate
- average score
- average episode length
- invalid action rate
- repeated action rate
- timeout rate at 50 steps
- success by task type

For each task, compare:

- which model solved it
- which model solved it fastest
- first divergent action
- whether failure came from search, object manipulation, cleaning, heating, cooling, or final placement

## Implementation Steps

1. Add a trajectory evaluation script that loads one model checkpoint and runs a selected ALFWorld validation subset.
2. Patch or wrap the ALFWorld rollout loop so each step records observation, admissible actions, model response, parsed action, validity, reward, and next observation.
3. Export one JSON file per task and model.
4. Build a viewer that loads the JSON files and renders three aligned trajectories.
5. Run a smoke test on 3 tasks with Base and SDAR.
6. Run the full comparison on Base, GRPO, and SDAR.

## Expected Outcome

This demo should make qualitative differences visible:

- Base may wander, repeat exploration actions, or fail to complete long-horizon subgoals.
- GRPO should improve basic task completion through reward training.
- SDAR should ideally show better skill-level behavior, such as cleaning/heating/cooling/placement decisions and fewer wasted steps.

