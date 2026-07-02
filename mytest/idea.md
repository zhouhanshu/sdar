# Skill-Conditioned PPO Critic Correction for ALFWorld

Last updated: 2026-06-26

Terminology: in this document, `skill` means the privileged skill text loaded
from `skills/alfworld` through `SkillProvider`. It is the same signal currently
used by SDAR to build the skill-conditioned teacher forward pass. It is not a
separate external prompt source.

## Core Idea

Use the skill as a case-specific value corrector for PPO, not as a normal
distillation target.

The PPO critic should remain responsible for learning the environment-level
long-horizon value function:

```text
V(s_t)
```

The skill should provide local, per-case future information that ordinary critic
parameters are unlikely to memorize or generalize cleanly:

```text
A_t = A_t^PPO + gated_skill_correction_t
```

In words: PPO gives the base advantage from environment rollouts and critic
estimation; the skill teacher only reshapes the token/action advantage when there
is evidence that the skill is useful for this particular trajectory.

## Why Not Plain Distillation

Current SDAR-style training is closer to:

```text
policy_loss + gated teacher-logp distillation loss
```

That adds a dense supervised signal on sampled tokens. It can work, but it makes
the teacher act like an auxiliary policy target. The risk is that the model
learns teacher style or teacher token preferences, not necessarily better
environment credit assignment.

The proposed direction is different:

```text
policy_loss with corrected advantages
```

The skill should not say "imitate this token because the teacher likes it." It
should say "for this state/action token, PPO's advantage estimate is missing
some local future information, so increase or decrease the advantage by a gated
correction."

## Baseline PPO Structure

The current ALFWorld PPO script is:

```text
mytest/alfworld/run_ppo_alfworld_qwen3.sh
```

Important current settings:

```text
algorithm.adv_estimator=gae
data.train_batch_size=256
env.rollout.n=1
actor lr=1e-6
critic lr=1e-5
actor clip_ratio=0.2
algorithm.gamma=1.0
algorithm.lam=1.0
algorithm.use_kl_in_reward=True
algorithm.kl_ctrl.kl_coef=0.01
trainer.test_freq=5
trainer.save_freq=50
```

This means PPO currently uses:

```text
rollout trajectories -> reward -> critic value -> GAE advantage -> actor update
```

Our change should happen after PPO/GAE computes the ordinary advantages and
before the actor update consumes them.

## Proposed Form

Base objective:

```text
A_t^final = A_t^PPO + alpha * g_t * C_t
```

Where:

```text
A_t^PPO
  The ordinary PPO/GAE advantage.

C_t
  The skill-derived correction for token or action t.

g_t
  A gate in [0, 1] that decides whether the skill should be trusted.

alpha
  A small coefficient controlling correction strength.
```

The actor still optimizes PPO with clipped ratios. We do not replace the critic,
and we do not train a permanent skill-conditioned value head in the first
version.

## Candidate Skill Correction

A simple first correction can be based on teacher/student contrast:

```text
delta_t = logp_teacher(y_t | skill, context) - logp_student_old(y_t | context)
C_t = normalize_or_clip(delta_t)
```

But this must not be used directly. It needs gates and calibration because
teacher log-prob can encode style bias.

## Gate Design

The gate should answer: when should we trust the skill?

Candidate components:

```text
g_conf_t
  Teacher is meaningfully more confident than the student.
  Example: logp_teacher - logp_student > margin.

g_outcome_t
  The token/action is on a high-return or successful rollout path.
  This prevents reinforcing teacher-preferred tokens from bad trajectories.

g_group_t
  The signal is stable across multiple samples for the same task.
  This needs grouped rollouts or grouped teacher scoring.

g_action_t
  The token belongs to the actual ALFWorld action span, not formatting,
  filler text, or teacher style.

g_anti_style_t
  Downweight tokens where the teacher differs mostly in phrasing rather than
  environment action content.
```

Combined gate:

```text
g_t = g_conf_t * g_outcome_t * g_group_t * g_action_t * g_anti_style_t
```

For the first implementation, keep it simpler:

```text
g_t = g_conf_t * g_outcome_t * g_action_t
```

Then add group calibration after the basic path is verified.

## Group Calibration

Current PPO uses:

```text
env.rollout.n=1
```

For group-calibrated skill correction, we probably need one of:

```text
Option A:
  Increase env.rollout.n for selected experiments and compare trajectories for
  the same prompt.

Option B:
  Keep PPO rollout_n=1, but run extra teacher scoring or action candidates for
  the same state.

Option C:
  Use a small replay buffer of recent attempts for the same ALFWorld task type.
```

The cleanest experiment is Option A, but it increases rollout cost.

## Where To Implement

Likely implementation location:

```text
verl/trainer/ppo/ray_trainer.py
```

Minimal first version:

1. Let PPO compute normal rewards, values, returns, and advantages.
2. Compute skill correction tensors aligned with `responses`.
3. Normalize/clip the correction.
4. Add it to `batch.batch["advantages"]` before `update_actor`.
5. Log diagnostic metrics:

```text
skill/correction_mean
skill/correction_abs_mean
skill/gate_mean
skill/gate_conf_mean
skill/gate_outcome_mean
skill/action_token_ratio
skill/advantage_delta_norm
```

Avoid changing the critic target in v1. The critic continues to learn ordinary
environment returns.

## ALFWorld-Specific Notes

ALFWorld is action-centric. The correction should focus on action decisions,
not arbitrary explanation tokens.

Useful masks:

```text
action span mask
valid action mask if available
non-padding response mask
trajectory success/reward mask
```

Important metrics to compare:

```text
val/success_rate
val/text/test_score
episode/success_rate
episode/reward/mean
episode/length/mean
response_length/mean
actor/ppo_kl
actor/pg_clipfrac
critic/vf_explained_var
skill/gate_mean
skill/correction_mean
```

## Experiment Plan

### Stage 0: Log-Only Probe

Do not change training. During PPO, compute skill correction and gates, but only
log them.

Goal:

```text
Check whether the proposed correction correlates with high-return actions.
```

Success criteria:

```text
skill/gate_mean is not trivially 0 or 1
correction is larger on successful trajectories than failed trajectories
correction does not mainly target formatting tokens
```

### Stage 1: Advantage Correction v1

Enable:

```text
A_final = A_PPO + alpha * g_conf * g_outcome * g_action * C
```

Suggested conservative defaults:

```text
alpha=0.05 or 0.1
correction_clip=1.0
normalize per batch or per trajectory
only apply to action tokens
```

Compare against current PPO retry3 settings.

### Stage 2: Gate Ablations

Run ablations:

```text
PPO baseline
PPO + ungated skill correction
PPO + confidence gate
PPO + confidence + outcome gate
PPO + confidence + outcome + action mask
PPO + group-calibrated gate
```

The important comparison is whether gated correction improves validation
success without simply increasing training reward.

### Stage 3: SDAR Comparison

Compare against SDAR-like dense distillation:

```text
SDAR: policy_loss + gated teacher-logp CE/distillation
Ours: PPO policy_loss with gated advantage correction
```

Report:

```text
sample efficiency
best val/success_rate
final val/success_rate
train-val gap
response length
invalid action behavior
```

## Risks

1. Teacher style bias

The teacher may prefer wording style rather than better ALFWorld actions. Use
action-token masks and anti-style gates.

2. Advantage scale mismatch

If correction is too large, PPO becomes teacher-driven. Clip and normalize the
correction; start with small `alpha`.

3. Reward leakage or overfitting

Skills must not leak validation answers. Keep train/val separation strict.

4. Extra compute

Teacher scoring can be expensive. Start with log-only probes on a small subset.

5. Group calibration cost

Grouped rollouts improve reliability but increase environment cost. Treat it as
a later ablation, not the first implementation.

6. Critic confusion

If we modify returns or critic targets too early, the critic may learn a mixed
teacher/environment value. First version should only change actor advantages,
not critic training labels.

## Initial Decision Rule

A run is promising if, at comparable environment steps, it improves over PPO by:

```text
+3 to +5 points on val/success_rate
no large drop in val/text/test_score
no large increase in response_length/mean
actor/ppo_kl and actor/pg_clipfrac remain stable
critic/vf_explained_var does not collapse
```

## Immediate Next Steps

1. Identify how skills will be provided for ALFWorld training samples.
2. Decide whether teacher scoring is token-level log-prob, action-level scoring,
   or trajectory-level ranking.
3. Implement a log-only probe before modifying PPO optimization.
4. Run the probe on a short PPO job and inspect `skill/*` metrics in SwanLab.
5. If the probe looks sane, add the gated correction to actor advantages only.
