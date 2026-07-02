"""
Skill-conditioned PPO advantage correction utilities.

This module uses the existing SDAR/RLSD teacher signal:
log pi_theta(y_t | skill + prompt, y_<t)
minus
log pi_theta(y_t | prompt, y_<t)

The correction changes PPO advantages, not the actor loss directly.
"""

import torch

import verl.utils.torch_functional as verl_F


def compute_skill_advantage_correction(
    advantages: torch.Tensor,
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    alpha: float = 0.1,
    correction_clip: float = 2.0,
    conf_margin: float = 0.0,
    conf_beta: float = 5.0,
    outcome_margin: float = 0.0,
    outcome_beta: float = 5.0,
    renorm: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Return skill-corrected PPO advantages and logging metrics.

    The correction only reinforces teacher-student differences that agree with
    the PPO advantage sign:
      - positive advantage + teacher more confident => more positive
      - negative advantage + teacher less confident => more negative

    Mismatched directions receive zero correction.
    """
    with torch.no_grad():
        mask = response_mask.float()
        mask_sum = mask.sum().clamp(min=1.0)

        base_adv = advantages.detach()
        delta = (teacher_log_probs.detach() - student_log_probs.detach()) * mask
        adv_sign = torch.sign(base_adv)

        agreement = torch.relu(adv_sign * delta)
        clipped_agreement = torch.clamp(agreement, min=0.0, max=correction_clip)
        signed_correction = adv_sign * clipped_agreement

        conf_gate = torch.sigmoid(conf_beta * (delta.abs() - conf_margin)) * mask
        outcome_gate = torch.sigmoid(outcome_beta * (base_adv.abs() - outcome_margin)) * mask
        action_gate = mask
        gate = conf_gate * outcome_gate * action_gate

        correction = gate * signed_correction
        corrected = (advantages + alpha * correction) * mask

        if renorm:
            corrected = verl_F.masked_whiten(corrected, mask) * mask

        delta_mean = (delta * mask).sum() / mask_sum
        delta_std = (((delta - delta_mean) ** 2) * mask).sum().div(mask_sum).sqrt()
        base_norm = torch.sqrt(((base_adv * mask) ** 2).sum() / mask_sum)
        correction_norm = torch.sqrt(((correction * mask) ** 2).sum() / mask_sum)
        final_norm = torch.sqrt(((corrected * mask) ** 2).sum() / mask_sum)

        metrics = {
            "skill_adv/alpha": float(alpha),
            "skill_adv/correction_clip": float(correction_clip),
            "skill_adv/conf_margin": float(conf_margin),
            "skill_adv/conf_beta": float(conf_beta),
            "skill_adv/outcome_margin": float(outcome_margin),
            "skill_adv/outcome_beta": float(outcome_beta),
            "skill_adv/renorm": float(bool(renorm)),
            "skill_adv/delta_mean": delta_mean.item(),
            "skill_adv/delta_std": delta_std.item(),
            "skill_adv/gate_mean": (gate * mask).sum().div(mask_sum).item(),
            "skill_adv/conf_gate_mean": (conf_gate * mask).sum().div(mask_sum).item(),
            "skill_adv/outcome_gate_mean": (outcome_gate * mask).sum().div(mask_sum).item(),
            "skill_adv/action_gate_mean": (action_gate * mask).sum().div(mask_sum).item(),
            "skill_adv/agreement_mean": (agreement * mask).sum().div(mask_sum).item(),
            "skill_adv/correction_mean": (correction * mask).sum().div(mask_sum).item(),
            "skill_adv/correction_abs_mean": (correction.abs() * mask).sum().div(mask_sum).item(),
            "skill_adv/base_adv_norm": base_norm.item(),
            "skill_adv/correction_norm": correction_norm.item(),
            "skill_adv/final_adv_norm": final_norm.item(),
            "skill_adv/correction_to_base_norm": (correction_norm / (base_norm + 1e-8)).item(),
            "skill_adv/active_ratio": (((gate > 0.5) & (agreement > 0)).float() * mask).sum().div(mask_sum).item(),
        }

    return corrected, metrics
