"""Skill-conditioned residual value wrapper for PPO critics."""

import torch
from torch import nn


class SkillResidualValueWrapper(nn.Module):
    """Wrap a token-classification critic with a small skill residual head.

    The wrapped base model still predicts the ordinary scalar token value.
    When ``skill_ids`` are provided, a small MLP predicts a residual from
    ``[V_base, skill_embedding]`` and adds it to the base value.
    """

    def __init__(
        self,
        base_model: nn.Module,
        num_skills: int,
        skill_dim: int = 32,
        hidden_dim: int = 64,
        alpha: float = 0.1,
        correction_clip: float = 2.0,
    ):
        super().__init__()
        self.base_model = base_model
        self.num_skills = int(num_skills)
        self.alpha = float(alpha)
        self.correction_clip = float(correction_clip)
        self.skill_embedding = nn.Embedding(self.num_skills, int(skill_dim))
        self.residual_head = nn.Sequential(
            nn.Linear(int(skill_dim) + 1, int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), 1),
        )
        self._init_residual_head()

    def _init_residual_head(self):
        final = self.residual_head[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    @property
    def config(self):
        return self.base_model.config

    @property
    def generation_config(self):
        return getattr(self.base_model, "generation_config", None)

    @generation_config.setter
    def generation_config(self, value) -> None:
        self.base_model.generation_config = value

    def can_generate(self) -> bool:
        return self.base_model.can_generate()

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError as exc:
            base_model = self.__dict__.get("_modules", {}).get("base_model")
            if base_model is not None and hasattr(base_model, name):
                return getattr(base_model, name)
            raise exc

    def forward(self, *args, skill_ids=None, **kwargs):
        output = self.base_model(*args, **kwargs)
        base_logits = output.logits

        if skill_ids is None:
            residual = torch.zeros_like(base_logits)
            output.base_logits = base_logits
            output.residual_logits = residual
            return output

        skill_ids = skill_ids.to(device=base_logits.device, dtype=torch.long)
        skill_ids = torch.clamp(skill_ids, min=0, max=self.num_skills - 1)
        skill_emb = self.skill_embedding(skill_ids).to(dtype=base_logits.dtype)

        if base_logits.dim() == 2:
            base_feature = base_logits.unsqueeze(-1)
        else:
            base_feature = base_logits

        if skill_emb.dim() == 2:
            expand_shape = [skill_emb.size(0), base_feature.size(1), skill_emb.size(-1)]
            skill_feature = skill_emb.unsqueeze(1).expand(*expand_shape)
        elif skill_emb.dim() == 3:
            if skill_emb.shape[:2] != base_feature.shape[:2]:
                raise ValueError(
                    f"token-level skill_ids must match value shape, got {skill_emb.shape[:2]} and {base_feature.shape[:2]}"
                )
            skill_feature = skill_emb
        else:
            raise ValueError(f"skill_ids must be rank 1 or 2, got shape {tuple(skill_ids.shape)}")
        residual_input = torch.cat([base_feature, skill_feature], dim=-1)
        residual = self.residual_head(residual_input)

        if self.correction_clip > 0:
            residual = torch.clamp(residual, -self.correction_clip, self.correction_clip)

        logits = base_feature + self.alpha * residual
        if base_logits.dim() == 2:
            logits = logits.squeeze(-1)
            residual = residual.squeeze(-1)
            base_out = base_feature.squeeze(-1)
        else:
            base_out = base_logits

        output.logits = logits
        output.base_logits = base_out
        output.residual_logits = residual
        return output
