"""Hint-conditioned value heads for PPO critics.

These wrappers keep the ordinary no-skill critic path available while allowing
training-time forwards over SDAR-style skill prompts to update only small value
readout modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F


def _linear_detached(x: torch.Tensor, linear: nn.Linear) -> torch.Tensor:
    return F.linear(x, linear.weight.detach(), None if linear.bias is None else linear.bias.detach())


@dataclass
class ValueHeadLocation:
    parent: nn.Module
    name: str
    module: nn.Linear


def _get_child(parent: nn.Module, path: str) -> nn.Module:
    cur = parent
    for part in path.split("."):
        cur = getattr(cur, part)
    return cur


def _set_child(parent: nn.Module, path: str, value: nn.Module) -> None:
    parts = path.split(".")
    cur = parent
    for part in parts[:-1]:
        cur = getattr(cur, part)
    setattr(cur, parts[-1], value)


def find_value_head(module: nn.Module) -> ValueHeadLocation:
    """Find the scalar token-classification value head in common HF models."""
    preferred = ("score", "classifier")
    for name in preferred:
        if hasattr(module, name):
            child = getattr(module, name)
            if isinstance(child, nn.Linear) and child.out_features == 1:
                return ValueHeadLocation(parent=module, name=name, module=child)

    candidates = []
    for name, child in module.named_modules():
        if isinstance(child, nn.Linear) and child.out_features == 1:
            candidates.append((name, child))
    if not candidates:
        raise ValueError("Could not find a scalar Linear value head to replace")

    name, child = candidates[-1]
    parent_path, attr = name.rsplit(".", 1) if "." in name else ("", name)
    parent = _get_child(module, parent_path) if parent_path else module
    return ValueHeadLocation(parent=parent, name=attr, module=child)


class HintValueHead(nn.Module):
    """Two-stage value readout with several gradient-routed hint modes.

    Modes:
      - normal: ordinary base value path, all parameters train.
      - base_no_second: second layer is used for gradients to its input, but
        the second-layer parameters are detached.
      - hint_second_only: input representation is detached; only second layer
        updates.
      - residual_hint: detached base readout plus a trainable residual head.
      - film_hint: detached representation modulated by a small FiLM adapter.
      - dual_hint: detached representation passed to a separate privileged head.
    """

    def __init__(
        self,
        original: nn.Linear,
        hidden_dim: int = 256,
        alpha: float = 0.1,
        correction_clip: float = 2.0,
    ):
        super().__init__()
        self.in_features = int(original.in_features)
        self.out_features = int(original.out_features)
        self.hidden_dim = int(hidden_dim)
        self.alpha = float(alpha)
        self.correction_clip = float(correction_clip)
        self.mode = "normal"

        self.layer1 = nn.Linear(self.in_features, self.hidden_dim)
        self.layer2 = nn.Linear(self.hidden_dim, self.out_features)
        self.residual_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.out_features),
        )
        self.film = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim * 2),
        )
        self.film_layer2 = nn.Linear(self.hidden_dim, self.out_features)
        self.dual_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.out_features),
        )

        self.reset_parameters(original)

    def reset_parameters(self, original: nn.Linear) -> None:
        nn.init.xavier_uniform_(self.layer1.weight)
        nn.init.zeros_(self.layer1.bias)
        nn.init.xavier_uniform_(self.layer2.weight)
        nn.init.zeros_(self.layer2.bias)

        for module in (self.residual_head, self.film, self.dual_head):
            for child in module.modules():
                if isinstance(child, nn.Linear):
                    nn.init.xavier_uniform_(child.weight)
                    nn.init.zeros_(child.bias)
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)

        nn.init.xavier_uniform_(self.film_layer2.weight)
        nn.init.zeros_(self.film_layer2.bias)

        # Keep dtype/device aligned with the original HF value head.
        self.to(device=original.weight.device, dtype=original.weight.dtype)

    def set_mode(self, mode: Optional[str]) -> None:
        self.mode = mode or "normal"

    def _features(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.silu(self.layer1(hidden_states))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        u = self._features(hidden_states)
        mode = self.mode

        if mode == "base_no_second":
            return _linear_detached(u, self.layer2)

        if mode == "hint_second_only":
            return self.layer2(u.detach())

        if mode == "residual_hint":
            u_det = u.detach()
            base = _linear_detached(u_det, self.layer2)
            residual = self.residual_head(u_det)
            if self.correction_clip > 0:
                residual = torch.clamp(residual, -self.correction_clip, self.correction_clip)
            return base + self.alpha * residual

        if mode == "film_hint":
            u_det = u.detach()
            gamma_beta = self.film(u_det)
            gamma, beta = torch.chunk(gamma_beta, chunks=2, dim=-1)
            gamma = torch.tanh(gamma)
            if self.correction_clip > 0:
                beta = torch.clamp(beta, -self.correction_clip, self.correction_clip)
            modulated = (1.0 + self.alpha * gamma) * u_det + self.alpha * beta
            return self.film_layer2(modulated)

        if mode == "dual_hint":
            return self.dual_head(u.detach())

        return self.layer2(u)


class HintValueModelWrapper(nn.Module):
    """Replace a HF token-classification value head with HintValueHead."""

    def __init__(
        self,
        base_model: nn.Module,
        hidden_dim: int = 256,
        alpha: float = 0.1,
        correction_clip: float = 2.0,
    ):
        super().__init__()
        self.base_model = base_model
        location = find_value_head(self.base_model)
        self.value_head = HintValueHead(
            original=location.module,
            hidden_dim=hidden_dim,
            alpha=alpha,
            correction_clip=correction_clip,
        )
        _set_child(location.parent, location.name, self.value_head)

    def set_hint_value_mode(self, mode: Optional[str]) -> None:
        self.value_head.set_mode(mode)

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

    def forward(self, *args, **kwargs):
        return self.base_model(*args, **kwargs)
