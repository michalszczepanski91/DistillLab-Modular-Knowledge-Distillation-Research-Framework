"""Model output interface.

Objectives declare what they need via :class:`OutputRequest`; adapters compute *only* that.
Nothing here assumes transformer blocks, class tokens or attention maps: an adapter for a CNN
would simply report ``num_prefix_tokens = 0`` and refuse ``attentions`` requests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn


@dataclass(frozen=True)
class OutputRequest:
    logits: bool = True
    # Zero-based block indices whose output tokens (N, L, C) are needed (prefix tokens included).
    hidden_states: tuple[int, ...] = ()
    # Zero-based block indices whose attention maps are needed (not implemented yet).
    attentions: tuple[int, ...] = ()

    def merge(self, other: "OutputRequest") -> "OutputRequest":
        return OutputRequest(
            logits=self.logits or other.logits,
            hidden_states=tuple(sorted(set(self.hidden_states) | set(other.hidden_states))),
            attentions=tuple(sorted(set(self.attentions) | set(other.attentions))),
        )

    @staticmethod
    def merge_all(requests: Sequence["OutputRequest"]) -> "OutputRequest":
        out = OutputRequest(logits=False)
        for r in requests:
            out = out.merge(r)
        return out


@dataclass
class ModelOutput:
    logits: Optional[torch.Tensor] = None
    hidden_states: dict[int, torch.Tensor] = field(default_factory=dict)
    attentions: dict[int, torch.Tensor] = field(default_factory=dict)
    num_prefix_tokens: int = 0
    has_class_token: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def cls_token(self, layer: int) -> torch.Tensor:
        if not self.has_class_token:
            raise ValueError("model has no class token")
        return self.hidden_states[layer][:, 0]

    def patch_tokens(self, layer: int) -> torch.Tensor:
        return self.hidden_states[layer][:, self.num_prefix_tokens :]


class ModelAdapter(nn.Module):
    """Wraps a network and returns :class:`ModelOutput` for an :class:`OutputRequest`."""

    def __init__(self, model: nn.Module, class_indices: Optional[Sequence[int]] = None):
        super().__init__()
        self.model = model
        if class_indices is not None:
            self.register_buffer(
                "class_indices", torch.as_tensor(list(class_indices), dtype=torch.long), persistent=False
            )
        else:
            self.class_indices = None

    # --- architecture metadata (override in subclasses) ---
    @property
    def num_blocks(self) -> Optional[int]:
        return None

    @property
    def feature_dim(self) -> Optional[int]:
        return None

    @property
    def num_prefix_tokens(self) -> int:
        return 0

    @property
    def has_class_token(self) -> bool:
        return False

    def num_outputs(self) -> int:
        raise NotImplementedError

    def _select_classes(self, logits: torch.Tensor) -> torch.Tensor:
        if self.class_indices is None:
            return logits
        return logits.index_select(-1, self.class_indices)

    def forward(self, x: torch.Tensor, request: OutputRequest = OutputRequest()) -> ModelOutput:
        raise NotImplementedError


class FrozenTeacher(nn.Module):
    """Frozen, always-in-eval-mode teacher. Forward never builds an autograd graph.

    ``train(True)`` is ignored so that a generic ``model.train()`` call in a training loop can
    never re-enable dropout/stochastic depth in the teacher.
    """

    def __init__(self, adapter: ModelAdapter):
        super().__init__()
        self.adapter = adapter
        self.adapter.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> "FrozenTeacher":  # noqa: D401 - keep eval
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, request: OutputRequest = OutputRequest()) -> ModelOutput:
        return self.adapter(x, request)
