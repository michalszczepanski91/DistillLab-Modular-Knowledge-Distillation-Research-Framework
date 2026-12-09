"""Adapter for timm ``VisionTransformer`` models (teacher and configurable students)."""
from __future__ import annotations

from typing import Optional, Sequence

import torch
from timm.models.vision_transformer import VisionTransformer

from distilllab.adapters.base import ModelAdapter, ModelOutput, OutputRequest


class TimmViTAdapter(ModelAdapter):
    def __init__(self, model: VisionTransformer, class_indices: Optional[Sequence[int]] = None):
        if not isinstance(model, VisionTransformer):
            raise TypeError(f"TimmViTAdapter expects timm VisionTransformer, got {type(model)}")
        super().__init__(model, class_indices)

    @property
    def num_blocks(self) -> int:
        return len(self.model.blocks)

    @property
    def feature_dim(self) -> int:
        return self.model.embed_dim

    @property
    def num_prefix_tokens(self) -> int:
        return self.model.num_prefix_tokens

    @property
    def has_class_token(self) -> bool:
        return self.model.cls_token is not None

    def num_outputs(self) -> int:
        return len(self.class_indices) if self.class_indices is not None else self.model.num_classes

    def forward(self, x: torch.Tensor, request: OutputRequest = OutputRequest()) -> ModelOutput:
        if request.attentions:
            raise NotImplementedError(
                "attention-map extraction is not implemented yet (Phase 3); it must not force the "
                "non-fused attention path unless requested"
            )
        out = ModelOutput(num_prefix_tokens=self.num_prefix_tokens, has_class_token=self.has_class_token)
        if not request.hidden_states:
            # Fast path: unmodified timm forward (fused SDPA attention), nothing retained.
            if request.logits:
                out.logits = self._select_classes(self.model(x))
            return out
        idx = sorted(request.hidden_states)
        bad = [i for i in idx if not (0 <= i < self.num_blocks)]
        if bad:
            raise IndexError(f"hidden_states indices {bad} out of range [0, {self.num_blocks - 1}]")
        # timm's forward_intermediates returns raw block outputs (norm=False) in NLC layout; with
        # return_prefix_tokens each item is (patch_tokens, prefix_tokens). When logits are not
        # needed, blocks after the deepest requested index are skipped.
        res = self.model.forward_intermediates(
            x,
            indices=idx,
            norm=False,
            output_fmt="NLC",
            return_prefix_tokens=True,
            stop_early=not request.logits,
            intermediates_only=not request.logits,
        )
        final, inter = (None, res) if not request.logits else res
        for i, t in zip(idx, inter):
            if isinstance(t, tuple):
                patches, prefix = t
                t = torch.cat([prefix, patches], dim=1)
            out.hidden_states[i] = t
        if request.logits:
            out.logits = self._select_classes(self.model.forward_head(final))
        return out
