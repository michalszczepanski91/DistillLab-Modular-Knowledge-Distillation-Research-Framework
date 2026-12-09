"""Standardized model outputs and architecture-specific adapters."""
from distilllab.adapters.base import FrozenTeacher, ModelAdapter, ModelOutput, OutputRequest
from distilllab.adapters.timm_vit import TimmViTAdapter

__all__ = ["ModelAdapter", "ModelOutput", "OutputRequest", "FrozenTeacher", "TimmViTAdapter"]
