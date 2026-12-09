"""Teacher-to-student layer correspondence (shared by initialization and feature distillation)."""
from distilllab.mapping.layers import first_k_mapping, last_k_mapping, uniform_mapping, validate_mapping

__all__ = ["uniform_mapping", "first_k_mapping", "last_k_mapping", "validate_mapping"]
