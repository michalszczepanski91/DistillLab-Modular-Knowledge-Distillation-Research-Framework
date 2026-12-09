"""Layer mappings.

INDEXING CONVENTION: all block indices in DistillLab are **zero-based**. Block ``i`` is
``model.blocks[i]``; the output of block ``i`` is hidden state ``i``. A mapping is a list
``m`` of length ``student_depth`` where student block ``s`` corresponds to teacher block ``m[s]``.

The same functions serve two *distinct* purposes that are configured separately:
* initialization mapping (which teacher block's weights initialize each student block), and
* feature-distillation mapping (which teacher hidden state supervises which student hidden
  state; Phase 2). They are never implicitly shared.
"""
from __future__ import annotations

import math


def validate_mapping(mapping: list[int], teacher_depth: int, student_depth: int) -> None:
    if len(mapping) != student_depth:
        raise ValueError(f"mapping has {len(mapping)} entries, student depth is {student_depth}")
    bad = [m for m in mapping if not (0 <= m < teacher_depth)]
    if bad:
        raise ValueError(f"mapping indices {bad} out of range [0, {teacher_depth - 1}] (zero-based)")


def uniform_mapping(teacher_depth: int, student_depth: int, mode: str = "linspace") -> list[int]:
    """Spread ``student_depth`` indices uniformly over ``teacher_depth`` teacher blocks.

    Modes (n = teacher_depth, k = student_depth, i = 0..k-1):
      * ``linspace``      round(i * (n-1) / (k-1)); always includes the first and last block
                          (k=1 -> [n-1]). 12->6: [0, 2, 4, 7, 9, 11]
      * ``end_aligned``   floor((i+1) * n / k) - 1; ends at the last block.
                          12->6: [1, 3, 5, 7, 9, 11]
      * ``start_aligned`` floor(i * n / k); starts at the first block (DistilBERT-style).
                          12->6: [0, 2, 4, 6, 8, 10]
    """
    n, k = teacher_depth, student_depth
    if k < 1 or n < 1:
        raise ValueError("depths must be >= 1")
    if k > n:
        raise ValueError(f"student depth {k} exceeds teacher depth {n}; uniform mapping undefined")
    if mode == "linspace":
        if k == 1:
            return [n - 1]
        return [int(math.floor(i * (n - 1) / (k - 1) + 0.5)) for i in range(k)]
    if mode == "end_aligned":
        return [((i + 1) * n) // k - 1 for i in range(k)]
    if mode == "start_aligned":
        return [(i * n) // k for i in range(k)]
    raise ValueError(f"unknown uniform mapping mode {mode!r}")


def first_k_mapping(teacher_depth: int, student_depth: int) -> list[int]:
    if student_depth > teacher_depth:
        raise ValueError("student deeper than teacher")
    return list(range(student_depth))


def last_k_mapping(teacher_depth: int, student_depth: int) -> list[int]:
    if student_depth > teacher_depth:
        raise ValueError("student deeper than teacher")
    return list(range(teacher_depth - student_depth, teacher_depth))
