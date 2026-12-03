# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tensor layouts shared by local models, simulation bindings and transports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TensorSpec:
    """One tensor per environment; ``shape`` excludes the environment dimension.

    Temporal outputs include the chunk dimension explicitly. Units and coordinate frame describe the
    values, not a conversion: adapters must agree on them before binding. ``semantic`` distinguishes
    commands, predicted state and observations without interpreting model-specific names.
    """

    shape: tuple[int, ...]
    dtype: str
    units: str = ""
    frame: str = ""
    semantic: str = "observation"

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))
        if any(type(size) is not int or size <= 0 for size in self.shape):
            raise ValueError("Tensor dimensions must be positive integers.")
        if self.dtype not in ("uint8", "float32", "int64", "bool"):
            raise ValueError(f"Unsupported tensor dtype {self.dtype!r}.")
        if self.semantic not in ("command", "state", "observation"):
            raise ValueError(f"Unsupported tensor semantic {self.semantic!r}.")

    def check(self, value: Any, count: int, name: str) -> None:
        """Check metadata without reading device values or copying a tensor."""
        expected = (count, *self.shape)
        if tuple(value.shape) != expected or str(value.dtype).rpartition(".")[2] != self.dtype:
            raise ValueError(f"The world-model tensor {name!r} must be {self.dtype} {expected}.")

    def to_dict(self) -> dict:
        """Return the JSON representation used in service capabilities."""
        return dict(
            shape=list(self.shape), dtype=self.dtype, units=self.units, frame=self.frame, semantic=self.semantic
        )
