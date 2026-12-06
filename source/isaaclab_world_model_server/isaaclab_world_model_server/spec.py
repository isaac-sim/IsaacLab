# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Typed tensor contracts shared by local models, services and simulation-data adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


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


def tensor_specs(declarations: dict) -> dict[str, TensorSpec]:
    """Validate declarations and return them in canonical name order."""
    if not isinstance(declarations, dict) or any(not isinstance(name, str) or not name for name in declarations):
        raise ValueError("Tensor declarations must map nonempty names to specifications.")
    return {name: TensorSpec(**declarations[name]) for name in sorted(declarations)}


def output_specs(capabilities: dict) -> dict[str, TensorSpec]:
    """Read typed outputs, or the original single-view RGB contract of an older adapter."""
    if "outputs" in capabilities:
        specs = tensor_specs(capabilities["outputs"])
        if not specs:
            raise ValueError("A world model must declare at least one output.")
        if any(len(name.split("/")) != 2 or not all(name.split("/")) for name in specs):
            raise ValueError("Output names must be entity/attribute pairs.")
        return specs
    return {"camera/rgb": TensorSpec((capabilities["chunk_length"], *capabilities["image_size"], 3), "uint8")}


def checked_outputs(values: Any, capabilities: dict, count: int) -> dict:
    """Validate the complete output before publishing any part of it."""
    specs = output_specs(capabilities)
    if "outputs" not in capabilities:
        values = {"camera/rgb": values}
    if not isinstance(values, dict) or values.keys() != specs.keys():
        raise ValueError(f"The world model must return exactly the outputs {list(specs)}.")
    for name, spec in specs.items():
        spec.check(values[name], count, name)
    return values


def host_array(value: Any) -> np.ndarray:
    """Copy to the host at the socket boundary; NumPy inputs already reside there."""
    return value if isinstance(value, np.ndarray) else value.detach().cpu().numpy()
