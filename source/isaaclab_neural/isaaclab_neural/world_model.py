# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Interface implemented by every learned world model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from isaaclab_world_model import (
    TensorSpec as TensorSpec,
)
from isaaclab_world_model import (
    WorldModel as WorldModel,
)
from isaaclab_world_model import (
    WorldModelAttribute as WorldModelAttribute,
)
from isaaclab_world_model import (
    WorldModelSpec as WorldModelSpec,
)

from isaaclab.utils import configclass


@configclass
class ModelCfg:
    """Base configuration of a world model. Concrete models subclass it and set :attr:`class_type`."""

    class_type: type[WorldModel] | str = "{DIR}.world_model:WorldModel"
    """The :class:`WorldModel` implementation, built as ``class_type(cfg, num_envs, device)``."""


@dataclass(frozen=True)
class ResetRecord:
    """Initial condition of an episode: a start image, the joint state at that image and a task prompt."""

    image: Path | dict[str, Path] | dict[str, dict[str, Path]]
    """Start image: one path for a model of one view that predicts RGB, one path per view, or one path per view and
    output. RGB start images are image files; other outputs are ``.npy`` arrays of shape ``(H, W, C)``."""

    joint_state: np.ndarray
    """Joint positions [m or rad, depending on joint type] at the start image, shape ``(num_joints,)``."""

    prompt: str
    """Natural-language task description."""

    split: str = "train"
    """Dataset split of the record, such as ``"train"`` or ``"validation"``."""


def load_reset_records(manifest: str | Path) -> list[ResetRecord]:
    """Load reset records from a JSON list of ``{"image", "state", "prompt", "split"}`` objects.

    ``image`` is a path, an object mapping each view to a path, or an object mapping each view to an object that maps
    each output to a path; see :attr:`ResetRecord.image`. Relative paths resolve against the manifest's directory.
    """
    manifest = Path(manifest)

    def resolve(image):
        return (
            {key: resolve(value) for key, value in image.items()}
            if isinstance(image, dict)
            else manifest.parent / image
        )

    records = []
    for row in json.loads(manifest.read_text()):
        image = resolve(row["image"])
        records.append(
            ResetRecord(image, np.asarray(row["state"], np.float32), row["prompt"], row.get("split", "train"))
        )
    return records
