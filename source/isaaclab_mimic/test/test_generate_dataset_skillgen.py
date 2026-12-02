# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end SkillGen dataset generation. Runs in the cuRobo image (``test-curobo`` job), not the base image."""

import os

import pytest

from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

# Local imports should be imported last
from test_generate_dataset import generate_dataset  # isort: skip

pytestmark = pytest.mark.nightly


def test_generate_dataset_skillgen(tmp_path):
    """SkillGen generation from the annotated Franka stacking dataset writes at least one demonstration."""
    pytest.importorskip("curobo", reason="SkillGen generation needs cuRobo (test-curobo job)")
    generate_dataset(
        "IsaacContrib-Stack-Cube-Franka-IK-Rel-Skillgen",
        os.path.join(ISAACLAB_NUCLEUS_DIR, "Mimic", "franka_stack_datasets", "annotated_dataset_skillgen.hdf5"),
        False,
        ["--num_envs", "1", "--device", "cpu", "--use_skillgen"],
        tmp_path,
    )
