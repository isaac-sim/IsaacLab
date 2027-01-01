# Copyright (c) 2026-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for Agibot place environment backend compatibility."""

import re

import pytest
from isaaclab_newton.physics import NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg

from isaaclab.assets import RigidObjectCfg

from isaaclab_tasks.utils import load_cfg_from_registry
from isaaclab_tasks.utils.hydra import resolve_task_config


@pytest.mark.parametrize(
    ("task", "side", "expected_objects"),
    (
        ("IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-IK-Rel", "right", {"toy_truck", "box"}),
        ("IsaacContrib-Place-Mug-Agibot-Left-Arm-IK-Rel", "left", {"mug"}),
    ),
)
def test_registered_ik_gripper_frame_and_scene(task, side, expected_objects) -> None:
    """Each arm must observe its own pads and command the frame exposed to teleoperation."""
    cfg, _ = resolve_task_config(task, None, overrides=[])
    assert isinstance(cfg.sim.physics, OvPhysxCfg)
    rigid_objects = {name for name, obj in vars(cfg.scene).items() if isinstance(obj, RigidObjectCfg)}
    assert rigid_objects == expected_objects
    selector = cfg.scene.contact_grasp.prim_path.split("/Robot/")[-1]
    pads = [f"{hand}_{finger}_Pad_Link" for hand in ("left", "right") for finger in ("Left", "Right")]
    assert {pad for pad in pads if re.fullmatch(selector, pad)} == {f"{side}_Left_Pad_Link", f"{side}_Right_Pad_Link"}
    arm = cfg.actions.arm_action
    frame = cfg.scene.ee_frame.target_frames[0]
    assert frame.prim_path.endswith("/" + arm.body_name)
    command_rot = arm.body_offset.rot if arm.body_offset is not None else (0.0, 0.0, 0.0, 1.0)
    assert command_rot == frame.offset.rot


def test_agibot_rejects_newton_physics_for_incompatible_collision_mesh() -> None:
    """Newton physics should report the remaining asset collision-mesh limitation."""
    cfg = load_cfg_from_registry("IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-IK-Rel", "env_cfg_entry_point")
    cfg.sim.physics = NewtonCfg()
    with pytest.raises(ValueError, match=r"generated convex collision mesh.*physics=ovphysx"):
        cfg.validate_config()
