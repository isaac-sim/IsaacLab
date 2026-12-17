# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for Agibot place environment backend compatibility."""

import re

import pytest
from isaaclab_isaacsim.physics import PhysxCfg
from isaaclab_newton.physics import NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg

from isaaclab.assets import RigidObjectCfg
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.contrib.place.config.agibot.place_toy2box_rmp_rel_env_cfg import RmpFlowAgibotPlaceToy2BoxEnvCfg
from isaaclab_tasks.contrib.place.config.agibot.place_upright_mug_rmp_rel_env_cfg import (
    RmpFlowAgibotPlaceUprightMugEnvCfg,
)
from isaaclab_tasks.utils.hydra import resolve_task_config


@pytest.mark.parametrize(
    ("env_cfg_cls", "expected_objects"),
    (
        (RmpFlowAgibotPlaceToy2BoxEnvCfg, {"toy_truck", "box"}),
        (RmpFlowAgibotPlaceUprightMugEnvCfg, {"mug"}),
    ),
    ids=("toy2box", "mug"),
)
def test_agibot_place_scene_contains_only_task_objects(env_cfg_cls, expected_objects) -> None:
    """Place tasks should spawn only their manipulated objects, without stacking cubes."""
    env_cfg = env_cfg_cls()
    rigid_objects = {name for name, cfg in vars(env_cfg.scene).items() if isinstance(cfg, RigidObjectCfg)}

    assert rigid_objects == expected_objects


@pytest.mark.parametrize(
    "physics_cfg",
    (PhysxCfg(), OvPhysxCfg()),
    ids=("isaacsim_physx", "ovphysx"),
)
def test_agibot_accepts_newton_visualizer_with_physx_backends(physics_cfg) -> None:
    """NewtonGL visualization should remain available with either supported PhysX backend."""
    env_cfg = RmpFlowAgibotPlaceToy2BoxEnvCfg()
    env_cfg.sim.physics = physics_cfg
    env_cfg.sim.visualizer_cfgs = VisualizerCfg(headless=True, backend=NewtonGLBackendCfg())

    env_cfg.validate_config()


def test_agibot_rejects_newton_physics_for_incompatible_collision_mesh() -> None:
    """Newton physics should report the remaining asset collision-mesh limitation."""
    env_cfg = RmpFlowAgibotPlaceToy2BoxEnvCfg()
    env_cfg.sim.physics = NewtonCfg()
    env_cfg.sim.visualizer_cfgs = VisualizerCfg(headless=True, backend=NewtonGLBackendCfg())

    with pytest.raises(ValueError, match=r"generated convex collision mesh.*physics=ovphysx"):
        env_cfg.validate_config()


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
