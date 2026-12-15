# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for Agibot place environment backend compatibility."""

import pytest
from isaaclab_newton.physics import NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg

from isaaclab.assets import RigidObjectCfg
from isaaclab.controllers import DifferentialIKController
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.utils import load_cfg_from_registry


def test_registered_toy_ik_frame_and_relative_pose_command() -> None:
    """The registered task controls the observed frame and supports the Newton viewer on OVPhysX."""
    cfg = load_cfg_from_registry("IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-IK-Rel", "env_cfg_entry_point")
    cfg.sim.physics = OvPhysxCfg()
    cfg.sim.visualizer_cfgs = VisualizerCfg(headless=True, backend=NewtonGLBackendCfg())
    cfg.validate_config()
    rigid_objects = {name for name, obj in vars(cfg.scene).items() if isinstance(obj, RigidObjectCfg)}
    assert rigid_objects == {"toy_truck", "box"}
    arm = cfg.actions.arm_action
    assert cfg.scene.ee_frame.target_frames[0].prim_path.endswith("/" + arm.body_name)
    assert DifferentialIKController(arm.controller, num_envs=1, device="cpu").action_dim == 6
    assert arm.controller.use_relative_mode


def test_agibot_rejects_newton_physics_for_incompatible_collision_mesh() -> None:
    """Newton physics should report the remaining asset collision-mesh limitation."""
    cfg = load_cfg_from_registry("IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-IK-Rel", "env_cfg_entry_point")
    cfg.sim.physics = NewtonCfg()
    with pytest.raises(ValueError, match=r"generated convex collision mesh.*physics=ovphysx"):
        cfg.validate_config()
